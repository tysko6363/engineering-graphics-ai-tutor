import json
import unittest
from base64 import b64decode, b64encode
from io import BytesIO
from unittest.mock import patch

import httpx
from openai import AsyncOpenAI
from PIL import Image

from app.main import app
from app.photo import FORMATS
from app.photo_examples import EXAMPLES


def photo_bytes(format_name="PNG"):
    buffer = BytesIO()
    Image.new("RGB", (20, 20), "white").save(buffer, format_name)
    return buffer.getvalue()


def response_payload(recognition=None, status="completed"):
    return {
        "id": "resp_test", "object": "response", "created_at": 0,
        "model": "vision-test", "status": status,
        "output": [{
            "id": "msg_test", "type": "message", "role": "assistant", "status": status,
            "content": [{"type": "output_text", "text": json.dumps(recognition), "annotations": []}]
            if recognition is not None else [{"type": "refusal", "refusal": "Unavailable"}],
        }],
    }


class PhotoTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
        self.addAsyncCleanup(self.client.aclose)
        self.calls = []
        self.config = patch.multiple("app.photo", api_key=lambda: "test-key", vision_model=lambda: "vision-test")
        self.config.start()
        self.addCleanup(self.config.stop)
        # All SDK HTTP calls go through an in-memory transport, even with a real local .env.
        self.sdk = patch("app.photo.AsyncOpenAI", side_effect=self.mock_client)
        self.sdk.start()
        self.addCleanup(self.sdk.stop)
        self.upstream = httpx.Response(200, json=response_payload(EXAMPLES["b"].model_dump()))

    def mock_client(self, **settings):
        async def transport(request):
            self.calls.append(request)
            if isinstance(self.upstream, Exception):
                raise self.upstream
            return self.upstream

        self.assertEqual(settings["max_retries"], 0)
        return AsyncOpenAI(**settings, http_client=httpx.AsyncClient(transport=httpx.MockTransport(transport)))

    async def upload(self, data=None, mime="image/png", **params):
        params.setdefault("confirm", True)
        return await self.client.post("/api/photo/analyze", content=photo_bytes() if data is None else data,
                                      headers={"Content-Type": mime}, params=params)

    async def test_consent_and_configuration_do_not_call_upstream(self):
        config = (await self.client.get("/api/photo/config")).json()
        self.assertEqual(config["model"], "vision-test")
        self.assertTrue(config["key_configured"])
        self.assertNotIn("test-key", json.dumps(config))
        self.assertEqual((await self.upload(confirm=False)).status_code, 428)
        with patch("app.photo.vision_model", return_value="sk-placeholder-not-a-model"):
            self.assertIsNone((await self.client.get("/api/photo/config")).json()["model"])
            self.assertEqual((await self.upload()).status_code, 503)
        self.assertEqual(self.calls, [])

    async def test_selects_variant_and_only_forwards_crop(self):
        data = EXAMPLES["b"].model_dump()
        data.update(available_variants=[16, 17, 18], selected_variant=17, multiple_tasks=True,
                    variant_evidence="Wariant 17 | A=(10,10,10) | B=(70,50,70)")
        self.upstream = httpx.Response(200, json=response_payload(data))
        body = (await self.upload(variant=17, crop="500,0,1000,500")).json()
        self.assertEqual(body["status"], "ready")
        request = json.loads(self.calls[-1].content)
        self.assertIn("variant number 17", request["instructions"])
        url = request["input"][0]["content"][0]["image_url"]
        self.assertTrue(url.startswith("data:image/jpeg;"))
        with Image.open(BytesIO(b64decode(url.split(",", 1)[1]))) as image:
            self.assertEqual(image.size, (10, 10))

        for variant, evidence in [(18, data["variant_evidence"]), (17, "Wariant 18 | dane"), (None, None)]:
            data["variant_evidence"] = evidence
            self.upstream = httpx.Response(200, json=response_payload(data))
            selection = {"variant": variant} if variant is not None else {}
            blocked = (await self.upload(**selection)).json()
            self.assertTrue(blocked["selection_required"])
            self.assertEqual(blocked["recognition"]["kind"], "unclear")
            self.assertIsNone(blocked["recognition"]["inputs"]["a"])
        before = len(self.calls)
        self.assertEqual((await self.upload(crop="800,0,200,1000")).status_code, 422)
        self.assertEqual(len(self.calls), before)

    async def test_recognition_routes_all_new_bodies_and_projections(self):
        for body, kind, operation, extra in [
            ("cone", "round-section", "section", {"center": {"x": 0, "y": 0, "z": 0}, "radius": 5, "height": 10}),
            ("cylinder", "round-section", "projection", {"center": {"x": 0, "y": 0, "z": 0}, "radius": 5, "height": 10}),
            ("sphere", "round-section", "section", {"center": {"x": 0, "y": 0, "z": 4}, "radius": 5, "height": None}),
            ("prism", "poly-section", "section", {"height": 10}),
            ("pyramid", "poly-section", "projection", {"height": None, "apex": {"x": 1, "y": 1, "z": 10}}),
        ]:
            with self.subTest(body=body, operation=operation):
                data = EXAMPLES["b"].model_dump()
                data["kind"] = kind
                fields = data["inputs"]
                fields.update(solid=body, operation=operation, **extra)
                fields["plane_origin"] = {"x": 0, "y": 0, "z": 4}
                if kind == "poly-section":
                    fields["vertices"] = [{"x": x, "y": y, "z": 0} for x, y in [(0, 0), (4, 0), (0, 4)]]
                self.upstream = httpx.Response(200, json=response_payload(data))
                analyzed = (await self.upload()).json()
                self.assertEqual(analyzed["status"], "ready", analyzed)
                fields = analyzed["recognition"]["inputs"]
                payload = {"kind": kind, "operation": operation, "height": fields["height"]}
                if operation == "section":
                    payload["plane"] = {"origin": fields["plane_origin"], "normal": fields["plane_normal"]}
                if kind == "round-section":
                    payload.update(solid=body, origin=fields["center"], radius=fields["radius"])
                else:
                    payload.update(vertices=fields["vertices"], apex=fields["apex"])
                solved = (await self.client.post("/api/geometry/solve", json=payload)).json()
                self.assertEqual(solved["result"]["kind"], "projection" if operation == "projection" else
                                 "polygon" if kind == "poly-section" else "circle")
                self.assertEqual(len(solved["steps"][-1]["views"]), 3)

    async def test_upload_three_formats_and_structured_responses_contract(self):
        recognition = EXAMPLES["b"].model_copy(update={"language": "pl", "transcription": "Wyznacz punkt przecięcia."})
        for mime, name in FORMATS.items():
            with self.subTest(mime=mime):
                self.upstream = httpx.Response(200, json=response_payload(recognition.model_dump()))
                data = photo_bytes(name)
                response = await self.upload(data, mime)
                self.assertEqual(response.status_code, 200, response.text)
                body = response.json()
                self.assertEqual((body["source"], body["status"]), ("photo", "ready"))
                self.assertEqual(body["recognition"]["language"], "pl")
                self.assertEqual(body["recognition"]["transcription"], "Wyznacz punkt przecięcia.")
                self.assertNotIn("result", body)
                call = self.calls[-1]
                self.assertEqual(call.url.path, "/v1/responses")
                payload = json.loads(call.content)
                self.assertEqual(payload["model"], "vision-test")
                self.assertFalse(payload["store"])
                self.assertTrue(payload["text"]["format"]["strict"])
                self.assertEqual(payload["input"][0]["content"][0]["image_url"],
                                 f"data:{mime};base64,{b64encode(data).decode('ascii')}")

    async def test_rejects_invalid_or_large_files_before_sdk(self):
        for data, mime, status in [
            (b"html", "text/html", 415),
            (b"not a picture", "image/png", 415),
            (photo_bytes("JPEG"), "image/png", 415),
            (b"", "image/png", 400),
            (b"x" * (8 * 1024 * 1024 + 1), "image/png", 413),
        ]:
            with self.subTest(status=status):
                self.assertEqual((await self.upload(data, mime)).status_code, status)
        with patch("app.photo.MAX_PIXELS", 100):
            self.assertEqual((await self.upload()).status_code, 413)
        self.assertEqual(self.calls, [])

    async def test_missing_coordinate_and_recognition_ambiguity(self):
        data = EXAMPLES["b"].model_dump()
        data["inputs"]["b"]["z"] = None
        data["questions"] = ["Чи AB є прямою або відрізком?"]
        self.upstream = httpx.Response(200, json=response_payload(data))
        body = (await self.upload()).json()
        self.assertEqual(body["status"], "needs-clarification")
        self.assertIsNone(body["recognition"]["inputs"]["b"]["z"])
        self.assertIn(data["questions"][0], body["clarifications"])
        self.assertTrue(any("точка B · z" in question for question in body["clarifications"]))

    async def test_unsupported_and_unclear_tasks(self):
        for kind, status in [("unsupported", "unsupported"), ("unclear", "needs-clarification")]:
            data = EXAMPLES["b"].model_dump()
            data["kind"] = kind
            self.upstream = httpx.Response(200, json=response_payload(data))
            body = (await self.upload()).json()
            self.assertEqual(body["status"], status)

    async def test_rejects_invalid_structured_response_and_refusal(self):
        invalid = EXAMPLES["b"].model_dump()
        invalid["inputs"]["a"]["z"] = "invented"
        for payload in (response_payload(invalid), response_payload(),
                        response_payload(EXAMPLES["b"].model_dump(), "incomplete")):
            with self.subTest(status=payload["status"]):
                self.upstream = httpx.Response(200, json=payload)
                self.assertEqual((await self.upload()).status_code, 502)

    async def test_sdk_errors_are_sanitized(self):
        for upstream_status, expected in [(429, 429), (401, 503), (404, 502), (500, 502)]:
            with self.subTest(upstream_status=upstream_status):
                self.upstream = httpx.Response(upstream_status, json={"error": {"message": "secret upstream detail"}})
                response = await self.upload()
                self.assertEqual(response.status_code, expected)
                self.assertNotIn("secret", response.text)
        self.upstream = httpx.ReadTimeout("secret upstream detail")
        self.assertEqual((await self.upload()).status_code, 504)
        self.upstream = httpx.ConnectError("secret upstream detail")
        self.assertEqual((await self.upload()).status_code, 502)
        with patch("app.photo.api_key", return_value=""):
            self.assertEqual((await self.upload()).status_code, 503)

    async def test_demos_feed_real_solver_without_openai(self):
        for group, kind, result in [
            ("a", "segment", "segment"), ("b", "line-plane", "point"), ("c", "section", "polygon"),
        ]:
            with self.subTest(group=group):
                demo = (await self.client.get(f"/api/photo/demo/{group}")).json()
                self.assertEqual((demo["source"], demo["status"]), ("demo", "ready"))
                self.assertEqual(demo["recognition"]["kind"], kind)
                fields = demo["recognition"]["inputs"]
                task = {key: value for key, value in fields.items()
                        if value is not None and not key.startswith("plane_")}
                if kind != "segment":
                    task["plane"] = {"origin": fields["plane_origin"], "normal": fields["plane_normal"]}
                solved = await self.client.post("/api/geometry/solve", json={"kind": kind, **task})
                self.assertEqual(solved.status_code, 200)
                self.assertEqual(solved.json()["result"]["kind"], result)
                self.assertEqual(len(solved.json()["steps"][-1]["views"]), 3)
        self.assertEqual(self.calls, [])
