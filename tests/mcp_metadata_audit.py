"""Read-only MCP discovery audit. Stores descriptors, never tool inputs or secrets."""
import argparse
import asyncio
from contextlib import AsyncExitStack
from hashlib import sha256
import json
from pathlib import Path

import httpx
from jsonschema import Draft202012Validator


MIME = "text/html;profile=mcp-app"
FILE_FIELDS = {"download_url", "file_id", "mime_type", "file_name"}


def follow_pointer(schema, ref):
    if not ref.startswith("#/"):
        raise ValueError(f"Unexpected nonlocal schema reference: {ref}")
    node = schema
    for part in ref[2:].split("/"):
        node = node[part.replace("~1", "/").replace("~0", "~")]
    return node


def refs(schema, node):
    if isinstance(node, dict):
        if "$ref" in node:
            follow_pointer(schema, node["$ref"])
        for value in node.values():
            refs(schema, value)
    elif isinstance(node, list):
        for value in node:
            refs(schema, value)


def resolve(schema, node):
    seen = set()
    while "$ref" in node:
        ref = node["$ref"]
        if ref in seen:
            raise ValueError(f"Cyclic file schema reference: {ref}")
        seen.add(ref)
        node = follow_pointer(schema, ref)
    return node


def validate_tool(tool, resources):
    if "inputSchema" not in tool:
        raise ValueError("Missing inputSchema")
    for key in ("inputSchema", "outputSchema"):
        if key in tool:
            schema = tool[key]
            if schema.get("type") != "object":
                raise ValueError(f"{key} must describe an object")
            Draft202012Validator.check_schema(schema)
            refs(schema, schema)
    metadata = tool.get("_meta", {})
    if uri := metadata.get("ui", {}).get("resourceUri"):
        if not uri.startswith("ui://") or resources.get(uri, {}).get("mimeType") != MIME:
            raise ValueError(f"Missing or invalid MCP UI resource: {uri}")
    for field in metadata.get("openai/fileParams", []):
        schema = tool["inputSchema"]
        node = resolve(schema, schema["properties"][field])
        if node.get("type") == "array":
            node = resolve(schema, node["items"])
        if node.get("type") != "object" or set(node.get("required", [])) != {"file_id", "download_url"}:
            raise ValueError(f"Invalid required file fields for {field}")
        if not all(node["properties"].get(name, {}).get("type") == "string" for name in FILE_FIELDS):
            raise ValueError(f"Invalid file property types for {field}")
    flags = tool.get("annotations", {})
    for key in ("readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint"):
        if key in flags and type(flags[key]) is not bool:
            raise ValueError(f"Invalid annotation {key}")


def changed_fields(before, after):
    """A widget digest change is expected; report other descriptor differences separately."""
    def normalized(tool, key):
        value = tool.get(key)
        if key == "_meta" and value and "resourceUri" in value.get("ui", {}):
            return {**value, "ui": {**value["ui"], "resourceUri": "<registered-ui>"}}
        return value
    return [key for key in sorted(before.keys() | after.keys())
            if normalized(before, key) != normalized(after, key)]


async def inspect(endpoint, in_process=False):
    async with AsyncExitStack() as stack:
        transport = None
        if in_process:
            from app.mcp_tutor import make_server
            app = make_server().streamable_http_app()
            await stack.enter_async_context(app.router.lifespan_context(app))
            transport = httpx.ASGITransport(app=app)
        http = await stack.enter_async_context(httpx.AsyncClient(transport=transport, trust_env=False, timeout=15))
        headers = {"Accept":"application/json, text/event-stream"}
        sequence = 0

        async def request(method, params=None, *, notice=False):
            nonlocal sequence
            sequence += 1
            body = {"jsonrpc":"2.0", "method":method}
            if not notice:
                body["id"] = sequence
            if params is not None:
                body["params"] = params
            response = await http.post(endpoint, headers=headers, json=body)
            if response.is_error:
                raise ValueError(f"{method}: HTTP {response.status_code}")
            if notice:
                return
            envelope = response.json()
            if "result" not in envelope:
                raise ValueError(f"{method}: JSON-RPC error {envelope.get('error', {}).get('code')}")
            return envelope["result"]

        async def listing(method, key):
            items, cursor = [], None
            while True:
                page = await request(method, {"cursor":cursor} if cursor else None)
                items.extend(page[key])
                cursor = page.get("nextCursor")
                if not cursor:
                    return items

        initialization = await request("initialize", {"protocolVersion":"2025-11-25",
            "capabilities":{}, "clientInfo":{"name":"tutor-discovery-audit","version":"1"}})
        headers["MCP-Protocol-Version"] = initialization["protocolVersion"]
        await request("notifications/initialized", notice=True)
        tools = await listing("tools/list", "tools")
        resources = await listing("resources/list", "resources")
        by_uri = {resource["uri"]:resource for resource in resources}
        if len({tool["name"] for tool in tools}) != len(tools) or len(by_uri) != len(resources):
            raise ValueError("Duplicate tool names or resource URIs")
        for tool in tools:
            try:
                validate_tool(tool, by_uri)
            except Exception as error:
                raise ValueError(f"{tool['name']}: {error}") from error
        ui = {}
        for uri, resource in by_uri.items():
            if resource.get("mimeType") != MIME:
                continue
            result = await request("resources/read", {"uri":uri})
            contents = result["contents"]
            if len(contents) != 1 or contents[0].get("uri") != uri or contents[0].get("mimeType") != MIME:
                raise ValueError(f"resources/read differs from advertised UI resource: {uri}")
            html = contents[0].get("text", "")
            if "<html" not in html or "<script" not in html:
                raise ValueError(f"UI resource does not contain its HTML and script: {uri}")
            ui[uri] = sha256(html.encode("utf-8")).hexdigest()
        return {"initialization":initialization, "tools":tools, "resources":resources, "ui_sha256":ui}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8787/mcp")
    parser.add_argument("--in-process", action="store_true")
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    result = asyncio.run(inspect(args.url, args.in_process))
    print(f"MCP {result['initialization']['protocolVersion']}: "
          f"{len(result['tools'])} valid descriptors, {len(result['resources'])} resources")
    for uri, digest in result["ui_sha256"].items():
        print(f"{uri} ({MIME}; SHA-256 {digest[:12]})")
    if args.snapshot:
        args.snapshot.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.baseline:
        old = {tool["name"]:tool for tool in json.loads(args.baseline.read_text(encoding="utf-8"))["tools"]}
        current = {tool["name"]:tool for tool in result["tools"]}
        for name in sorted(old.keys() | current.keys()):
            fields = changed_fields(old[name],current[name]) if name in old and name in current else (
                ["added"] if name in current else ["removed"])
            if fields:
                print(f"{name}: {', '.join(fields)}")


if __name__ == "__main__":
    main()
