"""Two independent live MCP cases. The photo is transcribed; this is not a ChatGPT selection test."""
import asyncio
from base64 import b64decode
from gzip import decompress
import json
from pathlib import Path
import os

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from pydantic import AnyUrl


URL = os.environ.get("TUTOR_MCP_URL", "http://127.0.0.1:8787/mcp")


async def run():
    async with streamable_http_client(URL) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools={tool.name:tool for tool in (await session.list_tools()).tools}
            entry=tools["tutor_solve_attachment"]
            assert set(entry.meta["ui"]["visibility"])=={"model","app"}
            assert entry.inputSchema["required"]==["statement"]
            assert "CadSpec" not in entry.inputSchema.get("$defs",{})
            resource=(await session.read_resource(AnyUrl(entry.meta["ui"]["resourceUri"]))).contents[0]
            assert resource.mimeType=="text/html;profile=mcp-app"
            assert 'id="open-sheet"' in resource.text and 'id="sheet-step"' in resource.text

            async def call(name, **args):
                reply=await session.call_tool(name,args)
                assert not reply.isError, reply.content
                content=reply.structuredContent
                print(f"{name}: {content.get('status', content.get('family', 'ok'))}")
                return reply

            async def solve(text, **args):
                return (await call("tutor_solve_attachment",statement=text,model_image="visible_in_chat",
                                   **args)).structuredContent

            statement=("Сфера Ø90 із центром O=(0,0,0); циліндр Ø60 завдовжки 100 мм, "
                       "центри торців (−50,0,0) і (50,0,0). Горизонтальні допоміжні площини.")
            print("A: transcribed tests/fixtures/sphere-cylinder-chat.png")
            first=await solve(statement)
            assert first["status"]=="needs-formalization" and first["scene"] is None
            catalog=(await call("tutor_catalog",family="sphere-cylinder")).structuredContent
            assert {"sphere_center","cylinder"} <= set(catalog["schema"]["required"])
            def xyz(x,y=0):
                return {"x":x,"y":y,"z":0}
            spec={"kind":"sphere-cylinder","sphere_center":xyz(0),"sphere_radius":45,
                  "cylinder":{"start":xyz(-50),"end":xyz(50),"radius":30}}
            solved=await solve(statement,task_id=first["task_id"],revision=first["revision"],
                resolution={"mode":"surface","spec":spec,
                            "condition_review":json.loads((Path(__file__).parent/"fixtures/verified_conditions.json").read_text(encoding="utf-8"))["centered_x"]})
            assert solved["task_id"]==first["task_id"] and solved["status"]=="solved"
            assert solved["outputs"]["closed_count"]["exact"]==2
            reopened=await call("tutor_result",task_id=solved["task_id"])
            assert reopened.structuredContent["scene_available"] and reopened.structuredContent["scene"] is None
            scene=json.loads(decompress(b64decode(reopened.meta["scene_gzip"])))
            assert scene["result"]["levels_mm"]==[-30,-15,0,15,30]
            for size,scale,width in (("A3","1:1",420),("A4","1:2",297)):
                sheet=(await call("tutor_final_sheet",task_id=solved["task_id"],
                                  options={"format":size,"scale":scale})).meta["sheet"]
                assert sheet["width"]==width and "<svg" in sheet["svg"] and b64decode(sheet["pdf"]).startswith(b"%PDF")

            print("B: same diameters/length, no relative placement")
            guess={**spec,"sphere_center":xyz(0,15)}
            rejected=await solve("Сфера Ø90 і горизонтальний циліндр Ø60 × 100 мм.",
                                 resolution={"mode":"surface","spec":guess})
            assert rejected["status"]=="needs-formalization" and rejected["scene"] is None
            facts=json.loads((Path(__file__).parent/"fixtures/verified_conditions.json").read_text(encoding="utf-8"))["centered_x"]["facts"]
            rejected=await solve("Сфера Ø90 і горизонтальний циліндр Ø60 × 100 мм.",
                task_id=rejected["task_id"],revision=rejected["revision"],
                resolution={"mode":"surface","spec":guess,
                            "condition_review":{"facts":[f for f in facts if f["key"]!="cylinder.offset"]}})
            assert rejected["task_id"]!=first["task_id"]
            assert rejected["status"]=="clarify" and rejected["scene"] is None
            assert "15" not in rejected["message"]
            assert rejected["diagnostics"]["outcome"]=="missing_data"
            sheet=await session.call_tool("tutor_final_sheet",{"task_id":rejected["task_id"]})
            assert sheet.isError and not (sheet.meta or {}).get("sheet")
            unsupported=await solve("Потрібен перетин тора й циліндра.",
                                    resolution={"mode":"unsupported","operations":["Перетин тора з циліндром"]})
            assert unsupported["status"]=="unsupported" and unsupported["scene"] is None


if __name__=="__main__":
    asyncio.run(run())
