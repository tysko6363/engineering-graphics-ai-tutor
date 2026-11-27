from io import BytesIO
from unittest.mock import patch

import httpx
from PIL import Image
import pytest

from app.chatgpt_files import HostFile, fetch_image


@pytest.mark.anyio
async def test_host_attachment_validation():
    png=BytesIO()
    Image.new("RGB",(2,2)).save(png,format="PNG")
    binary=png.getvalue()
    real_client=httpx.AsyncClient
    requests=[]
    def serve(request):
        requests.append(str(request.url))
        if request.url.path=="/redirect":
            return httpx.Response(302,headers={"Location":"http://127.0.0.1/private"})
        return httpx.Response(200,content=binary)
    with patch("app.chatgpt_files.httpx.AsyncClient",
               side_effect=lambda **kwargs:real_client(transport=httpx.MockTransport(serve),**kwargs)):
        host="https://files.oaiusercontent.com"
        assert await fetch_image(HostFile(download_url=host+"/image",file_id="f"))==(binary,"image/png")
        with pytest.raises(ValueError,match="дозволене"):
            await fetch_image(HostFile(download_url="https://127.0.0.1/private",file_id="f"))
        with pytest.raises(ValueError,match="прострочено"):
            await fetch_image(HostFile(download_url=host+"/redirect",file_id="f"))
    assert requests==[host+"/image",host+"/redirect"]


@pytest.fixture
def anyio_backend():
    return "asyncio"
