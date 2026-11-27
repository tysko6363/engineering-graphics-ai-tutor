"""Receive host-authorized image references without invoking a model."""
from typing import Annotated
from urllib.parse import urlsplit

import httpx
from PIL import Image
from io import BytesIO
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .photo import verify_image


class HostFile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    download_url: Annotated[str, Field(max_length=8192)]
    file_id: Annotated[str, Field(min_length=1,max_length=256)]
    mime_type: Annotated[str, Field(max_length=128)] = ""
    file_name: Annotated[str, Field(max_length=256)] = ""


async def fetch_image(file: HostFile):
    try:
        url = urlsplit(file.download_url)
        host = url.hostname or ""
        allowed=(url.scheme=="https" and host.endswith(".oaiusercontent.com") and not url.username
                 and not url.password and url.port in (None,443))
    except ValueError:
        allowed=False
    if not allowed:
        raise ValueError("Хост не передав дозволене посилання на фото. Додайте його безпосередньо в повідомлення.")
    try:
        async with httpx.AsyncClient(timeout=8, follow_redirects=False, trust_env=False) as client:
            async with client.stream("GET", file.download_url) as response:
                response.raise_for_status()
                data=bytearray()
                async for chunk in response.aiter_bytes():
                    data.extend(chunk)
                    if len(data)>4*1024*1024:
                        raise ValueError("Фото перевищує 4 МіБ.")
        raw=bytes(data)
        with Image.open(BytesIO(raw)) as image:
            mime=Image.MIME.get(image.format)
        if mime not in ("image/png","image/jpeg","image/webp") or file.mime_type not in ("",mime):
            raise ValueError("Потрібне фото JPEG, PNG або WebP.")
        verify_image(raw,mime)
        return raw,mime
    except (httpx.HTTPError,OSError,HTTPException,Image.DecompressionBombError):
        raise ValueError("Фото не вдалося прочитати або посилання прострочено. Додайте фото повторно.") from None
