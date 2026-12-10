from __future__ import annotations

import base64
import io

from PIL import Image
from renderer_client import RenderOptions

FRONT = RenderOptions(thetas=(30, 330, 0, 0), phis=(0, 0, 15, -30), img_size=1024, gap=0, bg_color="ffffff", lighting="neutral")
VIEW_NAMES = ("30 degrees left of the front", "30 degrees right of the front", "the front from slightly below",
              "the front from 30 degrees above")
GRID = RenderOptions(lighting="neutral")


def data_url(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def image_part(png: bytes, detail: str = "high") -> dict:
    return {"type": "input_image", "image_url": data_url(png), "detail": detail}


def shrink_part(part: dict, max_side: int) -> dict:
    header, _, payload = part["image_url"].partition(",")
    picture = Image.open(io.BytesIO(base64.b64decode(payload))).convert("RGB")
    width, height = picture.size
    if max(width, height) > max_side:
        scale = max_side / max(width, height)
        picture = picture.resize((max(1, round(width * scale)), max(1, round(height * scale))), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    picture.save(buffer, "PNG")
    return {**part, "image_url": data_url(buffer.getvalue())}


def as_png(image: bytes, max_side: int = 1024) -> bytes:
    picture = Image.open(io.BytesIO(image)).convert("RGB")
    picture.thumbnail((max_side, max_side))
    buffer = io.BytesIO()
    picture.save(buffer, "PNG")
    return buffer.getvalue()


def split_front(sheet: bytes) -> list[bytes]:
    picture = Image.open(io.BytesIO(sheet)).convert("RGB")
    half_w, half_h = picture.width // 2, picture.height // 2
    views = []
    for row in range(2):
        for col in range(2):
            tile = picture.crop((col * half_w, row * half_h, (col + 1) * half_w, (row + 1) * half_h))
            buffer = io.BytesIO()
            tile.save(buffer, "PNG")
            views.append(buffer.getvalue())
    return views
