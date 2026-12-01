"""Read the generation settings embedded in original NovelAI PNG files."""

import io
import json
import zlib
from dataclasses import dataclass
from itertools import zip_longest

from PIL import Image

_TEXT_LIMIT = 1024 * 1024
_MAGIC = b"stealth_pngcomp"


@dataclass(frozen=True)
class NaiMetadata:
    prompt: str
    negative_prompt: str
    characters: tuple[tuple[str, str], ...]
    parameters: tuple[tuple[str, str], ...]


def _stealth_metadata(image: Image.Image) -> dict | None:
    """Read the gzip envelope from the column-major alpha bits, when present.

    Args:
        image: Loaded PNG frame with dimensions already checked.

    Returns:
        Decoded metadata envelope, or None when the marker is absent.

    Raises:
        ValueError: The declared data is truncated, oversized or malformed.
    """
    capacity = image.width * image.height // 8
    if capacity < len(_MAGIC) + 4:
        return None
    if "A" in image.getbands():
        alpha = image.getchannel("A")
    elif "transparency" in image.info:
        with image.convert("RGBA") as rgba:
            alpha = rgba.getchannel("A")
    else:
        return None
    with alpha:
        pixels = alpha.load()
        bits = (pixels[x, y] & 1 for x in range(image.width) for y in range(image.height))

        def take(count):
            """Consume whole bytes in most-significant-bit order.

            Args:
                count: Number of bytes within the checked image capacity.

            Returns:
                Bytes reconstructed from the alpha channel.
            """
            packed = bytearray(count)
            for index in range(count):
                value = 0
                for _ in range(8):
                    value = (value << 1) | next(bits)
                packed[index] = value
            return packed

        if take(len(_MAGIC)) != _MAGIC:
            return None
        length, remainder = divmod(int.from_bytes(take(4), "big"), 8)
        if remainder or not 0 < length <= min(_TEXT_LIMIT, capacity - len(_MAGIC) - 4):
            raise ValueError("PNG 隐藏元数据长度无效，请重新发送原始文件")
        compressed = take(length)
    try:
        decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
        raw = decoder.decompress(compressed, _TEXT_LIMIT + 1)
        if len(raw) > _TEXT_LIMIT or not decoder.eof or decoder.unused_data:
            raise ValueError
        envelope = json.loads(raw.decode("utf-8"))
        if not isinstance(envelope, dict):
            raise ValueError
    except (ValueError, zlib.error, RecursionError) as exc:
        raise ValueError("PNG 隐藏元数据损坏或超过 1 MiB，请重新发送原始文件") from exc
    return envelope


def _generation_fields(envelope: dict, size: tuple[int, int]) -> NaiMetadata | None:
    """Extract known NovelAI fields from a PNG text or decoded alpha envelope.

    Args:
        envelope: Original metadata fields.
        size: Image width and height.

    Returns:
        Whitelisted fields when the envelope has recognizable NovelAI metadata.

    Raises:
        ValueError: A marked NovelAI comment is malformed or too large.
    """
    software = envelope.get("Software")
    source = envelope.get("Source")
    marked = (isinstance(software, str) and software.strip().lower() == "novelai") or (
        isinstance(source, str) and source.lower().startswith("novelai ")
    )
    comment = envelope.get("Comment", {})
    if isinstance(comment, str):
        try:
            if len(comment) > _TEXT_LIMIT:
                raise ValueError
            comment = json.loads(comment)
        except (ValueError, RecursionError) as exc:
            if marked:
                raise ValueError("NovelAI 的 Comment 元数据损坏或超过 1 MiB") from exc
            return None
    if not isinstance(comment, dict):
        return None
    model = comment.get("model")
    caption_sets = []
    for key in ("v4_prompt", "v4_negative_prompt"):
        section = comment.get(key)
        caption = section.get("caption") if isinstance(section, dict) else None
        caption_sets.append(caption if isinstance(caption, dict) else {})
    if not (
        marked
        or any("base_caption" in caption for caption in caption_sets)
        or (isinstance(model, str) and model.startswith("nai-diffusion-"))
    ):
        return None

    def text(value):
        return value.strip() if isinstance(value, str) else ""

    positive, negative = caption_sets
    prompt = (
        text(positive.get("base_caption"))
        or text(comment.get("prompt"))
        or text(envelope.get("Description"))
    )
    negative_prompt = (
        text(negative.get("base_caption"))
        or text(comment.get("uc"))
        or text(comment.get("negative_prompt"))
    )
    channels = []
    for caption in caption_sets:
        items = caption.get("char_captions")
        if isinstance(items, list) and len(items) > 64:
            raise ValueError("角色元数据超过 64 组，请检查原始 PNG 文件")
        channels.append(
            [text(item.get("char_caption")) if isinstance(item, dict) else "" for item in items]
            if isinstance(items, list)
            else []
        )
    characters = tuple(zip_longest(*channels, fillvalue=""))
    if not (prompt or negative_prompt or any(pos or neg for pos, neg in characters)):
        return None
    parameters = []
    model = text(model) or text(source)
    if model and len(model) <= 200:
        parameters.append(("模型", model))
    parameters.append(("图片尺寸", f"{size[0]}×{size[1]}"))
    for key, label in (
        ("steps", "步数"),
        ("scale", "CFG"),
        ("cfg_rescale", "CFG Rescale"),
        ("sampler", "采样器"),
        ("noise_schedule", "噪声调度"),
        ("seed", "种子"),
        ("strength", "图生图强度"),
        ("noise", "噪声"),
        ("sm", "SMEA"),
        ("sm_dyn", "动态 SMEA"),
    ):
        value = comment.get(key)
        if isinstance(value, (str, int, float)) and len(str(value)) <= 200 and str(value).strip():
            parameters.append((label, str(value)))
    return NaiMetadata(prompt, negative_prompt, characters, tuple(parameters))


def read_nai_metadata(data: bytes) -> NaiMetadata:
    """Read NovelAI generation metadata from an original PNG.

    Args:
        data: Original image bytes, including any embedded text or alpha channel.

    Returns:
        Base prompts, aligned character captions and labeled generation settings.

    Raises:
        ValueError: The image exceeds limits, is corrupt or lacks usable metadata.
    """
    if not data or len(data) > 24 * 1024 * 1024:
        raise ValueError("图片为空或超过 24 MiB，请发送原始 PNG 文件")
    try:
        try:
            source = Image.open(io.BytesIO(data), formats=("PNG",))
        except ValueError as exc:
            raise ValueError("PNG 头部或文本数据无效，请重新发送原始 PNG") from exc
        with source as image:
            if image.width * image.height > 16_000_000:
                raise ValueError("PNG 超过 1600 万像素的读取上限")
            try:
                image.load()
            except ValueError as exc:
                raise ValueError("PNG 像素或文本数据无效，请重新发送原始 PNG") from exc
            visible_error = None
            try:
                visible = _generation_fields(image.info, image.size)
            except ValueError as exc:
                visible_error = exc
                visible = None
            if visible and image.info.get("Comment"):
                return visible
            hidden = _stealth_metadata(image)
            if hidden:
                metadata = _generation_fields(hidden, image.size)
                if metadata:
                    return metadata
            if visible:
                return visible
            if visible_error:
                raise visible_error
    except (OSError, SyntaxError, EOFError, Image.DecompressionBombError) as exc:
        raise ValueError("无法读取图片，请发送有效的原始 PNG 文件") from exc
    raise ValueError("未找到可读的 NovelAI 生图元数据，请以文件形式发送原始 PNG")
