"""Package generated images as animated PNGs with a separate static cover."""

import io

from PIL import Image, ImageOps
from PIL.PngImagePlugin import Blend

APNG_COVER_LIMIT = 8 * 1024 * 1024
_IMAGE_LIMIT = 24 * 1024 * 1024
_GENERATED_PIXEL_LIMIT = 2048 * 2048


def _read_frame(data: bytes, *, cover: bool) -> Image.Image:
    """Decode the default frame, orient its pixels and discard embedded metadata.

    Args:
        data: PNG, JPEG or WebP bytes.
        cover: Whether to apply the upload limits and downsample a cover.

    Returns:
        A detached RGBA image.

    Raises:
        ValueError: The input is missing, too large or not a decodable image.
    """
    label = "封面" if cover else "生成图片"
    limit = APNG_COVER_LIMIT if cover else _IMAGE_LIMIT
    if not data or len(data) > limit:
        raise ValueError(f"{label}为空或超过 {limit // (1024 * 1024)} MiB")
    try:
        with Image.open(io.BytesIO(data), formats=("PNG", "JPEG", "WEBP")) as source:
            # Covers may be photos. Generated frames are kept at their original dimensions.
            pixel_limit = 24_000_000 if cover else _GENERATED_PIXEL_LIMIT
            if source.width * source.height > pixel_limit:
                raise ValueError(f"{label}像素过多，请缩小尺寸")
            ImageOps.exif_transpose(source, in_place=True)
            if cover:
                source.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
            frame = source.convert("RGBA")
            frame.info.clear()
            return frame
    except (OSError, SyntaxError, EOFError, Image.DecompressionBombError) as exc:
        raise ValueError(f"{label}无法读取，请使用有效的 PNG、JPEG 或 WebP 图片") from exc


def normalize_apng_cover(data: bytes) -> bytes:
    """Normalize a user-supplied cover to a bounded, metadata-free static PNG.

    Args:
        data: Uploaded PNG, JPEG or WebP image.

    Returns:
        PNG bytes suitable for storage and later use as a cover.

    Raises:
        ValueError: The upload is invalid or exceeds the input limits.
    """
    with _read_frame(data, cover=True) as frame, io.BytesIO() as output:
        frame.save(output, format="PNG")
        if output.tell() > APNG_COVER_LIMIT:
            # Even high-entropy RGBA pixels at this size fit in an 8 MiB PNG.
            frame.thumbnail((1400, 1400), Image.Resampling.LANCZOS)
            output.seek(0)
            output.truncate()
            frame.save(output, format="PNG")
        return output.getvalue()


def encode_apng(data: bytes, cover: bytes) -> bytes:
    """Encode a static fallback cover and an animation displaying the generated image.

    Args:
        data: Generated PNG, JPEG or WebP image.
        cover: Cover bytes from an upload or from normalize_apng_cover.

    Returns:
        APNG bytes with a default PNG image and two visually identical animation frames.

    Raises:
        ValueError: An image is invalid or the input or output exceeds the size limits.
    """
    with _read_frame(data, cover=False) as art, _read_frame(cover, cover=True) as poster:
        scale = min(art.width / poster.width, art.height / poster.height)
        size = (max(1, round(poster.width * scale)), max(1, round(poster.height * scale)))
        with (
            Image.new("RGBA", art.size) as canvas,
            poster.resize(size, Image.Resampling.LANCZOS) as fitted,
        ):
            canvas.paste(fitted, ((art.width - size[0]) // 2, (art.height - size[1]) // 2))
            # The transparent second frame composites over the first without duplicating its data.
            with Image.new("RGBA", art.size) as hold, io.BytesIO() as output:
                canvas.save(
                    output,
                    format="PNG",
                    save_all=True,
                    default_image=True,
                    append_images=[art, hold],
                    duration=[1000, 1000],
                    disposal=[0, 1],
                    blend=[0, 1],
                    loop=0,
                )
                if output.tell() > _IMAGE_LIMIT:
                    raise ValueError("封装后的 APNG 超过 24 MiB，请降低生成尺寸")
                return output.getvalue()


def restore_apng(data: bytes) -> bytes:
    """Extract the first animation frame of an APNG with a separate default cover.

    Args:
        data: Encoded APNG containing a static default image and at least one frame.

    Returns:
        A standalone, metadata-free RGBA PNG with the animation canvas dimensions.

    Raises:
        ValueError: The input is too large, unreadable, or lacks a separate cover.
    """
    if not data or len(data) > _IMAGE_LIMIT:
        raise ValueError("APNG 为空或超过 24 MiB")
    try:
        with Image.open(io.BytesIO(data), formats=("PNG",)) as source:
            if source.width * source.height > _GENERATED_PIXEL_LIMIT:
                raise ValueError("APNG 像素过多，请缩小尺寸")
            if not source.is_animated or not source.info.get("default_image"):
                raise ValueError("请提供带独立封面的 APNG 原文件")
            source.seek(1)
            # The default cover is outside the animation. Pillow would otherwise
            # composite an initial OVER frame against the cover rather than transparency.
            source.blend_op = Blend.OP_SOURCE
            full = (0, 0, *source.size)
            bbox = source.info.get("bbox", full)
            if bbox == full:
                frame = source.convert("RGBA")
            else:
                frame = Image.new("RGBA", source.size)
                with source.crop(bbox) as region:
                    frame.paste(region.convert("RGBA"), bbox)
            with frame, io.BytesIO() as output:
                frame.info.clear()
                frame.save(output, format="PNG")
                return output.getvalue()
    except (OSError, EOFError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("无法读取 APNG 动画帧，请发送完整的 APNG 原文件") from exc
