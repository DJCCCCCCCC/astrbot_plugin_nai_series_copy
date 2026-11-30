import io
import struct
import unittest
import zlib

from astrbot_plugin_nai_series.apng import (
    APNG_COVER_LIMIT,
    encode_apng,
    normalize_apng_cover,
    restore_apng,
)
from PIL import Image
from PIL.PngImagePlugin import PngInfo


class ApngTests(unittest.TestCase):
    def test_static_fallback_cover_and_animation_pixels(self):
        info = PngInfo()
        info.add_text("Comment", "private generation metadata")
        art = Image.new("RGBA", (8, 4), (80, 90, 100, 140))
        art.putpixel((7, 3), (155, 40, 12, 255))
        art_bytes = io.BytesIO()
        art.save(art_bytes, format="PNG", pnginfo=info)
        cover = io.BytesIO()
        Image.new("RGB", (1, 1), "red").save(cover, format="PNG", pnginfo=info)

        encoded = encode_apng(art_bytes.getvalue(), normalize_apng_cover(cover.getvalue()))
        self.assertNotIn(b"private generation metadata", encoded)

        # A static PNG reader uses IDAT and ignores APNG's ancillary chunks.
        static = bytearray(encoded[:8])
        pos = 8
        while pos < len(encoded):
            length = struct.unpack_from(">I", encoded, pos)[0]
            end = pos + length + 12
            if encoded[pos + 4 : pos + 8] not in {b"acTL", b"fcTL", b"fdAT"}:
                static.extend(encoded[pos:end])
            pos = end
        with Image.open(io.BytesIO(static)) as fallback:
            self.assertEqual(fallback.size, art.size)
            self.assertEqual(fallback.getbbox(), (2, 0, 6, 4))
            self.assertEqual(fallback.getpixel((3, 1)), (255, 0, 0, 255))
        with Image.open(io.BytesIO(encoded)) as animation:
            self.assertTrue(animation.default_image)
            self.assertEqual(animation.n_frames, 3)
            for index in (1, 2):
                animation.seek(index)
                self.assertEqual(animation.convert("RGBA").tobytes(), art.tobytes())
        with Image.open(io.BytesIO(normalize_apng_cover(encoded))) as poster:
            self.assertEqual(poster.n_frames, 1)
            self.assertEqual(poster.getbbox(), (2, 0, 6, 4))
        with Image.open(io.BytesIO(restore_apng(encoded))) as restored:
            self.assertEqual(restored.format, "PNG")
            self.assertEqual(restored.size, art.size)
            self.assertEqual(restored.n_frames, 1)
            self.assertEqual(restored.info, {})
            self.assertEqual(restored.tobytes(), art.tobytes())

    def test_restore_initial_partial_frame_ignores_poster_and_metadata(self):
        poster = Image.new("RGBA", (6, 4), "red")
        artwork = Image.new("RGBA", (3, 2), (23, 91, 55, 123))
        info = PngInfo()
        info.add_text("Comment", "private upstream metadata")
        packed = io.BytesIO()
        poster.save(
            packed,
            format="PNG",
            save_all=True,
            default_image=True,
            append_images=[artwork],
            blend=[1],
            duration=[100],
            pnginfo=info,
        )
        self.assertIn(b"private upstream metadata", packed.getvalue())
        with Image.open(io.BytesIO(restore_apng(packed.getvalue()))) as restored:
            self.assertEqual(restored.size, poster.size)
            self.assertEqual(restored.getbbox(), (0, 0, *artwork.size))
            self.assertEqual(restored.getpixel((0, 0)), artwork.getpixel((0, 0)))
            self.assertEqual(restored.info, {})

    def test_restore_requires_animation_and_independent_cover(self):
        image = Image.new("RGB", (2, 2), "red")
        plain = io.BytesIO()
        image.save(plain, format="PNG")
        animation = io.BytesIO()
        image.save(animation, format="PNG", save_all=True, append_images=[Image.new("RGB", (2, 2))])
        for data in (plain.getvalue(), animation.getvalue()):
            with self.subTest(length=len(data)):
                with self.assertRaisesRegex(ValueError, "带独立封面的 APNG"):
                    restore_apng(data)
        with self.assertRaisesRegex(ValueError, "无法读取 APNG"):
            restore_apng(b"broken")
        with self.assertRaisesRegex(ValueError, "超过 24 MiB"):
            restore_apng(b"x" * (24 * 1024 * 1024 + 1))

    def test_cover_formats_exif_orientation_and_metadata(self):
        source = Image.new("RGB", (5, 9), "blue")
        exif = Image.Exif()
        exif[274] = 6
        exif[315] = "private owner"
        for image_format in ("JPEG", "PNG", "WEBP"):
            with self.subTest(image_format=image_format):
                original = io.BytesIO()
                source.save(original, format=image_format, exif=exif)
                normalized = normalize_apng_cover(original.getvalue())
                with Image.open(io.BytesIO(normalized)) as image:
                    self.assertEqual(image.format, "PNG")
                    self.assertEqual(image.size, (9, 5))
                    self.assertEqual(dict(image.getexif()), {})
                    self.assertEqual(image.info, {})

    def test_invalid_cover_and_generated_images(self):
        valid = io.BytesIO()
        Image.new("RGB", (2, 2)).save(valid, format="PNG")
        unsupported = io.BytesIO()
        Image.new("RGB", (2, 2)).save(unsupported, format="GIF")
        for data in (b"", b"invalid", unsupported.getvalue(), b"x" * (APNG_COVER_LIMIT + 1)):
            with self.subTest(length=len(data)):
                with self.assertRaisesRegex(ValueError, "封面"):
                    normalize_apng_cover(data)
                with self.assertRaisesRegex(ValueError, "封面"):
                    encode_apng(valid.getvalue(), data)
        with self.assertRaisesRegex(ValueError, "生成图片"):
            encode_apng(unsupported.getvalue(), valid.getvalue())

    def test_pixel_limits_are_checked_before_loading_pixels(self):
        valid = io.BytesIO()
        Image.new("RGB", (1, 1)).save(valid, format="PNG")
        # Change only IHDR so the test can exercise the limit without allocating a huge image.
        oversized = bytearray(valid.getvalue())
        struct.pack_into(">II", oversized, 16, 5000, 5001)
        struct.pack_into(">I", oversized, 29, zlib.crc32(oversized[12:29]))
        with self.assertRaisesRegex(ValueError, "封面像素过多"):
            normalize_apng_cover(bytes(oversized))
        with self.assertRaisesRegex(ValueError, "生成图片像素过多"):
            encode_apng(bytes(oversized), valid.getvalue())
        with self.assertRaisesRegex(ValueError, "APNG 像素过多"):
            restore_apng(bytes(oversized))
