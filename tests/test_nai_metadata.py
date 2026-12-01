import gzip
import io
import json
import sys
import unittest
from pathlib import Path

from PIL import Image
from PIL.PngImagePlugin import PngInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from astrbot_plugin_nai_series.nai_metadata import read_nai_metadata


def make_png(fields=None, hidden=b""):
    """Build a PNG from text fields and optional column-major bitstream bytes.

    Args:
        fields: PNG text fields, including the optional Comment JSON string.
        hidden: Packed bits to embed in the alpha channel.

    Returns:
        Encoded PNG bytes.
    """
    info = PngInfo()
    for key, value in (fields or {}).items():
        info.add_itxt(key, value, zip=True)
    with Image.new("RGBA", (171, 89), (16, 91, 121, 255)) as image:
        pixels = image.load()
        for byte_index, byte in enumerate(hidden):
            for bit_index, digit in enumerate(f"{byte:08b}"):
                x, y = divmod(byte_index * 8 + bit_index, image.height)
                pixels[x, y] = (16, 91, 121, 254 + int(digit))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", pnginfo=info)
        return buffer.getvalue()


class MetadataTests(unittest.TestCase):
    def test_reads_legacy_comment_and_only_known_fields(self):
        fields = {
            "Software": "NovelAI",
            "Source": "Stable Diffusion XL",
            "Description": "overridden description",
            "Comment": json.dumps(
                {
                    "prompt": "cat",
                    "uc": "blurry",
                    "seed": 0,
                    "scale": 5.5,
                    "steps": 25,
                    "sampler": "k_euler",
                    "noise_schedule": {"key": "PRIVATE"},
                    "signed_hash": "PRIVATE",
                    "reference_image": "PRIVATE",
                }
            ),
        }
        metadata = read_nai_metadata(make_png(fields))
        self.assertEqual(
            (metadata.prompt, metadata.negative_prompt, metadata.characters), ("cat", "blurry", ())
        )
        self.assertEqual(
            dict(metadata.parameters),
            {
                "模型": "Stable Diffusion XL",
                "图片尺寸": "171×89",
                "种子": "0",
                "CFG": "5.5",
                "步数": "25",
                "采样器": "k_euler",
            },
        )
        self.assertNotIn("PRIVATE", repr(metadata))

    def test_v4_and_v5_captions_match_by_original_position(self):
        for version in (3, 4):
            with self.subTest(version=version):
                comment = {
                    "params_version": version,
                    "prompt": "flat fallback",
                    "uc": "flat negative",
                    "v4_prompt": {
                        "caption": {
                            "base_caption": "彩色街道",
                            "char_captions": [
                                {"char_caption": "red scarf"},
                                {},
                                {"char_caption": "blue hat"},
                            ],
                        }
                    },
                    "v4_negative_prompt": {
                        "caption": {
                            "base_caption": "模糊",
                            "char_captions": [
                                {"char_caption": "green scarf"},
                                {"char_caption": "wet"},
                            ],
                        }
                    },
                }
                metadata = read_nai_metadata(make_png({"Comment": json.dumps(comment)}))
                self.assertEqual((metadata.prompt, metadata.negative_prompt), ("彩色街道", "模糊"))
                self.assertEqual(
                    metadata.characters,
                    (("red scarf", "green scarf"), ("", "wet"), ("blue hat", "")),
                )

    def test_hidden_gzip_envelope_and_broken_visible_fallback(self):
        for comment in (
            {"prompt": "海边", "negative_prompt": "blur"},
            json.dumps({"prompt": "海边", "negative_prompt": "blur"}),
        ):
            envelope = json.dumps({"Software": "NovelAI", "Comment": comment}).encode()
            packed = gzip.compress(envelope)
            raw = b"stealth_pngcomp" + (len(packed) * 8).to_bytes(4, "big") + packed
            for visible in (
                {},
                {"Software": "NovelAI", "Comment": "broken"},
                {"Software": "NovelAI", "Description": "incomplete"},
            ):
                hidden = read_nai_metadata(make_png(visible, raw))
                self.assertEqual((hidden.prompt, hidden.negative_prompt), ("海边", "blur"))
            metadata = read_nai_metadata(
                make_png({"Software": "NovelAI", "Comment": '{"prompt":"visible"}'}, raw)
            )
            self.assertEqual(metadata.prompt, "visible")

    def test_rejects_random_comments_and_malformed_metadata(self):
        for data in (
            b"bad image",
            make_png({"Description": "unrelated"}),
            make_png({"Software": "PhotoEditor", "Comment": '{"prompt":"potato","steps":3}'}),
            make_png({"Software": "NovelAI", "Comment": "{"}),
        ):
            with self.assertRaisesRegex(ValueError, "PNG|元数据"):
                read_nai_metadata(data)
        bomb = gzip.compress(b" " * (1024 * 1024 + 1))
        invalid_contents = (
            (17, b"bad"),
            (0xFFFF_FFF8, b""),
            (24, b"bad"),
            (len(bomb) * 8, bomb),
        )
        for bit_length, content in invalid_contents:
            with self.subTest(bit_length=bit_length):
                with self.assertRaisesRegex(ValueError, "隐藏元数据"):
                    read_nai_metadata(
                        make_png(
                            hidden=b"stealth_pngcomp" + bit_length.to_bytes(4, "big") + content
                        )
                    )
