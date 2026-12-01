import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, call, patch

from astrbot.api.message_components import File, Image, Reply
from astrbot_plugin_nai_series.references import resolve_apng_attachment, resolve_image_attachment
from PIL import Image as PillowImage


def png(color="blue"):
    with io.BytesIO() as output:
        PillowImage.new("RGB", (2, 2), color).save(output, format="PNG")
        return output.getvalue()


def event(chain, *, raw=None, group_id=""):
    return SimpleNamespace(
        get_messages=lambda: chain,
        get_group_id=lambda: group_id,
        message_obj=SimpleNamespace(raw_message=raw),
        bot=SimpleNamespace(call_action=AsyncMock(return_value={})),
    )


class ApngAttachmentTests(unittest.IsolatedAsyncioTestCase):
    async def test_local_platform_file_directly_attached_or_quoted(self):
        data = png()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "local.apng"
            path.write_bytes(data)
            component = File(name="local.apng", file=path.as_uri())
            direct = event([component])
            quoted = event([Reply(id="123", chain=[component])])
            for message in (direct, quoted):
                self.assertEqual(await resolve_apng_attachment(message), data)
                message.bot.call_action.assert_not_awaited()

    async def test_group_quote_file_id_resolves_in_current_group(self):
        quote = {"type": "reply", "data": {"id": 123}}
        file_segment = {"type": "file", "data": {"file_id": "opaque-id", "file_name": "art.apng"}}
        group = event([quote], group_id="456")
        url = "https://cdn.example/apng"
        group.bot.call_action.side_effect = [
            {"data": {"message": [file_segment]}},
            {"data": {"url": url}},
        ]
        data = png()
        with patch("astrbot_plugin_nai_series.references.download_image", return_value=data) as get:
            self.assertEqual(await resolve_apng_attachment(group), data)
        group.bot.call_action.assert_has_awaits(
            [
                call("get_msg", message_id=123),
                call("get_group_file_url", group_id=456, file_id="opaque-id"),
            ]
        )
        self.assertEqual(get.await_args.args[0], url)

    async def test_private_file_id_resolves_via_private_action(self):
        direct = event([], raw={"message": [{"type": "file", "data": {"file_id": "opaque-id"}}]})
        url = "https://cdn.example/asset"
        direct.bot.call_action.return_value = {"url": url}
        data = png()
        with patch("astrbot_plugin_nai_series.references.download_image", return_value=data) as get:
            self.assertEqual(await resolve_apng_attachment(direct), data)
        direct.bot.call_action.assert_awaited_once_with("get_private_file_url", file_id="opaque-id")
        self.assertEqual(get.await_args.args[0], url)

    async def test_image_and_file_share_attachment_order(self):
        data = png("red")
        url = "https://cdn.example/file"
        direct = event([Image.fromBytes(png()), File(name="reference.png", url=url)])
        with patch("astrbot_plugin_nai_series.references.download_image", return_value=data) as get:
            with self.assertRaisesRegex(ValueError, "--image"):
                await resolve_apng_attachment(direct)
            self.assertEqual(await resolve_apng_attachment(direct, "2"), data)
        self.assertEqual(get.await_args.args[0], url)

    async def test_raw_paths_text_and_forward_content_are_ignored(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "looks-valid.png"
            path.write_bytes(png())
            direct = event(
                [
                    str(path),
                    "[CQ:file,url=https://cdn.example/file]",
                    File(name=str(path)),
                    {"type": "file", "data": {"file": str(path), "path": str(path)}},
                    {"type": "image", "data": {"file": str(path), "path": str(path)}},
                    {"type": "forward", "data": {"id": "other-message"}},
                ]
            )
            with self.assertRaisesRegex(ValueError, "原文件"):
                await resolve_apng_attachment(direct)
            with self.assertRaisesRegex(ValueError, "原图"):
                await resolve_image_attachment(direct)
            direct.bot.call_action.assert_not_awaited()

    async def test_non_png_download_is_rejected(self):
        direct = event([File(name="broken.apng", url="https://cdn.example/broken")])
        with patch("astrbot_plugin_nai_series.references.download_image", return_value=b"bad"):
            with self.assertRaisesRegex(ValueError, "无法读取"):
                await resolve_apng_attachment(direct)
            with self.assertRaisesRegex(ValueError, "无法读取"):
                await resolve_image_attachment(direct)

    async def test_general_resolver_keeps_original_image_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            for suffix, image_format in (("png", "PNG"), ("jpg", "JPEG"), ("webp", "WEBP")):
                with self.subTest(image_format=image_format):
                    path = Path(directory) / f"reference.{suffix}"
                    PillowImage.new("RGB", (2, 2), "red").save(path, format=image_format)
                    original = path.read_bytes()
                    image = Image.fromBytes(original)
                    file = File(name=path.name, file=path.as_uri())
                    for message in (event([image]), event([Reply(id="123", chain=[file])])):
                        self.assertEqual(await resolve_image_attachment(message), original)
                        message.bot.call_action.assert_not_awaited()
                    if image_format != "PNG":
                        with self.assertRaisesRegex(ValueError, "PNG/APNG"):
                            await resolve_apng_attachment(event([image]))

    async def test_general_resolver_uses_protected_download_for_file_ids(self):
        direct = event([], raw={"message": [{"type": "file", "data": {"file_id": "opaque-id"}}]})
        direct.bot.call_action.return_value = {"url": "https://127.0.0.1/image"}
        with patch("aiohttp.ClientSession") as session:
            with self.assertRaisesRegex(ValueError, "无法读取"):
                await resolve_image_attachment(direct)
        direct.bot.call_action.assert_awaited_once_with("get_private_file_url", file_id="opaque-id")
        session.assert_not_called()
