"""Exercise QQ chat record delivery with the real node serializer and a local OneBot mock."""

import base64
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import test_behavior as behavior


@unittest.skipIf(behavior.NaiSeriesPlugin is None, "Requires AstrBot")
class QQForwardTests(unittest.IsolatedAsyncioTestCase):
    finish = behavior.PluginTests.finish
    execute = behavior.PluginTests.execute

    async def asyncSetUp(self):
        await behavior.PluginTests.asyncSetUp(self)
        self.addAsyncCleanup(behavior.PluginTests.asyncTearDown, self)
        self.event = behavior.Event("456")
        self.event.unified_msg_origin = "qq-adapter:GroupMessage:456_123"
        self.event.get_platform_name = lambda: "aiocqhttp"
        self.event.get_self_id = lambda: "987"
        self.action = AsyncMock(return_value={"message_id": 12345})
        platform = SimpleNamespace(
            meta=lambda: SimpleNamespace(name="aiocqhttp"),
            get_client=lambda: SimpleNamespace(call_action=self.action),
        )
        self.plugin.context.get_platform_inst = MagicMock(return_value=platform)

    async def test_default_off_and_other_platforms_keep_direct_images(self):
        from astrbot.api.message_components import Image

        schema = json.loads((Path(__file__).parents[1] / "_conf_schema.json").read_text("utf-8"))
        self.assertIs(schema["qq_forward_enabled"]["default"], False)
        await self.execute(self.event, "nai5", "cat")
        self.plugin.config["qq_forward_enabled"] = True
        await self.execute(behavior.Event(), "nai5", "cat")
        self.action.assert_not_awaited()
        calls = self.plugin.context.send_message.await_args_list
        self.assertEqual(len(calls), 2)
        for call in calls:
            self.assertIsInstance(call.args[1].chain[0], Image)

    async def test_group_batch_sends_one_record_per_image_with_original_bytes(self):
        self.plugin.config["qq_forward_enabled"] = True
        replies = [item async for item in self.plugin.cmd_nai5(self.event, "cat --count 2")]
        self.assertIn("已提交", replies[0])
        self.plugin.config["qq_forward_enabled"] = False
        await self.finish()
        self.plugin.context.send_message.assert_not_awaited()
        self.plugin.context.get_platform_inst.assert_called_with("qq-adapter")
        self.assertEqual(self.action.await_count, 2)
        for call in self.action.await_args_list:
            self.assertEqual(call.args, ("send_group_forward_msg",))
            self.assertEqual(call.kwargs["group_id"], 123)
            self.assertEqual(call.kwargs["self_id"], 987)
            self.assertNotIn("user_id", call.kwargs)
            (node,) = call.kwargs["messages"]
            self.assertEqual(node["type"], "node")
            self.assertEqual(node["data"]["user_id"], "987")
            (image,) = node["data"]["content"]
            self.assertEqual(image["type"], "image")
            self.assertEqual(
                image["data"]["file"], "base64://" + base64.b64encode(behavior.png()).decode()
            )

    async def test_missing_bot_id_stops_before_generation(self):
        self.plugin.config["qq_forward_enabled"] = True
        self.event.get_self_id = lambda: ""
        replies = [item async for item in self.plugin.cmd_nai5(self.event, "cat")]
        self.assertIn("机器人账号", replies[0])
        self.plugin.router.generate.assert_not_awaited()
        self.action.assert_not_awaited()

    async def test_reference_notice_stays_inside_the_record(self):
        self.plugin.config["qq_forward_enabled"] = True
        self.plugin.router.precise_reference_routes = ["primary"]
        reference = self.plugin.store.save_reference(self.plugin._key(self.event), behavior.png())
        job = await self.execute(
            self.event, "nai5", "cat", flags={"ref": "角色", "precise_reference_id": reference}
        )
        self.assertEqual(job["state"], "delivered")
        self.plugin.context.send_message.assert_not_awaited()
        self.action.assert_awaited_once()
        (node,) = self.action.await_args.kwargs["messages"]
        pic, notice = node["data"]["content"]
        self.assertEqual(pic["type"], "image")
        self.assertEqual(notice["type"], "text")
        self.assertIn("精准参考", notice["data"]["text"])

    async def test_private_tool_and_manual_retrieval_follow_current_switch(self):
        from astrbot.api.message_components import Image

        self.plugin.config.update(qq_forward_enabled=True, enable_llm_tool=True)
        self.event.unified_msg_origin = "qq-adapter:FriendMessage:456"
        await self.plugin.generate_as_tool(self.event, "nai5", {"prompt": "cat"})
        await self.finish()
        job = self.plugin.store.jobs()[0]
        self.assertEqual(job["state"], "delivered")
        self.assertEqual([r async for r in self.plugin.cmd_retrieve(self.event, job["id"])], [])
        self.assertEqual(self.action.await_count, 2)
        for call in self.action.await_args_list:
            self.assertEqual(call.args, ("send_private_forward_msg",))
            self.assertEqual(call.kwargs["user_id"], 456)
            self.assertEqual(call.kwargs["self_id"], 987)
            self.assertNotIn("group_id", call.kwargs)
        self.plugin.config["qq_forward_enabled"] = False
        replies = [r async for r in self.plugin.cmd_retrieve(self.event, job["id"])]
        self.assertIsInstance(replies[0][0], Image)
        self.assertEqual(self.action.await_count, 2)
        self.plugin.router.generate.assert_awaited_once()

    async def test_timeout_keeps_image_without_direct_fallback_or_regeneration(self):
        from astrbot.api.message_components import Plain

        self.plugin.config["qq_forward_enabled"] = True
        self.action.side_effect = TimeoutError("sensitive")
        job = await self.execute(self.event, "nai5", "cat")
        self.assertEqual(job["state"], "send_unknown")
        self.assertEqual(self.plugin.store.image_path(job["id"]).read_bytes(), behavior.png())
        self.assertNotIn("sensitive", job["generation_error"])
        self.action.assert_awaited_once()
        self.plugin.router.generate.assert_awaited_once()
        self.plugin.context.send_message.assert_awaited_once()
        (notice,) = self.plugin.context.send_message.await_args.args[1].chain
        self.assertIsInstance(notice, Plain)
        self.assertIn(f"/nai取图 {job['id']}", notice.text)

    async def test_disguise_uploads_file_and_restore_forwards_ordinary_image(self):
        from astrbot.api.message_components import File
        from astrbot_plugin_nai_series.storage import APNG_COVER_KEY

        self.plugin.config["qq_forward_enabled"] = True
        cover = self.plugin.store.save_reference(APNG_COVER_KEY, behavior.png())
        self.plugin.store.put(APNG_COVER_KEY, cover)
        job = await self.execute(self.event, "nai5", "cat", flags={"伪装": True})
        self.assertEqual(job["state"], "delivered")
        path = self.plugin.store.apng_path(job["id"])
        self.event.get_messages = lambda: [File(name=path.name, file=str(path))]
        self.assertEqual([r async for r in self.plugin.cmd_nai5(self.event, "--还原")], [])
        self.assertEqual(
            [call.args[0] for call in self.action.await_args_list],
            ["upload_group_file", "send_group_forward_msg"],
        )
        self.plugin.context.send_message.assert_not_awaited()
        self.plugin.router.generate.assert_awaited_once()
