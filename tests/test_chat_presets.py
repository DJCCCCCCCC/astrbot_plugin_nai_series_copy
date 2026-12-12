"""Exercise shared preset management through the chat command."""

import json
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import test_behavior as behavior
from test_behavior import Event, png


@unittest.skipIf(behavior.NaiSeriesPlugin is None, "Requires AstrBot")
class ChatPresetTests(unittest.IsolatedAsyncioTestCase):
    asyncTearDown = behavior.PluginTests.asyncTearDown

    async def asyncSetUp(self):
        from astrbot.core.config.astrbot_config import AstrBotConfig

        await behavior.PluginTests.asyncSetUp(self)
        self.event = Event()
        self.path = Path(self.directory.name) / "plugin_config.json"
        self.plugin.config["presets"][1]["id"] = "p5"
        self.plugin.config["llm_preset_nai5"] = "p5"
        self.plugin.config = AstrBotConfig(str(self.path), default_config=self.plugin.config)

    async def command(self, query):
        """Run a management command and require a text response.

        Args:
            query: Arguments after the chat command name.

        Returns:
            The response text.
        """
        replies = [item async for item in self.plugin.cmd_gallery(self.event, query)]
        self.assertEqual(len(replies), 1)
        self.assertIsInstance(replies[0], str)
        return replies[0]

    async def test_add_persists_for_dashboard_and_generation(self):
        await self.command(
            "添加 nai5 柔光 水彩 --画师 1.2::artist:abc::, soft light --负面 blurry --说明 测试"
        )
        preset = self.plugin._query_preset("nai5 柔光 水彩")
        saved = json.loads(self.path.read_text(encoding="utf-8-sig"))["presets"][-1]
        self.assertEqual(saved["__template_key"], "nai5")
        self.assertEqual(saved["id"], preset.id)
        request = SimpleNamespace(username="admin", query={"view": "presets"})
        with patch("astrbot_plugin_nai_series.main.web_request", request):
            library = json.loads((await self.plugin.library()).body)
        self.assertEqual(library["presets"][-1]["description"], "测试")
        result = self.plugin._request(self.plugin._model("nai5"), "cat", preset)
        self.assertEqual(result.prompt, "1.2::artist:abc::, soft light, cat")
        self.assertEqual(result.negative_prompt, "blurry")
        self.plugin.router.generate.assert_not_called()

    async def test_adding_does_not_overwrite_a_legacy_blank_id(self):
        existing = self.plugin.config["presets"][1]
        existing["id"] = "   "
        original = deepcopy(existing)
        await self.command("添加 nai5 水彩 --画师 watercolor")
        self.assertEqual(self.plugin.config["presets"][1], original)
        self.assertTrue(self.plugin._query_preset("nai5 水彩").id)

    async def test_astrbot_parses_weighted_tags_and_preview_options(self):
        command = behavior.CommandFilter(
            "nai预设", handler_md=SimpleNamespace(handler=behavior.NaiSeriesPlugin.cmd_gallery)
        )
        self.event.is_at_or_wake_command = True
        self.event.get_message_str = lambda: (
            "nai预设 添加 nai4 山间 水彩 --画师 1.2::soft lighting::, -1::haze::\n"
            "--试画 cat in the mountains --尺寸 横图"
        )
        self.assertTrue(command.filter(self.event, self.plugin.config))
        await self.command(**self.event.get_extra("parsed_params"))
        preset = self.plugin._query_preset("nai4 山间 水彩")
        self.assertEqual(preset.artist_prompt, "1.2::soft lighting::, -1::haze::")
        self.assertEqual(preset.preview_prompt, "cat in the mountains")
        self.assertEqual(preset.preview_size, "横图")
        self.assertIsNone(preset.negative_prompt)
        self.assertEqual(self.plugin.store.jobs(), [])

    async def test_partial_edits_preserve_selection_and_preview(self):
        plugin = self.plugin
        preview = plugin.store.preview_path(plugin._query_preset("nai5 B"))
        preview.write_bytes(png())
        plugin.store.put(plugin._key(self.event), {"presets": {"nai5": "B"}})
        await self.command("修改 nai5 p5 --改名 柔光 水彩 --负面 默认")
        preset = plugin._query_preset("nai5 柔光 水彩")
        self.assertEqual(preset.id, "p5")
        self.assertEqual(preset.artist_prompt, "style5")
        self.assertIsNone(preset.negative_prompt)
        self.assertEqual(plugin._preset(self.event, "nai5"), preset)
        self.assertEqual(plugin._preset(Event("2"), "nai5"), preset)
        self.assertEqual(plugin._llm_preset("nai5"), preset.id)
        self.assertEqual(plugin.store.preview_path(preset).read_bytes(), png())
        await self.command("修改 nai5 柔光 水彩 --负面 清空")
        self.assertEqual(plugin._query_preset("nai5 p5").negative_prompt, "")

    async def test_delete_requires_confirmation_and_only_clears_matching_references(self):
        plugin = self.plugin
        await self.command("添加 nai4 B --画师 marker")
        plugin._choose(self.event, "nai4", "B")
        plugin._choose(self.event, "nai5", "B")
        plugin.store.put(
            plugin._key(Event("2")), {"presets": {"nai5": "B"}, "last_request": {"prompt": "cat"}}
        )
        preview = plugin.store.preview_path(plugin._query_preset("nai5 B"))
        preview.write_bytes(png())
        self.assertIn("--确认", await self.command("删除 nai5 B"))
        self.assertEqual(plugin._query_preset("nai5 B").id, "p5")
        self.assertTrue(preview.exists())
        await self.command("删除 nai5 p5 --确认")
        self.assertFalse(preview.exists())
        self.assertIsNone(plugin._preset(self.event, "nai5"))
        self.assertIsNone(plugin._preset(Event("2"), "nai5"))
        self.assertEqual(plugin._state(Event("2")).last_request, {"prompt": "cat"})
        self.assertEqual(plugin._llm_preset("nai5"), "none")
        self.assertEqual(plugin._preset(self.event, "nai4").artist_prompt, "marker")
        saved = json.loads(self.path.read_text(encoding="utf-8-sig"))
        self.assertNotIn("p5", {item.get("id") for item in saved["presets"]})

    async def test_non_admin_cannot_write(self):
        with (
            patch.object(self.event, "is_admin", return_value=False),
            patch.object(type(self.plugin.config), "save_config") as save,
        ):
            for query in ("添加 nai5 C --画师 cat", "修改 nai5 B --画师 dog", "删除 nai5 B --确认"):
                self.assertIn("管理员", await self.command(query))
            save.assert_not_called()

    async def test_invalid_commands_do_not_save(self):
        original = deepcopy(dict(self.plugin.config))
        with patch.object(type(self.plugin.config), "save_config") as save:
            for query in (
                "添加 nai5 b --画师 style",
                "添加 nai5 p5 --画师 style",
                "修改 nai4 B --画师 style",
                "修改 nai5 B --画师",
                "修改 nai5 B --画师 one --画师 two",
                "修改 nai5 B --改名 none",
                "修改 nai5 B --尺寸 833x1216",
                "删除 nai5 不存在 --确认",
                "删除 nai5 B --确认 --说明 extra",
            ):
                with self.subTest(query=query):
                    await self.command(query)
                    self.assertEqual(self.plugin.config, original)
            save.assert_not_called()

    async def test_write_failure_rolls_back_defaults_and_session(self):
        plugin = self.plugin
        original = deepcopy(dict(plugin.config))
        session = {"presets": {"nai5": "B"}}
        plugin.store.put(plugin._key(self.event), session)
        preview = plugin.store.preview_path(plugin._query_preset("nai5 B"))
        preview.write_bytes(png())
        with patch.object(type(plugin.config), "save_config", side_effect=OSError) as save:
            for query in ("修改 nai5 B --改名 新名称", "删除 nai5 B --确认"):
                with self.subTest(query=query):
                    await self.command(query)
                    save.assert_called_once()
                    save.reset_mock()
                    self.assertEqual(plugin.config, original)
                    self.assertEqual(plugin.store.get(plugin._key(self.event)), session)
                    self.assertTrue(preview.exists())
