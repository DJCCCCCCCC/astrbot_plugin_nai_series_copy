"""Check per-preset sampling parameters across chat, dashboard and queued jobs."""

import json
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import test_behavior as behavior
import test_chat_presets as chat
from astrbot_plugin_nai_series.models import parse_presets

PARAMETERS = {
    "steps": 23,
    "scale": 6.5,
    "cfg_rescale": 0,
    "sampler": "k_euler",
    "noise_schedule": "karras",
    "seed": 0,
    "sm": True,
    "sm_dyn": True,
}


@unittest.skipIf(behavior.NaiSeriesPlugin is None, "Requires AstrBot")
class PresetParameterTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = chat.ChatPresetTests.asyncSetUp
    asyncTearDown = behavior.PluginTests.asyncTearDown
    command = chat.ChatPresetTests.command
    finish = behavior.PluginTests.finish

    async def test_config_templates_keep_blank_and_zero_distinct(self):
        from astrbot.dashboard.services.config_service import validate_config

        schema = json.loads(
            (Path(__file__).parents[1] / "_conf_schema.json").read_text(encoding="utf-8")
        )
        for family in ("nai4", "nai5"):
            fields = schema["presets"]["templates"][family]["items"]
            self.assertTrue(PARAMETERS.keys() <= fields.keys())
            await self.command(f"添加 {family} 测试 --步数 17 --种子 0 --CFG重缩放 0")
            entry = self.plugin.config["presets"][-1]
            errors, config = validate_config({"presets": [entry]}, schema, is_core=False)
            self.assertFalse(errors)
            preset = parse_presets(config["presets"])[0]
            self.assertEqual((preset.steps, preset.seed, preset.cfg_rescale), (17, 0, 0))
            self.assertIsNone(preset.scale)
            self.assertIsNone(preset.sampler)

    async def test_invalid_plugin_setting_only_blocks_affected_preset_until_fixed(self):
        plugin = self.plugin
        plugin.config["presets"][1].update(steps="invalid", seed="0")
        plugin._request("nai4", "cat", plugin._query_preset("nai4 A"))
        with self.assertRaisesRegex(ValueError, "步数"):
            plugin._submit(self.event, "nai5", "cat")
        self.assertFalse(plugin.queue.tasks)
        await self.command("修改 nai5 B --步数 19")
        request = plugin._request("nai5", "cat", plugin._query_preset("nai5 B"))
        self.assertEqual((request.steps, request.seed), (19, 0))

    async def test_reroll_uses_a_new_seed_and_keeps_the_other_settings(self):
        plugin = self.plugin
        plugin.config["presets"][1].update(PARAMETERS)
        plugin._submit(self.event, plugin._model("nai5"), "cat")
        await self.finish()
        self.assertEqual(plugin._state(self.event).last_request["seed"], 0)
        replies = [item async for item in plugin.cmd_reroll(self.event)]
        self.assertIn("已提交", replies[0])
        await self.finish()
        request = plugin.router.generate.await_args.args[0]
        self.assertEqual(
            {key: getattr(request, key) for key in PARAMETERS},
            {**PARAMETERS, "seed": None},
        )

    async def test_smea_changes_and_blank_fields_keep_model_defaults(self):
        plugin = self.plugin
        plugin.config["presets"][0].update(
            steps="", scale="", cfg_rescale="", sampler="", noise_schedule="", seed=""
        )
        plugin.config.update(scale_nai4=4.25, sampler_nai4="k_euler", noise_schedule_nai4="native")
        await self.command("修改 nai4 A --动态SMEA 开")
        model = plugin._model("nai4")
        request = plugin._request(model, "cat", plugin._preset(self.event, model))
        self.assertEqual((request.steps, request.scale, request.seed), (23, 4.25, None))
        self.assertEqual((request.sampler, request.noise_schedule), ("k_euler", "native"))
        self.assertTrue(request.sm and request.sm_dyn)
        await self.command("修改 nai4 A --SMEA 关")
        preset = plugin._preset(self.event, model)
        self.assertFalse(preset.sm or preset.sm_dyn)

    async def test_chat_edits_keep_parameters_and_support_restoring_defaults(self):
        plugin = self.plugin
        plugin.config.update(cfg_rescale_nai5=0.7, noise_schedule_nai5="native")
        await self.command(
            "修改 nai5 B --步数 23 --CFG 6.5 --CFG重缩放 0 --采样器 k_euler "
            "--噪声调度 karras --种子 0 --SMEA 开 --动态SMEA 开"
        )
        await self.command("修改 nai5 B --改名 水彩")
        saved = json.loads(self.path.read_text(encoding="utf-8-sig"))
        preset = parse_presets(saved["presets"])[1]
        self.assertEqual(preset.name, "水彩")
        self.assertEqual({key: getattr(preset, key) for key in PARAMETERS}, PARAMETERS)
        model = plugin._model("nai5")
        request = plugin._request(model, "cat", plugin._preset(self.event, model))
        self.assertEqual({key: getattr(request, key) for key in PARAMETERS}, PARAMETERS)

        await self.command(
            "修改 nai5 水彩 --步数 默认 --种子 默认 --CFG重缩放 默认 --动态SMEA 关 --SMEA 关"
        )
        request = plugin._request(model, "cat", plugin._preset(self.event, model))
        self.assertEqual((request.seed, request.steps, request.cfg_rescale), (None, 28, 0.7))
        self.assertFalse(request.sm)
        self.assertFalse(request.sm_dyn)
        self.assertEqual((request.scale, request.noise_schedule), (6.5, "karras"))

    async def test_dashboard_save_options_and_canvas_overrides(self):
        plugin = self.plugin
        row = {**asdict(plugin._query_preset("nai5 B")), "family": "nai5", **PARAMETERS}
        row["seed"] = 4294967295
        web = SimpleNamespace(
            username="admin", query={"view": "presets"}, json=AsyncMock(return_value=row)
        )
        with patch("astrbot_plugin_nai_series.main.web_request", web):
            self.assertEqual((await plugin.save_library_preset()).status_code, 200)
            families = json.loads((await plugin.canvas_options()).body)["families"]
            library = json.loads((await plugin.library()).body)["presets"]
            for card in (library[1], families["nai5"]["presets"][0]):
                for key in PARAMETERS:
                    self.assertEqual(card[key], row[key])
            web.json.return_value = {
                "model": "nai5",
                "prompt": "cat",
                "preset": "p5",
                "steps": 12,
                "seed": None,
                "sm": False,
                "sm_dyn": False,
                "raw": True,
            }
            self.assertEqual((await plugin.canvas_generate()).status_code, 200)
            await self.finish()
        generated = plugin.router.generate.await_args.args[0]
        self.assertEqual((generated.steps, generated.scale), (12, 6.5))
        self.assertIsNone(generated.seed)
        self.assertFalse(generated.sm)
        self.assertFalse(generated.sm_dyn)
        self.assertEqual(plugin._query_preset("nai5 B").seed, 4294967295)

    async def test_invalid_web_parameters_do_not_persist(self):
        plugin = self.plugin
        row = {**asdict(plugin._query_preset("nai5 B")), "family": "nai5", **PARAMETERS}
        original = self.path.read_bytes()
        web = SimpleNamespace(username="admin", json=AsyncMock())
        with patch("astrbot_plugin_nai_series.main.web_request", web):
            for key, value in (
                ("steps", 29),
                ("steps", 2.5),
                ("scale", False),
                ("scale", 21),
                ("cfg_rescale", -0.1),
                ("sampler", "a b"),
                ("noise_schedule", "x" * 81),
                ("seed", -1),
                ("seed", 4294967296),
                ("seed", True),
                ("sm_dyn", "invalid"),
            ):
                with self.subTest(key=key, value=value):
                    web.json.return_value = {**row, key: value}
                    self.assertEqual((await plugin.save_library_preset()).status_code, 400)
                    self.assertEqual(self.path.read_bytes(), original)

    async def test_tool_inherits_selected_preset_and_snapshots_effective_values(self):
        plugin = self.plugin
        plugin.config.update(enable_llm_tool=True, llm_model="nai5", llm_preset_nai5="none")
        plugin.config["presets"][1].update(PARAMETERS)
        await plugin.generate_as_tool(
            self.event, "nai5", {"prompt": "cat", "preset": "B", "steps": 11, "scale": 4.5}
        )
        plugin.config["presets"][1].update(seed=123, sm=False, sm_dyn=False, sampler="changed")
        await self.finish()
        request = plugin.router.generate.await_args.args[0]
        self.assertEqual(
            {key: getattr(request, key) for key in PARAMETERS},
            {**PARAMETERS, "steps": 11, "scale": 4.5},
        )
