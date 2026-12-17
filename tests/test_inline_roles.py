"""Exercise temporary character prompts through AstrBot commands and the local queue."""

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

import test_behavior as behavior


@unittest.skipIf(behavior.NaiSeriesPlugin is None, "Requires AstrBot")
class InlineRoleTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = behavior.PluginTests.asyncSetUp
    asyncTearDown = behavior.PluginTests.asyncTearDown
    finish = behavior.PluginTests.finish

    async def test_scene_and_chinese_roles_are_translated_together_in_slot_order(self):
        plugin = self.plugin
        event = behavior.Event()
        plugin.translator.enabled = True
        plugin.translator.translate = AsyncMock(
            return_value="POSITIVE: garden, tea party\nUNDESIRED: text\nCHAR2: gold hair\nCHAR1: blue hair, maid"
        )
        text = "花园喝茶 --角色1 蓝发女仆 --角色2 1.2::blonde hair::"
        replies = [item async for item in plugin.cmd_nai5(event, text)]
        self.assertIn("已提交", replies[0])
        await self.finish()
        plugin.translator.translate.assert_awaited_once_with(
            "花园喝茶", characters=("蓝发女仆", "1.2::blonde hair::"), max_characters=22
        )
        sent = plugin.router.generate.await_args.args[0]
        self.assertEqual(sent.prompt, "style5, garden, tea party")
        self.assertEqual(sent.negative_prompt, "bad5, text")
        self.assertEqual(sent.character_prompts, ("blue hair, maid", "1.2::blonde hair::"))
        info = "".join([item async for item in plugin.cmd_parameters(event)])
        self.assertIn("角色1: blue hair, maid", info)
        self.assertIn("角色2: 1.2::blonde hair::", info)

    async def test_role_only_command_and_untranslated_english_tags(self):
        plugin = self.plugin
        event = behavior.Event()
        plugin.translator.enabled = True
        replies = [item async for item in plugin.cmd_nai5(event, "--角色 blue hair, green eyes")]
        self.assertIn("已提交", replies[0])
        await self.finish()
        sent = plugin.router.generate.await_args.args[0]
        self.assertEqual(sent.prompt, "style5, solo")
        self.assertEqual(sent.character_prompts, ("blue hair, green eyes",))

    async def test_missing_or_ambiguous_translation_roles_stop_before_image_request(self):
        plugin = self.plugin
        plugin.translator.enabled = True
        event = behavior.Event()
        for response in (
            "garden, blue hair",
            "POSITIVE: garden\nCHAR1: blue hair\nCHAR1: red hair",
            "POSITIVE: garden\nCHAR2: blue hair",
            "POSITIVE: garden\nCHAR1:",
        ):
            with self.subTest(response=response):
                plugin.translator.translate = AsyncMock(return_value=response)
                text = "garden --角色 蓝色长发戴着白色帽子的女仆"
                replies = [item async for item in plugin.cmd_nai5(event, text)]
                self.assertIn("已提交", replies[0])
                await self.finish()
                plugin.router.generate.assert_not_awaited()
                self.assertIn(
                    "角色",
                    plugin.store.jobs(owner=plugin._key(event), limit=1)[0]["generation_error"],
                )

    async def test_unwrap_before_counting_characters_and_bypass_matching_long_ids(self):
        plugin = self.plugin
        event = behavior.Event()
        event.is_at_or_wake_command = True
        command = behavior.CommandFilter(
            "nai5", handler_md=SimpleNamespace(handler=behavior.NaiSeriesPlugin.cmd_nai5)
        )
        roles = [
            {"id": "001", "prompt": "white cat"},
            {"id": "abcdefghij", "prompt": "blue hair"},
            {"id": "蓝发红瞳白衣黑裙短靴", "prompt": "red eyes"},
            {"id": "abcde, 1234", "prompt": "silver hair"},
            {"id": "蓝发红瞳白衣黑裙短靴子", "prompt": "gold eyes"},
        ]
        plugin.config["character_references"] = [role.copy() for role in roles]
        for value, expected in (
            ("--角色 001", "white cat"),
            ('--角色 " abcdefghij "', "blue hair"),
            ("--角色 “ 蓝发红瞳白衣黑裙短靴 ”", "red eyes"),
            ("--角色 abcde, 1234", "abcde, 1234"),
            ("--角色ID abcde, 1234", "silver hair"),
            ("--角色 “蓝发红瞳白衣黑裙短靴子”", "蓝发红瞳白衣黑裙短靴子"),
            ('--角色 "1.2::blue hair::, green eyes"', "1.2::blue hair::, green eyes"),
        ):
            with self.subTest(value=value):
                event.get_message_str = lambda value=value: f"nai5 garden {value} --raw"
                self.assertTrue(command.filter(event, plugin.config))
                replies = [
                    item
                    async for item in plugin.cmd_nai5(event, **event.get_extra("parsed_params"))
                ]
                self.assertIn("已提交", replies[0])
                await self.finish()
                request = plugin.router.generate.await_args.args[0]
                self.assertEqual(request.prompt, "style5, garden")
                self.assertEqual(request.character_prompts, (expected,))
        self.assertEqual(plugin.config["character_references"], roles)
        with plugin.store.connect() as db:
            self.assertIsNone(db.execute("SELECT 1 FROM personal_characters").fetchone())

    async def test_numbered_raw_roles_are_literal_and_survive_reroll(self):
        plugin = self.plugin
        event = behavior.Event()
        plugin.config["character_references"] = [{"id": "cat", "prompt": "wrong role"}]
        plugin.translator.translate = AsyncMock()
        text = "park --角色1 cat --角色2 red hair --角色3 blue eyes --角色4 1.3::blond hair:: --raw"
        replies = [item async for item in plugin.cmd_nai4(event, text)]
        self.assertIn("已提交", replies[0])
        await self.finish()
        first = plugin.router.generate.await_args.args[0]
        self.assertEqual(first.prompt, "style4, park")
        self.assertEqual(
            first.character_prompts, ("cat", "red hair", "blue eyes", "1.3::blond hair::")
        )
        replies = [item async for item in plugin.cmd_reroll(event)]
        self.assertIn("已提交", replies[0])
        await self.finish()
        self.assertEqual(plugin.router.generate.await_count, 2)
        self.assertEqual(plugin.router.generate.await_args.args[0], first)
        plugin.translator.translate.assert_not_awaited()

    async def test_unknown_short_id_is_not_reinterpreted_as_a_prompt(self):
        event = behavior.Event()
        replies = [item async for item in self.plugin.cmd_nai5(event, 'park --角色 "abcdefghij"')]
        self.assertIn("角色文本参考库中没有此 ID", replies[0])
        self.assertEqual(self.plugin.store.jobs(), [])
        self.plugin.router.generate.assert_not_awaited()

    async def test_bad_role_options_stop_before_translation_or_generation(self):
        plugin = self.plugin
        plugin.config["character_references"] = [{"id": "cat", "prompt": "cat, white paws"}]
        plugin.translator.translate = AsyncMock()
        for flags in (
            "--角色 cat --角色1 dog",
            "--角色ID cat --角色1 dog",
            "--角色 cat --角色ID cat",
            "--角色1 cat --角色1 dog",
            "--角色1 cat --角色3 dog",
            "--角色2 cat",
            "--角色0 cat",
            " ".join(f"--角色{i} cat" for i in range(1, 24)),
            "--角色1 cat --负面01 dog",
            "--角色1 cat --坐标10 0,0",
            '--角色 ""',
            "--角色1 “ ”",
            "--角色1 --raw",
            "--角色 " + "a" * 2001,
            "--角色1 cat --角色2 " + "b" * 2001,
        ):
            with self.subTest(flags=flags[:50]):
                replies = [
                    item async for item in plugin.cmd_nai5(behavior.Event(), f"park {flags}")
                ]
                self.assertIn("未完成", replies[0])
        self.assertEqual(plugin.store.jobs(), [])
        plugin.translator.translate.assert_not_awaited()
        plugin.router.generate.assert_not_awaited()
