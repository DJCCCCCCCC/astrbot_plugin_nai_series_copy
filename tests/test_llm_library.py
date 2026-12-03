"""Check the LLM catalog and persistent character privacy boundaries."""

import json
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from astrbot_plugin_nai_series.llm_library import character_prompt, list_options, save_character
from astrbot_plugin_nai_series.models import normalize_model, parse_presets
from astrbot_plugin_nai_series.storage import Store


def message(sender="123", *, platform="aiocqhttp", conversation="group-a", admin=False):
    return SimpleNamespace(
        get_sender_id=lambda: sender,
        get_platform_name=lambda: platform,
        unified_msg_origin=conversation,
        is_admin=lambda: admin,
    )


class LibraryTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.plugin = SimpleNamespace(
            store=Store(self.root),
            config={"character_references": [{"id": "Shared", "prompt": "blue hair"}]},
            _model=normalize_model,
            _load_presets=lambda: parse_presets(
                [
                    {"id": "only-4", "name": "绘本", "model": "nai4"},
                    {"id": "only-5", "name": "水彩", "model": "nai5"},
                ]
            ),
        )

    def test_catalog_lists_family_presets_sizes_and_compatible_references(self):
        four = json.loads(list_options(self.plugin, message(), "nai4"))
        five = json.loads(list_options(self.plugin, message(), "nai5"))

        self.assertEqual(four["presets"], [{"id": "only-4", "name": "绘本"}])
        self.assertEqual(five["presets"], [{"id": "only-5", "name": "水彩"}])
        self.assertEqual(four["precise_reference_types"], ["角色", "风格", "角色＋风格"])
        self.assertEqual(five["precise_reference_types"], ["服装", "角色", "风格", "角色＋风格"])
        self.assertEqual(five["precise_reference_strength_max"], 5)
        self.assertLessEqual(
            {"832x1216", "1216x832", "1024x1024"}, {entry["id"] for entry in five["sizes"]}
        )
        self.assertEqual(five["characters"], [{"id": "Shared", "scope": "shared"}])

    def test_catalog_uses_actual_configured_model_for_reference_capabilities(self):
        self.plugin._model = Mock(return_value="nai-diffusion-5-full-cr")
        options = json.loads(list_options(self.plugin, message(), "nai5", query="ONLY"))
        self.assertEqual(options["presets"], [{"id": "only-5", "name": "水彩"}])
        self.assertEqual(options["characters"], [])
        self.assertEqual(options["precise_reference_types"], ["角色"])

    def test_numeric_shared_ids_are_accepted_by_lookup_and_catalog(self):
        self.plugin.config["character_references"].append({"id": 1234, "prompt": "silver hair"})
        self.assertEqual(character_prompt(self.plugin, message(), "1234"), "silver hair")
        options = json.loads(list_options(self.plugin, message(), "nai5", query="1234"))
        self.assertEqual(options["characters"], [{"id": "1234", "scope": "shared"}])
        with self.assertRaisesRegex(ValueError, "共享角色使用"):
            save_character(self.plugin, message(), "1234", "blue hair")

    def test_private_save_is_persistent_idempotent_and_isolated_by_platform_and_sender(self):
        plugin = self.plugin
        first = message(conversation="group-a")
        self.assertEqual(
            save_character(plugin, first, "月影", "  silver hair, glasses  "),
            "个人角色 月影 已保存。",
        )
        self.assertEqual(
            save_character(plugin, first, "月影", "silver hair, glasses"), "个人角色 月影 已保存。"
        )
        with self.assertRaisesRegex(ValueError, "个人角色 ID"):
            save_character(plugin, first, "月影", "brown hair")
        plugin.store = Store(self.root)
        another_chat = message(conversation="group-b")
        self.assertEqual(character_prompt(plugin, another_chat, " 月影 "), "silver hair, glasses")
        self.assertEqual(
            json.loads(list_options(plugin, another_chat, "nai5", query="月"))["characters"],
            [{"id": "月影", "scope": "personal"}],
        )
        self.assertNotIn("silver hair", list_options(plugin, another_chat, "nai5"))

        for different_owner in (message(sender="234"), message(platform="telegram")):
            with self.assertRaisesRegex(ValueError, "没有此 ID"):
                character_prompt(plugin, different_owner, "月影")
            self.assertEqual(
                json.loads(list_options(plugin, different_owner, "nai4", query="月"))["characters"],
                [],
            )
            save_character(plugin, different_owner, "月影", "black hair")
            self.assertEqual(character_prompt(plugin, different_owner, "月影"), "black hair")

    def test_catalog_paginates_distinct_private_roles(self):
        owner = message()
        for index in range(21):
            save_character(self.plugin, owner, f"role-{index:02d}", "red jacket")
        first = json.loads(list_options(self.plugin, owner, "nai4", query="ROLE"))
        second = json.loads(list_options(self.plugin, owner, "nai4", query="role", page=2))
        self.assertEqual(len(first["characters"]), 20)
        self.assertEqual(first["next_page"], 2)
        self.assertEqual(second["characters"], [{"id": "role-20", "scope": "personal"}])
        self.assertIsNone(second["next_page"])

    def test_shared_save_requires_admin_and_never_overwrites_roles(self):
        class Config(dict):
            save_config = Mock()

        plugin = self.plugin
        plugin.config = Config(plugin.config)
        member, admin = message(), message(sender="456", admin=True)
        save_character(plugin, member, "personal", "blue coat")
        with self.assertRaisesRegex(ValueError, "只有管理员"):
            save_character(plugin, member, "wizard", "staff", "shared")
        with self.assertRaisesRegex(ValueError, "已被使用"):
            save_character(plugin, admin, "Personal", "staff", "shared")
        self.assertEqual(
            save_character(plugin, admin, "Wizard", "staff", "shared"), "共享角色 Wizard 已保存。"
        )
        self.assertIn("已存在", save_character(plugin, admin, "WIZARD", "staff", "shared"))
        plugin.config.save_config.assert_called_once_with()
        self.assertEqual(character_prompt(plugin, member, "wizard"), "staff")
        with self.assertRaisesRegex(ValueError, "共享角色使用"):
            save_character(plugin, member, "wIZARD", "black hair")
        with self.assertRaisesRegex(ValueError, "共享角色使用"):
            save_character(plugin, admin, "wIZARD", "black hair", "shared")

    def test_admin_can_persist_shared_role_to_astrbot_config(self):
        try:
            from astrbot.core.config.astrbot_config import AstrBotConfig
        except ImportError:
            self.skipTest("Requires AstrBot")
        schema_file = Path(__file__).resolve().parents[1] / "_conf_schema.json"
        schema = json.loads(schema_file.read_text(encoding="utf-8"))
        config_file = str(self.root / "plugin_config.json")
        self.plugin.config = AstrBotConfig(config_file, schema=schema)
        save_character(self.plugin, message(admin=True), "Wizard", "staff", "shared")
        reloaded = AstrBotConfig(config_file, schema=schema)
        self.assertEqual(
            reloaded["character_references"],
            [{"__template_key": "character", "id": "Wizard", "prompt": "staff"}],
        )

    def test_shared_write_failure_rolls_back_in_memory_config(self):
        class FailedConfig(dict):
            save_config = Mock(side_effect=OSError)

        plugin = self.plugin
        plugin.config = FailedConfig(plugin.config)
        before = plugin.config["character_references"]
        with self.assertRaisesRegex(ValueError, "共享角色配置保存失败"):
            save_character(plugin, message(admin=True), "wizard", "staff", "shared")
        self.assertIs(plugin.config["character_references"], before)
        self.assertEqual(character_prompt(plugin, message(), "Shared"), "blue hair")
        with self.assertRaisesRegex(ValueError, "没有此 ID"):
            character_prompt(plugin, message(), "wizard")

    def test_concurrent_duplicate_personal_ids_cannot_overwrite(self):
        def add(description):
            try:
                save_character(self.plugin, message(), "duplicate", description)
            except ValueError:
                return False
            return True

        descriptions = ("blue eyes", "green eyes")
        with ThreadPoolExecutor(2) as executor:
            accepted = list(executor.map(add, descriptions))
        self.assertEqual(accepted.count(True), 1)
        self.assertEqual(
            character_prompt(self.plugin, message(), "DUPLICATE"),
            descriptions[accepted.index(True)],
        )
