"""Lifecycle, admission, snapshots and real AstrBot silent tool execution."""

import asyncio
import base64
import io
import json
import time
import unittest
from dataclasses import asdict
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import test_behavior as behavior
from astrbot_plugin_nai_series.background import BackgroundQueue
from astrbot_plugin_nai_series.models import GenerationRequest
from astrbot_plugin_nai_series.providers import GeneratedImage, ProviderRouter
from test_behavior import Event, png


@unittest.skipIf(
    behavior.NaiSeriesPlugin is None, "Run with AstrBot environment for plugin integration"
)
class BackgroundTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = behavior.PluginTests.asyncSetUp
    asyncTearDown = behavior.PluginTests.asyncTearDown
    finish = behavior.PluginTests.finish
    execute = behavior.PluginTests.execute

    async def test_canvas_options_include_sites_without_credentials(self):
        self.plugin.router = ProviderRouter(
            {
                "image_endpoints": [
                    {
                        "id": "relay",
                        "base_url": "https://relay.example/v1",
                        "api_key": "example-key",
                        "request_mode": "openai",
                        "supports_precise_reference": True,
                    },
                    {
                        "id": "novelai",
                        "base_url": "https://image.novelai.net",
                        "api_key": "example-native-key",
                        "request_mode": "native",
                        "supports_precise_reference": True,
                    },
                    {
                        "id": "official-ordinary",
                        "base_url": "https://image.novelai.net",
                        "api_key": "example-key",
                        "request_mode": "native",
                        "supports_precise_reference": False,
                    },
                ],
            }
        )
        request = SimpleNamespace(username="")
        with patch("astrbot_plugin_nai_series.main.web_request", request):
            self.assertEqual((await self.plugin.canvas_options()).status_code, 401)
            request.username = "alice"
            response = await self.plugin.canvas_options()
        self.assertEqual(response.status_code, 200)
        options = json.loads(response.body)
        self.assertEqual(
            options["image_endpoints"],
            [
                {"id": "relay", "request_mode": "openai", "supports_precise_reference": False},
                {"id": "novelai", "request_mode": "native", "supports_precise_reference": True},
                {
                    "id": "official-ordinary",
                    "request_mode": "native",
                    "supports_precise_reference": False,
                },
            ],
        )
        self.assertNotIn("request_mode", options)
        self.assertNotIn("example-key", json.dumps(options))
        self.assertNotIn("image.novelai.net", json.dumps(options))
        self.assertEqual(options["reference_max_bytes"], 8 * 1024 * 1024)
        self.assertIn("character", options["families"]["nai5"]["reference_types"])
        self.assertEqual(options["families"]["nai5"]["reference_strength_max"], 5)

    async def test_canvas_precise_reference_stores_and_sends_only_safe_image(self):
        self.plugin.router.precise_reference_routes = ["primary"]
        data = {
            "prompt": "cat",
            "model": "nai5",
            "reference_type": "服装",
            "reference_strength": 2.5,
            "reference_image": base64.b64encode(png()).decode(),
        }
        request = SimpleNamespace(username="alice", json=AsyncMock(return_value=data))
        with patch("astrbot_plugin_nai_series.main.web_request", request):
            response = await self.plugin.canvas_generate()
            self.assertEqual(response.status_code, 200)
            task_id = json.loads(response.body)["id"]
            job = next(job for job in self.plugin.store.jobs() if job["id"] == task_id)
            self.assertEqual(job["request"]["request_mode"], "")
            self.assertEqual(job["request"]["precise_reference_type"], "costume")
            self.assertEqual(job["request"]["precise_reference_strength"], 2.5)
            self.assertFalse(job["request"]["precise_reference_image"])
            ref = job["request"]["precise_reference_id"]
            self.assertTrue(self.plugin.store.reference_path(ref).is_file())
            self.assertNotIn(data["reference_image"], json.dumps(job))
            await self.finish()
            outgoing = self.plugin.router.generate.await_args.args[0]
            self.assertEqual(outgoing.request_mode, "")
            self.assertEqual(outgoing.precise_reference_type, "costume")
            self.assertEqual(outgoing.precise_reference_strength, 2.5)
            self.assertTrue(
                base64.b64decode(outgoing.precise_reference_image).startswith(b"\x89PNG")
            )
            result = json.loads((await self.plugin.canvas_task(task_id)).body)
            self.assertEqual(result["state"], "delivered")

    async def test_canvas_rejects_invalid_site_and_unsupported_precise_reference(self):
        data = {
            "prompt": "cat",
            "model": "nai5",
            "reference_type": "costume",
            "reference_strength": 2.5,
            "reference_image": base64.b64encode(png()).decode(),
        }
        request = SimpleNamespace(username="alice", json=AsyncMock(return_value=data))
        self.plugin.router.providers = [
            SimpleNamespace(name="relay"),
            SimpleNamespace(name="native"),
        ]
        self.plugin.router.precise_reference_routes = ["native"]
        with patch("astrbot_plugin_nai_series.main.web_request", request):
            for change in (
                {"image_endpoint": "missing"},
                {"image_endpoint": "relay"},
                {"image_endpoint": True},
                {"reference_type": "unknown"},
                {"reference_image": "bad base64!"},
                {"reference_strength": True},
                {"reference_strength": 6},
                {"model": "nai4", "reference_type": "costume"},
                {"reference_image": ""},
            ):
                with self.subTest(change=tuple(change)):
                    request.json.return_value = {**data, **change}
                    self.assertEqual((await self.plugin.canvas_generate()).status_code, 400)
            self.assertEqual(self.plugin.store.jobs(), [])
            self.plugin.router.generate.assert_not_awaited()

    async def test_canvas_combines_ordinary_and_precise_references_in_one_job(self):
        from PIL import Image

        self.plugin.translator.enabled = True
        self.plugin.translator.translate = AsyncMock(return_value="POSITIVE: castle, rain")
        self.plugin.router.precise_reference_routes = ["primary"]
        background = io.BytesIO()
        Image.new("RGB", (32, 16), "green").save(background, "PNG")
        data = {
            "prompt": "画夜雨里的角色",
            "model": "nai5",
            "translator": self.plugin.translator.models[0],
            "vision_reference_image": base64.b64encode(background.getvalue()).decode(),
            "reference_type": "角色",
            "reference_image": base64.b64encode(png()).decode(),
        }
        request = SimpleNamespace(username="alice", json=AsyncMock(return_value=data))
        with patch("astrbot_plugin_nai_series.main.web_request", request):
            request.json.return_value = {**data, "raw": True}
            self.assertEqual((await self.plugin.canvas_generate()).status_code, 400)
            request.json.return_value = data
            response = await self.plugin.canvas_generate()
            self.assertEqual(response.status_code, 200)
            await self.finish()
        self.plugin.translator.translate.assert_awaited_once()
        args, kwargs = self.plugin.translator.translate.await_args
        self.assertEqual(args, (data["prompt"],))
        self.assertEqual(kwargs["start_model"], data["translator"])
        self.assertTrue(kwargs["scene_reference"])
        with Image.open(io.BytesIO(kwargs["image"])) as image:
            self.assertEqual(image.size, (32, 16))
        self.plugin.router.generate.assert_awaited_once()
        outgoing = self.plugin.router.generate.await_args.args[0]
        self.assertIn("castle, rain", outgoing.prompt)
        self.assertEqual(outgoing.precise_reference_type, "character")
        self.assertEqual(outgoing.action, "generate")
        self.assertNotEqual(base64.b64decode(outgoing.precise_reference_image), kwargs["image"])
        job = self.plugin.store.jobs()[0]
        self.assertEqual(job["state"], "delivered")
        self.assertTrue(job["vision_reference_id"])
        self.assertNotEqual(job["vision_reference_id"], job["request"]["precise_reference_id"])

    async def test_canvas_queues_site_choice_for_only_the_current_task(self):
        self.plugin.router.providers = [SimpleNamespace(name="site")]
        gate = asyncio.Event()

        async def generate(request, **kwargs):
            await gate.wait()
            return [GeneratedImage(png())], "test"

        self.plugin.router.generate.side_effect = generate
        request = SimpleNamespace(
            username="alice",
            json=AsyncMock(
                return_value={"prompt": "cat", "model": "nai5", "image_endpoint": "site"}
            ),
        )
        with patch("astrbot_plugin_nai_series.main.web_request", request):
            first = await self.plugin.canvas_generate()
            self.assertEqual(first.status_code, 200)
            request.json.return_value = {"prompt": "dog", "model": "nai5"}
            second = await self.plugin.canvas_generate()
            self.assertEqual(second.status_code, 200)
            gate.set()
            await self.finish()
        sent = {
            call.args[0].prompt: call.kwargs.get("site_id", "")
            for call in self.plugin.router.generate.await_args_list
        }
        self.assertEqual(sent, {"cat": "site", "dog": ""})

    async def test_dashboard_preset_create_edit_and_defaults(self):
        class Config(dict):
            def save_config(self):
                self.saved = dict(self)

        self.plugin.config = Config(self.plugin.config)
        event = Event()
        self.plugin.store.put(self.plugin._key(event), {"presets": {"nai4": "A"}})
        self.plugin.config["default_preset_nai4"] = "A"
        existing = self.plugin._load_presets()[0]
        preview = self.plugin.store.preview_path(existing)
        preview.write_bytes(png())
        data = {
            "id": existing.id,
            "name": "Renamed",
            "family": "nai4",
            "model": "nai4",
            "artist_prompt": "style",
            "negative_prompt": None,
            "description": "desc",
            "preview_prompt": "cat",
            "preview_size": "832x1216",
        }
        request = SimpleNamespace(
            username="alice", json=AsyncMock(return_value=data), query={"view": "presets"}
        )
        with patch("astrbot_plugin_nai_series.main.web_request", request):
            response = await self.plugin.save_library_preset()
            self.assertEqual(response.status_code, 200)
            self.assertEqual(json.loads(response.body)["id"], existing.id)
            self.assertEqual(self.plugin.config["default_preset_nai4"], existing.id)
            self.assertEqual(self.plugin._state(event).presets["nai4"], existing.id)
            edited = self.plugin._load_presets()[0]
            self.assertIsNone(edited.negative_prompt)
            self.assertEqual(self.plugin.store.preview_path(edited), preview)
            library = json.loads((await self.plugin.library()).body)
            self.assertIsNone(library["presets"][0]["negative_prompt"])
            self.assertTrue(library["presets"][0]["image"])
            self.assertEqual(self.plugin.config.saved["presets"][0]["__template_key"], "nai4")
            request.json.return_value = {**data, "id": "", "name": "New", "negative_prompt": ""}
            response = await self.plugin.save_library_preset()
            self.assertEqual(response.status_code, 200)
            self.assertEqual(self.plugin._load_presets()[-1].negative_prompt, "")
            self.assertNotEqual(json.loads(response.body)["id"], existing.id)
            request.username = ""
            self.assertEqual((await self.plugin.save_library_preset()).status_code, 401)

    async def test_dashboard_preset_invalid_does_not_mutate(self):
        class Config(dict):
            save_config = MagicMock()

        self.plugin.config = Config(self.plugin.config)
        original = list(self.plugin.config["presets"])
        base = {
            "name": "A",
            "family": "nai4",
            "model": "nai4",
            "artist_prompt": "",
            "negative_prompt": None,
            "description": "",
            "preview_prompt": "cat",
            "preview_size": "832x1216",
        }
        request = SimpleNamespace(username="alice", json=AsyncMock())
        with patch("astrbot_plugin_nai_series.main.web_request", request):
            for changes in (
                {},
                {"name": "X", "model": "nai5"},
                {"name": "X", "preview_size": "bad"},
                {"name": "X", "id": "missing"},
                {"name": "X", "negative_prompt": 1},
                {"name": "none"},
            ):
                request.json.return_value = {**base, **changes}
                self.assertEqual((await self.plugin.save_library_preset()).status_code, 400)
            self.assertEqual(self.plugin.config["presets"], original)
            self.plugin.config.save_config.assert_not_called()

    async def test_dashboard_preset_save_failure_restores_configuration(self):
        class Config(dict):
            def save_config(self):
                raise OSError("write failed")

        self.plugin.config = Config(self.plugin.config)
        original = list(self.plugin.config["presets"])
        data = {
            "name": "New",
            "family": "nai4",
            "model": "nai4",
            "artist_prompt": "",
            "negative_prompt": None,
            "description": "",
            "preview_prompt": "cat",
            "preview_size": "832x1216",
        }
        request = SimpleNamespace(username="alice", json=AsyncMock(return_value=data))
        with patch("astrbot_plugin_nai_series.main.web_request", request):
            self.assertEqual((await self.plugin.save_library_preset()).status_code, 500)
        self.assertEqual(self.plugin.config["presets"], original)

    async def test_dashboard_legacy_unnamed_preset_and_save_failures(self):
        class Config(dict):
            save_config = MagicMock()

        self.plugin.config = Config(self.plugin.config)
        self.plugin.config["presets"] = [{}, {"model": "nai4", "artist_prompt": "legacy"}]
        data = {
            "id": "preset-2",
            "name": "New",
            "family": "nai4",
            "model": "nai4",
            "artist_prompt": "",
            "negative_prompt": None,
            "description": "",
            "preview_prompt": "cat",
            "preview_size": "832x1216",
        }
        request = SimpleNamespace(username="alice", json=AsyncMock(return_value=data))
        with patch("astrbot_plugin_nai_series.main.web_request", request):
            with patch.object(self.plugin.store, "connect", side_effect=OSError("db unavailable")):
                self.assertEqual((await self.plugin.save_library_preset()).status_code, 500)
            self.plugin.config.save_config.assert_not_called()
            self.assertEqual(self.plugin.config["presets"][1]["artist_prompt"], "legacy")
            self.assertEqual((await self.plugin.save_library_preset()).status_code, 200)
            self.assertEqual(self.plugin.config["presets"][1]["id"], "preset-2")
            self.assertEqual(self.plugin.config["presets"][1]["name"], "New")

    async def test_dashboard_preset_field_limits(self):
        class Config(dict):
            save_config = MagicMock()

        self.plugin.config = Config(self.plugin.config)
        base = {
            "name": "new",
            "family": "nai4",
            "model": "nai4",
            "artist_prompt": "",
            "negative_prompt": None,
            "description": "",
            "preview_prompt": "cat",
            "preview_size": "832x1216",
        }
        request = SimpleNamespace(username="alice", json=AsyncMock())
        with patch("astrbot_plugin_nai_series.main.web_request", request):
            for key, value in (
                ("name", "x" * 101),
                ("artist_prompt", "x" * 12001),
                ("negative_prompt", "x" * 12001),
                ("preview_prompt", "x" * 12001),
                ("description", "x" * 1001),
                ("preview_size", " " * 25 + "832x1216"),
            ):
                request.json.return_value = {**base, key: value}
                self.assertEqual((await self.plugin.save_library_preset()).status_code, 400)
            self.plugin.config.save_config.assert_not_called()

    async def test_canvas_task_uses_queue_and_is_isolated_by_user(self):
        request = SimpleNamespace(
            username="alice",
            json=AsyncMock(return_value={"prompt": "cat", "model": "nai4", "size": "768x1280"}),
        )
        with patch("astrbot_plugin_nai_series.main.web_request", request):
            response = await self.plugin.canvas_generate()
            task_id = json.loads(response.body)["id"]
            await self.finish()
            result = json.loads((await self.plugin.canvas_task(task_id)).body)
            self.assertEqual(result["state"], "delivered")
            self.assertTrue(result["image"])
            self.plugin.context.send_message.assert_not_awaited()
            request.username = "bob"
            self.assertEqual((await self.plugin.canvas_task(task_id)).status_code, 404)

    async def test_requested_sizes_are_accepted(self):
        for size in ("1024x1024", "768x1280", "1280x768", "1024x1536", "1536x1024"):
            with self.subTest(size=size):
                draft = self.plugin._request("nai-diffusion-4-5-full", "cat", None, {"size": size})
                self.assertEqual(draft.size, size)

    async def test_canvas_uses_selected_preset_translation_and_parameters(self):
        self.plugin.translator.translate = AsyncMock(return_value="translated cat")
        self.plugin.translator.models = ["backup"]
        request = SimpleNamespace(
            username="alice",
            json=AsyncMock(
                return_value={
                    "prompt": "猫",
                    "model": "nai4",
                    "size": "1024x1024",
                    "preset": "A",
                    "translator": "backup",
                    "steps": 17,
                    "scale": 7,
                    "cfg_rescale": 0.5,
                    "sampler": "k_euler",
                    "noise_schedule": "native",
                }
            ),
        )
        with patch("astrbot_plugin_nai_series.main.web_request", request):
            response = await self.plugin.canvas_generate()
            self.assertEqual(response.status_code, 200)
            await self.finish()
            self.plugin.translator.translate.assert_awaited_once_with(
                "猫", start_model="backup", max_characters=6
            )
            generated = self.plugin.router.generate.await_args.args[0]
            self.assertEqual(generated.prompt, "style4, translated cat")
            self.assertEqual(generated.negative_prompt, "bad4")
            self.assertEqual(
                (generated.steps, generated.scale, generated.cfg_rescale), (17, 7, 0.5)
            )
            self.assertEqual((generated.sampler, generated.noise_schedule), ("k_euler", "native"))
            request.json.return_value["preset"] = "B"
            self.assertEqual((await self.plugin.canvas_generate()).status_code, 400)
            request.json.return_value.update(preset="A", scale="nan")
            self.assertEqual((await self.plugin.canvas_generate()).status_code, 400)

    async def test_daily_quota_reserves_batch_and_releases_translation_failure(self):
        self.plugin.config.update(daily_user_limit=2, max_user_tasks=4, batch_max_count=4)
        self.plugin.translator.translate = AsyncMock(side_effect=ValueError("blocked"))
        event = Event()
        event.is_admin = lambda: False
        self.plugin._submit(event, "nai-diffusion-5-full", "猫", count=2)
        with self.assertRaisesRegex(ValueError, "额度不足"):
            self.plugin._submit(event, "nai-diffusion-5-full", "猫")
        await self.finish()
        with self.plugin.store.connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM usage").fetchone()[0], 0)
        self.plugin.translator.translate = AsyncMock(return_value="cat")
        self.plugin._submit(event, "nai-diffusion-5-full", "猫")
        await self.finish()
        with self.plugin.store.connect() as db:
            self.assertEqual(db.execute("SELECT status FROM usage").fetchone()[0], "generated")
        result = [item async for item in self.plugin.cmd_ranking(event)]
        self.assertIn("test:1: 1 张", result[0])

    async def test_ranking_renders_escaped_html_and_falls_back(self):
        from jinja2 import Template

        event = Event()
        self.plugin.html_render = AsyncMock(return_value="ranking.png")
        event.image_result = lambda path: ("image", path)
        result = [item async for item in self.plugin.cmd_ranking(event)]
        self.assertEqual(result, [("image", "ranking.png")])
        args, kwargs = self.plugin.html_render.await_args
        self.assertIn("暂无记录", Template(args[0]).render(**args[1]))
        self.assertEqual(kwargs, {"return_url": False, "umo": event.unified_msg_origin})
        html = Template(args[0]).render(
            rows=[{"rank": 1, "user": "<script>", "count": 2}], maximum=2
        )
        self.assertIn("&lt;script&gt;", html)
        self.plugin.html_render.side_effect = RuntimeError("unavailable")
        result = [item async for item in self.plugin.cmd_ranking(event)]
        self.assertIn("暂无记录", result[0])

    async def test_translation_image_threshold_and_fallback(self):
        from astrbot.api.message_components import Image, Plain
        from jinja2 import Template

        self.plugin.config["show_translated_prompt"] = True
        self.plugin.html_render = AsyncMock(return_value="translation.png")
        self.plugin.translator.translate = AsyncMock(return_value="<script>" + "a" * 300)
        event = Event()
        await self.execute(event, "nai-diffusion-5-full", "猫")
        args, kwargs = self.plugin.html_render.await_args
        self.assertIn("&lt;script&gt;", Template(args[0]).render(**args[1]))
        self.assertEqual(kwargs, {"return_url": False, "umo": event.unified_msg_origin})
        self.assertIsInstance(
            self.plugin.context.send_message.await_args_list[0].args[1].chain[0], Image
        )
        self.plugin.context.send_message.reset_mock()
        self.plugin.html_render.reset_mock()
        self.plugin.translator.translate.return_value = "a" * 300
        await self.execute(event, "nai-diffusion-5-full", "猫")
        self.plugin.html_render.assert_not_awaited()

        self.assertIsInstance(
            self.plugin.context.send_message.await_args_list[0].args[1].chain[0], Plain
        )
        self.plugin.context.send_message.reset_mock()
        self.plugin.html_render.side_effect = RuntimeError("unavailable")
        self.plugin.translator.translate.return_value = "a" * 301
        await self.execute(event, "nai-diffusion-5-full", "猫")
        self.assertIsInstance(
            self.plugin.context.send_message.await_args_list[0].args[1].chain[0], Plain
        )
        self.assertEqual(self.plugin.router.generate.await_count, 3)
        self.plugin.context.send_message.reset_mock()
        self.plugin.html_render.reset_mock(side_effect=True)
        self.plugin.config["send_text_as_image"] = False
        await self.execute(event, "nai-diffusion-5-full", "猫")
        self.plugin.html_render.assert_not_awaited()
        self.assertIsInstance(
            self.plugin.context.send_message.await_args_list[0].args[1].chain[0], Plain
        )

    async def test_failed_translation_preview_stops_before_generation(self):
        from aiocqhttp.exceptions import ActionFailed
        from astrbot.api.message_components import Image, Plain

        self.plugin.config.update(show_translated_prompt=True, translation_image_threshold=4)
        self.plugin.html_render = AsyncMock(return_value="translation.png")
        self.plugin.translator.translate = AsyncMock(return_value="cat wearing a blue coat")
        send = self.plugin.context.send_message
        send.side_effect = [ActionFailed({"status": "failed", "retcode": 1200}), True]
        task = await self.execute(Event(), "nai-diffusion-5-full", "猫")

        preview, notice = [call.args[1].chain[0] for call in send.await_args_list]
        self.assertIsInstance(preview, Image)
        self.assertIsInstance(notice, Plain)
        self.assertIn("未提交生图", notice.text)
        self.assertEqual(task["state"], "failed")
        self.assertIn("译文预览发送失败", task["generation_error"])
        self.plugin.router.generate.assert_not_awaited()
        with self.plugin.store.connect() as db:
            usage = db.execute("SELECT status FROM usage WHERE job_id=?", (task["id"],)).fetchone()
            self.assertIsNone(usage)

    async def test_library_requires_login_and_isolates_canvas_users(self):
        request = SimpleNamespace(
            username="alice", json=AsyncMock(return_value={"prompt": "猫", "model": "nai4"})
        )
        with patch("astrbot_plugin_nai_series.main.web_request", request):
            result = await self.plugin.canvas_generate()
            self.assertEqual(result.status_code, 200)
            await self.finish()
            data = json.loads((await self.plugin.library()).body)
            self.assertEqual(len(data["images"]), 1)
            request.username = "bob"
            data = json.loads((await self.plugin.library()).body)
            self.assertEqual(data["images"], [])
            request.username = ""
            self.assertEqual((await self.plugin.library()).status_code, 401)

    async def test_nickname_and_independent_image_settings(self):
        from astrbot.api.message_components import Image

        event = Event()
        event.get_sender_name = lambda: "昵称"
        self.plugin.config.update(
            show_translated_prompt=True,
            ranking_as_image=False,
            translation_as_image=True,
            translation_image_threshold=4,
        )
        self.plugin.translator.translate = AsyncMock(return_value="abcdef")
        self.plugin.html_render = AsyncMock(return_value="translation.png")
        await self.execute(event, "nai-diffusion-5-full", "猫")
        self.assertIsInstance(
            self.plugin.context.send_message.await_args_list[0].args[1].chain[0], Image
        )
        result = [item async for item in self.plugin.cmd_ranking(event)]
        self.assertIn("昵称 (1)", result[0])
        self.plugin.html_render.assert_awaited_once()

    async def test_explicit_route_is_per_task(self):
        self.plugin.router.providers = [
            SimpleNamespace(name="primary"),
            SimpleNamespace(name="secondary"),
        ]
        event = Event()
        await self.execute(event, "nai-diffusion-5-full", "猫", flags={"route": "secondary"})
        self.assertEqual(self.plugin.router.generate.await_args.kwargs["start_route"], "secondary")
        with self.assertRaisesRegex(ValueError, "可用线路"):
            self.plugin._submit(event, "nai-diffusion-5-full", "猫", flags={"route": "missing"})

    async def test_chat_image_site_uses_configured_id_and_stays_pinned(self):
        self.plugin.router.providers = [
            SimpleNamespace(name="site-one"),
            SimpleNamespace(name="site-two"),
        ]
        event = Event()
        replies = [
            item async for item in self.plugin.cmd_nai5(event, "一只猫 --生站 site-two --raw")
        ]
        self.assertIn("已提交", str(replies))
        await self.finish()
        self.assertEqual(self.plugin.router.generate.await_args.kwargs, {"site_id": "site-two"})
        self.assertEqual(self.plugin.store.jobs()[0]["image_endpoint"], "site-two")
        replies = [item async for item in self.plugin.cmd_nai5(event, "狗 --生站 missing")]
        self.assertIn("site-one", str(replies))
        self.assertIn("site-two", str(replies))
        for flags, message in (
            ('--生站 ""', "缺少生图站 ID"),
            ("--生站 site-two --route site-one", "只能选一个"),
        ):
            with self.subTest(flags=flags):
                replies = [item async for item in self.plugin.cmd_nai5(event, "狗 " + flags)]
                self.assertIn(message, str(replies))
        self.plugin.router.generate.assert_awaited_once()

    async def test_text_character_reference_is_preserved_in_scene_translation_and_reroll(self):
        self.plugin.config["character_references"] = [
            {"id": "Cat-01", "prompt": " red scarf, white paws "},
            {"id": "2", "prompt": "blue eyes, long hair"},
        ]
        self.plugin.translator.translate = AsyncMock(return_value="POSITIVE: rainy street")
        event = Event()
        replies = [item async for item in self.plugin.cmd_nai5(event, "猫走在雨里 --角色 cat-01")]
        self.assertIn("已提交", str(replies))
        await self.finish()
        sent = self.plugin.router.generate.await_args.args[0]
        self.assertIn("rainy street", sent.prompt)
        self.assertEqual(sent.character_prompts, ("red scarf, white paws",))
        self.assertEqual(sent.precise_reference_type, "")
        self.assertFalse(sent.precise_reference_image)

        [item async for item in self.plugin.cmd_nai5(event, "portrait --角色 2 --raw")]
        await self.finish()
        self.assertEqual(
            self.plugin.router.generate.await_args.args[0].character_prompts,
            ("blue eyes, long hair",),
        )
        self.plugin.config["character_references"] = []
        [item async for item in self.plugin.cmd_reroll(event)]
        await self.finish()
        self.assertEqual(
            self.plugin.router.generate.await_args.args[0].character_prompts,
            ("blue eyes, long hair",),
        )
        missing = [item async for item in self.plugin.cmd_nai5(event, "猫 --角色 2")]
        self.assertIn("角色文本参考库中没有此 ID", str(missing))
        self.assertEqual(self.plugin.router.generate.await_count, 3)
        self.plugin.translator.translate.assert_awaited_once_with("猫走在雨里", max_characters=22)

    async def test_apng_cover_management_and_chat_delivery(self):
        from astrbot.api.message_components import File
        from PIL import Image

        event = Event()
        command = "一只猫 --伪装 --raw"
        replies = [item async for item in self.plugin.cmd_nai5(event, command)]
        self.assertIn("设置封面图", str(replies))
        self.assertEqual(self.plugin.store.jobs(), [])
        self.plugin.router.generate.assert_not_awaited()

        request = SimpleNamespace(username="", method="GET", json=AsyncMock())
        source = io.BytesIO()
        Image.new("RGB", (64, 32), "blue").save(source, format="PNG")
        with patch("astrbot_plugin_nai_series.main.web_request", request):
            self.assertEqual((await self.plugin.apng_cover()).status_code, 401)
            request.username = "alice"
            self.assertEqual(json.loads((await self.plugin.apng_cover()).body)["cover"], "")
            request.method = "POST"
            request.json.return_value = {"image": "invalid base64"}
            self.assertEqual((await self.plugin.apng_cover()).status_code, 400)
            request.json.return_value = {"image": base64.b64encode(source.getvalue()).decode()}
            saved = json.loads((await self.plugin.apng_cover()).body)
            self.assertTrue(saved["cover"].startswith("data:image/png;base64,"))
            request.method = "GET"
            self.assertEqual(json.loads((await self.plugin.apng_cover()).body), saved)

            replies = [item async for item in self.plugin.cmd_nai5(event, command)]
            self.assertIn("已提交", str(replies))
            request.method = "POST"
            request.json.return_value = {"image": ""}
            self.assertEqual(json.loads((await self.plugin.apng_cover()).body)["cover"], "")

        await self.finish()
        job = self.plugin.store.jobs()[0]
        self.assertEqual(job["state"], "delivered")
        self.plugin.router.generate.assert_awaited_once()
        chain = self.plugin.context.send_message.await_args.args[1].chain
        self.assertEqual(len(chain), 1)
        self.assertIsInstance(chain[0], File)
        with Image.open(chain[0].file) as packaged:
            self.assertTrue(packaged.default_image)
            self.assertEqual(packaged.convert("RGB").getpixel((32, 32)), (0, 0, 255))
            packaged.seek(1)
            self.assertEqual(packaged.convert("RGB").getpixel((32, 32)), (255, 165, 0))
        self.assertEqual(self.plugin.store.image_path(job["id"]).read_bytes(), png())

        fetched = [item async for item in self.plugin.cmd_retrieve(event, job["id"])]
        self.assertEqual(fetched, [])
        resent = self.plugin.context.send_message.await_args.args[1].chain[0]
        self.assertIsInstance(resent, File)
        self.assertEqual(resent.file, chain[0].file)

    async def test_relay_apng_is_encoded_before_qq_file_upload(self):
        import zipfile

        from aiocqhttp.exceptions import ActionFailed
        from aiohttp import web
        from astrbot_plugin_nai_series.apng import restore_apng
        from astrbot_plugin_nai_series.storage import APNG_COVER_KEY
        from PIL import Image

        call_order = []
        art = png()
        with io.BytesIO() as archive:
            with zipfile.ZipFile(archive, "w") as output:
                output.writestr("image.png", art)
            relay_data = archive.getvalue()

        async def generate(request):
            payload = await request.json()
            self.assertEqual(payload["model"], "nai-diffusion-5-full")
            call_order.append("relay")
            return web.Response(body=relay_data, content_type="application/octet-stream")

        async def upload(action, **params):
            call_order.append(action)
            data = base64.b64decode(params["file"].removeprefix("base64://"), validate=True)
            with Image.open(io.BytesIO(data)) as packaged:
                self.assertTrue(packaged.default_image)
                self.assertEqual(packaged.convert("RGB").getpixel((32, 32)), (0, 0, 255))
            with Image.open(io.BytesIO(restore_apng(data))) as restored:
                self.assertEqual(restored.convert("RGB").getpixel((32, 32)), (255, 165, 0))

        relay = web.Application()
        relay.router.add_post("/ai/generate-image", generate)
        runner = web.AppRunner(relay)
        await runner.setup()
        self.addAsyncCleanup(runner.cleanup)
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        port = runner.addresses[0][1]
        self.plugin.router = ProviderRouter(
            {
                "image_endpoints": [
                    {
                        "id": "relay",
                        "request_mode": "native",
                        "base_url": f"http://127.0.0.1:{port}/ai/generate-image",
                        "api_key": "test",
                    }
                ]
            }
        )
        cover = io.BytesIO()
        Image.new("RGB", (64, 64), "blue").save(cover, format="PNG")
        cover_id = self.plugin.store.save_reference(APNG_COVER_KEY, cover.getvalue())
        self.plugin.store.put(APNG_COVER_KEY, cover_id)
        api = SimpleNamespace(call_action=AsyncMock(side_effect=upload))
        platform = SimpleNamespace(
            meta=lambda: SimpleNamespace(name="aiocqhttp"), get_client=lambda: api
        )
        self.plugin.context.get_platform_inst = MagicMock(return_value=platform)

        event = Event()
        event.get_platform_name = lambda: "aiocqhttp"
        event.get_self_id = lambda: "987"
        event.unified_msg_origin = "qq-adapter:GroupMessage:member_123"
        group = await self.execute(event, "nai-diffusion-5-full", "cat", flags={"伪装": True})
        self.assertEqual(group["state"], "delivered")
        self.assertEqual(call_order, ["relay", "upload_group_file"])
        self.assertEqual(api.call_action.await_args.kwargs["group_id"], 123)
        self.assertEqual(api.call_action.await_args.kwargs["self_id"], 987)

        event.unified_msg_origin = "qq-adapter:FriendMessage:456"
        api.call_action.side_effect = ActionFailed({"retcode": 100, "status": "failed"})
        private = await self.execute(event, "nai-diffusion-5-full", "cat", flags={"伪装": True})
        self.assertEqual(private["state"], "send_unknown")
        self.assertIn("OneBot 100", private["generation_error"])
        self.assertTrue(self.plugin.store.apng_path(private["id"]).is_file())
        api.call_action.side_effect = upload
        self.assertEqual(
            [item async for item in self.plugin.cmd_retrieve(event, private["id"])], []
        )
        self.assertEqual(api.call_action.await_args.args[0], "upload_private_file")
        self.assertEqual(api.call_action.await_args.kwargs["user_id"], 456)
        self.assertEqual(call_order, ["relay", "upload_group_file", "relay", "upload_private_file"])

    async def test_apng_default_can_be_enabled_for_chat_jobs(self):
        from astrbot.api.message_components import File, Image
        from astrbot_plugin_nai_series.storage import APNG_COVER_KEY

        class Config(dict):
            def save_config(self):
                self.saved = dict(self)

        config = Config(self.plugin.config, apng_default_enabled=False)
        self.plugin.config = config
        event = Event()
        model = "nai-diffusion-5-full"
        request = SimpleNamespace(
            username="alice", method="POST", json=AsyncMock(return_value={"enabled": True})
        )
        with patch("astrbot_plugin_nai_series.main.web_request", request):
            self.assertEqual((await self.plugin.apng_cover()).status_code, 400)
            config["apng_default_enabled"] = True
            request.method = "GET"
            self.assertTrue(json.loads((await self.plugin.apng_cover()).body)["enabled"])
            with self.assertRaisesRegex(ValueError, "设置封面图"):
                self.plugin._submit(event, model, "cat")
            self.assertEqual(self.plugin.store.jobs(), [])
            config["apng_default_enabled"] = False
            cover_id = self.plugin.store.save_reference(APNG_COVER_KEY, png())
            # An explicit config switch is authoritative even if SQLite still has the old flag.
            self.plugin.store.put(APNG_COVER_KEY, {"cover_id": cover_id, "enabled": True})
            old_settings = json.loads((await self.plugin.apng_cover()).body)
            self.assertFalse(old_settings["enabled"])
            self.assertTrue(old_settings["cover"])

            ordinary = await self.execute(event, model, "cat")
            self.assertFalse(ordinary["apng_cover_id"])
            self.assertIsInstance(
                self.plugin.context.send_message.await_args.args[1].chain[0], Image
            )

            request.method = "POST"
            self.assertTrue(json.loads((await self.plugin.apng_cover()).body)["enabled"])
            self.assertTrue(config.saved["apng_default_enabled"])
            default_apng = await self.execute(event, model, "cat")
            self.assertEqual(default_apng["apng_cover_id"], cover_id)
            self.assertIsInstance(
                self.plugin.context.send_message.await_args.args[1].chain[0], File
            )

            request.json.return_value = {"enabled": False}
            self.assertFalse(json.loads((await self.plugin.apng_cover()).body)["enabled"])
            manual_apng = await self.execute(event, model, "cat", flags={"伪装": True})
            self.assertEqual(manual_apng["apng_cover_id"], cover_id)

            request.json.return_value = {"enabled": True}
            self.assertTrue(json.loads((await self.plugin.apng_cover()).body)["enabled"])
            request.json.return_value = {"image": ""}
            cleared = json.loads((await self.plugin.apng_cover()).body)
            self.assertEqual((cleared["cover"], cleared["enabled"]), ("", False))
            self.assertFalse(config.saved["apng_default_enabled"])
            final = await self.execute(event, model, "cat")
            self.assertFalse(final["apng_cover_id"])

    def test_apng_switch_migrates_legacy_state_only_for_unset_config(self):
        from astrbot.core.config.astrbot_config import AstrBotConfig
        from astrbot_plugin_nai_series.storage import APNG_COVER_KEY

        root = Path(self.directory.name)
        path = root / "plugin.json"
        schema = json.loads(
            (Path(__file__).resolve().parents[1] / "_conf_schema.json").read_text(encoding="utf-8")
        )
        cover_id = self.plugin.store.save_reference(APNG_COVER_KEY, png())
        self.plugin.store.put(APNG_COVER_KEY, {"cover_id": cover_id, "enabled": True})
        config = AstrBotConfig(str(path), schema=schema)
        self.assertIsNone(config["apng_default_enabled"])
        with patch("astrbot_plugin_nai_series.main.StarTools.get_data_dir", return_value=root):
            behavior.NaiSeriesPlugin(MagicMock(), config)
            reloaded = AstrBotConfig(str(path), schema=schema)
            self.assertTrue(reloaded["apng_default_enabled"])
            reloaded.save_config({"apng_default_enabled": False})
            behavior.NaiSeriesPlugin(MagicMock(), reloaded)
            self.assertFalse(reloaded["apng_default_enabled"])

    async def test_apng_cover_removal_rolls_back_when_config_save_fails(self):
        from astrbot_plugin_nai_series.storage import APNG_COVER_KEY

        class FailingConfig(dict):
            def save_config(self):
                raise OSError("write failed")

        self.plugin.config = FailingConfig(self.plugin.config, apng_default_enabled=True)
        cover_id = self.plugin.store.save_reference(APNG_COVER_KEY, png())
        self.plugin.store.put(APNG_COVER_KEY, cover_id)
        request = SimpleNamespace(
            username="alice", method="POST", json=AsyncMock(return_value={"image": ""})
        )
        with patch("astrbot_plugin_nai_series.main.web_request", request):
            self.assertEqual((await self.plugin.apng_cover()).status_code, 500)
            self.assertTrue(self.plugin.config["apng_default_enabled"])
            self.assertEqual(self.plugin.store.apng_settings()[0], cover_id)
            request.method = "GET"
            current = json.loads((await self.plugin.apng_cover()).body)
            self.assertTrue(current["enabled"])
            self.assertTrue(current["cover"])

    async def test_restore_apng_from_attached_and_quoted_files(self):
        from astrbot.api.message_components import File, Image, Reply
        from astrbot_plugin_nai_series.apng import encode_apng
        from PIL import Image as PILImage

        cover = io.BytesIO()
        PILImage.new("RGB", (64, 64), "blue").save(cover, format="PNG")
        path = Path(self.directory.name) / "preview.png"
        path.write_bytes(encode_apng(png(), cover.getvalue()))
        attachment = File(name="preview.png", file=str(path))
        event = Event()
        event.get_message_str = lambda: "--还原"
        event.message_obj = SimpleNamespace(raw_message=None)
        for chain, handler in (
            ([attachment], lambda: self.plugin.cmd_nai5(event, "--还原")),
            ([Reply(id="123", chain=[attachment])], lambda: self.plugin.cmd_restore_apng(event)),
        ):
            with self.subTest(chain=chain):
                event.get_messages = lambda chain=chain: chain
                replies = [item async for item in handler()]
                self.assertEqual(len(replies), 1)
                self.assertIsInstance(replies[0][0], Image, replies)
                result = base64.b64decode(await replies[0][0].convert_to_base64())
                with PILImage.open(io.BytesIO(result)) as picture:
                    self.assertFalse(picture.is_animated)
                    self.assertEqual(picture.convert("RGB").getpixel((32, 32)), (255, 165, 0))
        self.assertTrue(event.call_llm)
        self.assertEqual(self.plugin.store.jobs(), [])
        self.plugin.router.generate.assert_not_awaited()

    async def test_disguise_quoted_jpeg_uploads_apng_without_creating_job(self):
        from astrbot.api.message_components import File, Reply
        from astrbot_plugin_nai_series.apng import restore_apng
        from astrbot_plugin_nai_series.storage import APNG_COVER_KEY
        from PIL import Image

        self.plugin.config["apng_default_enabled"] = False
        folder = Path(self.directory.name)
        source = folder / "picture.jpg"
        Image.new("RGB", (64, 64), "orange").save(source, format="JPEG")
        cover = io.BytesIO()
        Image.new("RGB", (64, 64), "blue").save(cover, format="PNG")
        cover_id = self.plugin.store.save_reference(APNG_COVER_KEY, cover.getvalue())
        self.plugin.store.put(APNG_COVER_KEY, cover_id)

        api = SimpleNamespace(call_action=AsyncMock())
        platform = SimpleNamespace(
            meta=lambda: SimpleNamespace(name="aiocqhttp"), get_client=lambda: api
        )
        self.plugin.context.get_platform_inst = MagicMock(return_value=platform)
        event = Event()
        event.get_platform_name = lambda: "aiocqhttp"
        event.get_self_id = lambda: "987"
        event.unified_msg_origin = "qq-adapter:GroupMessage:member_123"
        event.message_obj = SimpleNamespace(raw_message=None)
        event.get_messages = lambda: [
            Reply(id="123", chain=[File(name="picture.jpg", file=str(source))])
        ]
        with patch(
            "astrbot_plugin_nai_series.main.get_astrbot_temp_path",
            return_value=str(folder),
        ):
            self.assertEqual([item async for item in self.plugin.cmd_nai5(event, "--伪装")], [])
        args, params = api.call_action.await_args
        self.assertEqual(args, ("upload_group_file",))
        self.assertEqual(params["group_id"], 123)
        self.assertEqual(params["self_id"], 987)
        data = base64.b64decode(params["file"].removeprefix("base64://"), validate=True)
        with Image.open(io.BytesIO(data)) as packaged:
            self.assertTrue(packaged.default_image)
            self.assertEqual(packaged.convert("RGB").getpixel((32, 32)), (0, 0, 255))
        with (
            Image.open(source) as original,
            Image.open(io.BytesIO(restore_apng(data))) as restored,
        ):
            self.assertEqual(restored.convert("RGB").tobytes(), original.tobytes())
        self.assertEqual(self.plugin.store.jobs(), [])
        self.plugin.router.generate.assert_not_awaited()

    async def test_inspect_quoted_nai_image_renders_or_returns_metadata_text(self):
        from astrbot.api.message_components import File, Image, Reply
        from PIL import Image as PILImage
        from PIL.PngImagePlugin import PngInfo

        source = Path(self.directory.name) / "novelai.png"
        info = PngInfo()
        info.add_text("Software", "NovelAI")
        info.add_text(
            "Comment",
            json.dumps({"prompt": "<cat>", "uc": "blurry", "steps": 23, "seed": 123}),
        )
        PILImage.new("RGB", (64, 64), "orange").save(source, pnginfo=info)
        event = Event()
        event.message_obj = SimpleNamespace(raw_message=None)
        event.get_messages = lambda: [
            Reply(id="123", chain=[File(name="novelai.png", file=str(source))])
        ]
        self.plugin.html_render = AsyncMock(return_value=str(source))
        items = [item async for item in self.plugin.cmd_nai5(event, "--反推")]
        self.assertEqual(len(items), 1)
        self.assertIsInstance(items[0][0], Image)
        args, kwargs = self.plugin.html_render.await_args
        self.assertIn("NovelAI 图片元数据", args[0])
        self.assertEqual(args[1]["sections"], [("正向提示词", "<cat>"), ("负向提示词", "blurry")])
        self.assertEqual(kwargs, {"return_url": False, "umo": event.unified_msg_origin})

        self.plugin.html_render.reset_mock()
        self.plugin.config["metadata_as_image"] = False
        (message,) = [item async for item in self.plugin.cmd_nai5(event, "--反推")]
        self.assertIn("正向提示词\n<cat>", message)
        self.assertIn("负向提示词\nblurry", message)
        self.assertIn("生成参数", message)
        self.assertIn("123", message)
        self.plugin.html_render.assert_not_awaited()

        self.plugin.config["metadata_as_image"] = True
        self.plugin.html_render.side_effect = RuntimeError("unavailable")
        self.assertEqual([item async for item in self.plugin.cmd_nai5(event, "--反推")], [message])
        PILImage.new("RGB", (64, 64), "orange").save(source)
        (missing,) = [item async for item in self.plugin.cmd_nai5(event, "--反推")]
        self.assertIn("NovelAI", missing)
        self.assertEqual(self.plugin.store.jobs(), [])
        self.plugin.router.generate.assert_not_awaited()

    async def test_ranking_periods_and_image_setting(self):
        event = Event()
        self.plugin.config["send_text_as_image"] = False
        self.plugin.html_render = AsyncMock()
        with self.plugin.store.connect() as db:
            db.executemany(
                "INSERT INTO usage VALUES (?, ?, ?, ?)",
                [
                    ("1", "user", "2026-10-31", "generated"),
                    ("2", "user", "2026-11-01", "generated"),
                    ("3", "user", "2026-11-02", "generated"),
                    ("4", "user", "2026-11-04", "generated"),
                    ("5", "user", "2026-11-05", "generated"),
                    ("6", "user", "2026-11-04", "reserved"),
                ],
            )
        with patch("astrbot_plugin_nai_series.main.datetime") as clock:
            clock.now.return_value.astimezone.return_value.date.return_value = date(2026, 11, 4)
            for period, label, count in (
                ("日", "日榜", 1),
                ("周", "周榜", 2),
                ("总", "总榜", 5),
                ("", "总榜", 5),
            ):
                with self.subTest(period=period):
                    results = [
                        item
                        async for item in (
                            self.plugin.cmd_ranking(event, period)
                            if period
                            else self.plugin.cmd_ranking(event)
                        )
                    ]
                    self.assertIn(label, results[0])
                    self.assertIn(f"user: {count} 张", results[0])
            result = [item async for item in self.plugin.cmd_ranking(event, "年")]
            self.assertIn("用法", result[0])
        self.plugin.html_render.assert_not_awaited()

    async def test_admin_bypasses_daily_quota_but_is_counted(self):
        self.plugin.config.update(daily_user_limit=1, max_user_tasks=4, batch_max_count=4)
        admin = Event("admin")
        self.plugin._submit(admin, "nai-diffusion-5-full", "cat", count=2)
        await self.finish()
        self.plugin._submit(admin, "nai-diffusion-5-full", "cat")
        await self.finish()
        with self.plugin.store.connect() as db:
            self.assertEqual(
                db.execute(
                    "SELECT COUNT(*) FROM usage WHERE user_id=? AND status='generated'",
                    ("test:admin",),
                ).fetchone()[0],
                3,
            )
        result = [item async for item in self.plugin.cmd_ranking(admin)]
        self.assertIn("test:admin: 3 张", result[0])

        user = Event("user")
        user.is_admin = lambda: False
        self.plugin._submit(user, "nai-diffusion-5-full", "cat")
        with self.assertRaisesRegex(ValueError, "额度不足"):
            self.plugin._submit(user, "nai-diffusion-5-full", "cat")
        await self.finish()

    async def test_batch_atomic_limits_and_concurrent_delivery(self):
        self.plugin.config.update(max_user_tasks=4, queue_limit=4, batch_max_count=4)
        gate = asyncio.Event()

        async def generate(request):
            await gate.wait()
            return [GeneratedImage(png())], "test"

        self.plugin.router.generate.side_effect = generate
        event = Event()
        ids = self.plugin._submit(event, "nai-diffusion-5-full", "cat", count=4)
        self.assertEqual(len(ids), 4)
        self.assertEqual(len(self.plugin.store.jobs()), 4)
        with self.assertRaisesRegex(ValueError, "队列已满"):
            self.plugin._submit(event, "nai-diffusion-5-full", "dog")
        await asyncio.sleep(0.05)
        self.assertEqual(self.plugin.router.generate.await_count, 2)
        gate.set()
        await self.finish()
        self.assertEqual(self.plugin.router.generate.await_count, 4)
        self.assertEqual(self.plugin.context.send_message.await_count, 4)
        self.assertTrue(all(j["state"] == "delivered" for j in self.plugin.store.jobs()))

    async def test_batch_completion_once_and_conversation_change_gate(self):
        self.plugin.config.update(max_user_tasks=4, enable_llm_tool=True)
        self.plugin.queue.completed = self.plugin._completed
        conversation = object()
        manager = SimpleNamespace(
            get_curr_conversation_id=AsyncMock(return_value="conversation-1"),
            get_conversation=AsyncMock(return_value=conversation),
        )
        adapter = SimpleNamespace(create_event=MagicMock(), commit_event=MagicMock())
        synthetic = Event()
        synthetic.request_llm = MagicMock(return_value=SimpleNamespace())
        adapter.create_event.return_value = synthetic
        self.plugin.context.conversation_manager = manager
        self.plugin.context.get_platform_inst = lambda platform_id: adapter
        target = dict(
            conversation_id="conversation-1",
            platform_id="QQ",
            message_type="GroupMessage",
            self_id="42",
            session_id="123",
            sender_id="1",
            sender_name="tester",
            group_id="123",
            source_message_id="456",
        )
        event = Event()
        ids = self.plugin._submit(
            event, "nai-diffusion-5-full", "猫", count=3, completion=target, origin="tool"
        )
        await self.finish()
        adapter.commit_event.assert_called_once()
        self.assertEqual(adapter.create_event.call_args.args[0].message[1].id, "456")
        self.assertEqual(synthetic.request_llm.call_args.kwargs["conversation"], conversation)
        self.assertIn("用户描述 猫", synthetic.request_llm.call_args.kwargs["prompt"])
        self.assertEqual(
            self.plugin.store.get(
                "completion:" + self.plugin.store.job(ids[0], self.plugin._key(event))["batch_id"]
            ),
            True,
        )
        req = SimpleNamespace(system_prompt="", func_tool=None)
        await self.plugin.silence_tool_status(event, req)
        self.assertIn("实际提示词", req.system_prompt)

        manager.get_curr_conversation_id.return_value = "conversation-2"
        self.plugin._submit(event, "nai-diffusion-5-full", "dog", completion=target, origin="tool")
        await self.finish()
        adapter.commit_event.assert_called_once()

    async def test_only_tool_jobs_appear_in_llm_context_even_after_commands(self):
        self.plugin.config.update(enable_llm_tool=True, max_user_tasks=8)
        event = Event()
        self.plugin._submit(event, "nai-diffusion-5-full", "bot画的猫", origin="tool")
        await self.finish()
        for number in range(5):
            self.plugin._submit(event, "nai-diffusion-5-full", f"用户指令{number}")
        await self.finish()
        req = SimpleNamespace(system_prompt="", func_tool=None)
        await self.plugin.silence_tool_status(event, req)
        self.assertIn("bot画的猫", req.system_prompt)
        self.assertNotIn("用户指令", req.system_prompt)

    async def test_command_task_never_dispatches_completion_even_with_target(self):
        self.plugin.queue.completed = self.plugin._completed
        event = Event()
        target = {"conversation_id": "unchanged"}
        self.plugin.context.conversation_manager = SimpleNamespace(
            get_curr_conversation_id=AsyncMock(return_value="unchanged")
        )
        self.plugin._submit(event, "nai-diffusion-5-full", "指令画的猫", completion=target)
        await self.finish()
        self.plugin.context.conversation_manager.get_curr_conversation_id.assert_not_awaited()

    async def test_invalid_batch_rejects_without_partial_submission(self):
        event = Event()
        with self.assertRaisesRegex(ValueError, "每次可生成"):
            self.plugin._submit(event, "nai-diffusion-5-full", "cat", count=9)
        self.assertEqual(self.plugin.store.jobs(), [])

    async def test_tool_returns_immediately_and_sends_only_image(self):
        self.plugin.config.update(enable_llm_tool=True, show_translated_prompt=True)
        self.plugin.translator.translate = AsyncMock(return_value="one orange cat")
        gate = asyncio.Event()

        async def generate(request):
            await gate.wait()
            return [GeneratedImage(png())], "test"

        self.plugin.router.generate.side_effect = generate
        event = Event()
        result = await asyncio.wait_for(
            self.plugin.generate_as_tool(event, "nai5", {"prompt": "一只橘猫"}), 0.2
        )
        self.assertIsNone(result)
        await asyncio.sleep(0)
        self.assertEqual(self.plugin.pending, 1)
        self.assertFalse(event.messages)
        self.plugin.context.send_message.assert_not_awaited()
        gate.set()
        await self.finish()
        from astrbot.api.message_components import Image

        calls = self.plugin.context.send_message.call_args_list
        self.assertEqual(len(calls), 1)
        self.assertIsInstance(calls[0].args[1].chain[0], Image)
        self.assertEqual(len(calls[0].args[1].chain), 1)

    async def test_real_executor_returns_none_without_sending_text(self):
        from astrbot.core.astr_agent_tool_exec import FunctionToolExecutor
        from astrbot_plugin_nai_series.tools import make_tools

        event = Event()
        self.plugin.config["enable_llm_tool"] = True
        context = SimpleNamespace(context=SimpleNamespace(event=event), tool_call_timeout=2)
        outputs = [
            value
            async for value in FunctionToolExecutor.execute(
                make_tools(self.plugin)[0], context, prompt="cat"
            )
        ]
        self.assertEqual(outputs, [None])
        self.assertFalse(event.messages)
        await self.finish()

    async def test_same_turn_duplicate_is_not_charged_twice(self):
        self.plugin.config["enable_llm_tool"] = True
        event = Event()
        for _ in range(2):
            await self.plugin.generate_as_tool(event, "nai5", {"prompt": "cat"})
        await self.finish()
        self.assertEqual(self.plugin.router.generate.await_count, 1)

    async def test_tool_default_presets_are_independent_of_session_choice(self):
        self.plugin.config.update(enable_llm_tool=True, llm_preset_nai4="A", llm_preset_nai5="B")
        event = Event()
        self.plugin._choose(event, "nai4", "none")
        self.plugin._choose(event, "nai5", "none")
        for family, expected in (("nai4", "style4"), ("nai5", "style5")):
            self.plugin.config["llm_model"] = family
            await self.plugin.generate_as_tool(event, family, {"prompt": "cat"})
            await self.finish()
            request = self.plugin.router.generate.call_args.args[0]
            self.assertEqual(request.prompt, f"{expected}, cat")
            self.assertEqual(request.negative_prompt, "bad" + family[-1])
        command = await self.execute(event, "nai5", "cat")
        self.assertEqual(command["request"]["prompt"], "cat")

    async def test_blank_fixed_preset_uses_model_default_not_session(self):
        self.plugin.config.update(enable_llm_tool=True, llm_preset_nai5=" ")
        event = Event()
        self.plugin._choose(event, "nai5", "none")
        await self.plugin.generate_as_tool(event, "nai5", {"prompt": "cat"})
        await self.finish()
        self.assertEqual(self.plugin.router.generate.call_args.args[0].prompt, "style5, cat")

    async def test_fixed_none_disables_preset_even_with_session_choice(self):
        self.plugin.config.update(enable_llm_tool=True, llm_preset_nai5="none")
        event = Event()
        self.plugin._choose(event, "nai5", "B")
        await self.plugin.generate_as_tool(event, "nai5", {"prompt": "cat"})
        await self.finish()
        self.assertEqual(self.plugin.router.generate.call_args.args[0].prompt, "cat")

    async def test_invalid_fixed_preset_rejects_without_generation(self):
        self.plugin.config.update(enable_llm_tool=True)
        for name in ("missing", "A"):
            self.plugin.config["llm_preset_nai5"] = name
            event = Event()
            await self.plugin.generate_as_tool(event, "nai5", {"prompt": "cat"})
            self.assertIn("不存在", event.get_extra("_nai_rejected"))
            self.assertIn("可用预设: B", event.get_extra("_nai_rejected"))
        self.assertEqual(self.plugin.store.jobs(), [])
        self.plugin.router.generate.assert_not_awaited()

    async def test_explicit_tool_preset_bypasses_invalid_default_and_applies_options(self):
        self.plugin.config.update(
            enable_llm_tool=True,
            llm_preset_nai5="missing",
            daily_user_limit=2,
            character_references=[{"id": "meow", "prompt": "white paws"}],
        )
        event = Event()
        event.is_admin = lambda: False
        options = {
            "prompt": "cat",
            "preset": "B",
            "size": "横图",
            "steps": 12,
            "scale": 4.5,
            "count": 2,
            "character_id": "meow",
        }
        from astrbot_plugin_nai_series.tools import make_tools

        tool = make_tools(self.plugin)[0]
        context = SimpleNamespace(context=SimpleNamespace(event=event))
        for _ in range(2):
            await tool.call(context, **options)
        await self.finish()
        self.assertEqual(self.plugin.router.generate.await_count, 2)
        for call in self.plugin.router.generate.await_args_list:
            request = call.args[0]
            self.assertEqual((request.prompt, request.negative_prompt), ("style5, cat", "bad5"))
            self.assertEqual(
                (request.width, request.height, request.steps, request.scale), (1216, 832, 12, 4.5)
            )
            self.assertEqual(request.character_prompts, ("white paws",))
        other = Event()
        other.is_admin = lambda: False
        await tool.call(SimpleNamespace(context=SimpleNamespace(event=other)), **options)
        await self.finish()
        self.assertTrue(other.get_extra("_nai_rejected"))
        self.assertEqual(self.plugin.router.generate.await_count, 2)

    async def test_invalid_explicit_tool_preset_rejects_before_submission(self):
        self.plugin.config.update(enable_llm_tool=True, llm_preset_nai5="B")
        for preset in ("missing", "A"):
            event = Event()
            await self.plugin.generate_as_tool(event, "nai5", {"prompt": "cat", "preset": preset})
            self.assertTrue(event.get_extra("_nai_rejected"))
        self.assertFalse(self.plugin.store.jobs())
        self.plugin.router.generate.assert_not_awaited()

    async def test_rejection_is_visible_once_without_paid_request(self):
        self.plugin.config.update(enable_llm_tool=True, llm_preset_nai5="missing")
        event = Event()
        for _ in range(2):
            await self.plugin.generate_as_tool(event, "nai5", {"prompt": "cat"})
        self.plugin.context.send_message.assert_awaited_once()
        chain = self.plugin.context.send_message.call_args.args[1].chain
        self.assertIn("聊天生图预设 missing 不存在", chain[0].text)
        self.plugin.router.generate.assert_not_awaited()

    async def test_selected_model_overrides_stale_tool_and_command_is_unchanged(self):
        from astrbot_plugin_nai_series.tools import make_tools

        self.plugin.config.update(
            enable_llm_tool=True, llm_model="nai4", model_nai4="nai-diffusion-4-5-curated"
        )
        self.assertEqual(
            [t.name for t in make_tools(self.plugin) if t.name.endswith("_image")],
            ["nai4_generate_image", "nai4_edit_image"],
        )
        event = Event()
        await self.plugin.generate_as_tool(event, "nai5", {"prompt": "cat", "model": "nai5"})
        await self.finish()
        request = self.plugin.router.generate.call_args.args[0]
        self.assertEqual(request.model, "nai-diffusion-4-5-curated")
        self.assertEqual(request.prompt, "style4, cat")
        self.assertEqual(request.negative_prompt, "bad4")
        job = await self.execute(event, self.plugin._model("nai5"), "cat")
        self.assertEqual(job["request"]["model"], "nai-diffusion-5-full")

    def test_model_switch_exposes_only_selected_tool(self):
        from astrbot_plugin_nai_series.tools import make_tools

        for family in ("nai4", "nai5"):
            self.plugin.config["llm_model"] = family
            tools = make_tools(self.plugin)
            self.assertEqual(
                {t.name for t in tools},
                {
                    family + "_generate_image",
                    family + "_edit_image",
                    "nai_list_options",
                    "nai_save_character",
                },
            )
            self.assertNotIn("model", tools[0].parameters["properties"])
            self.assertTrue(
                {
                    "preset",
                    "size",
                    "character_id",
                    "reference_mode",
                    "image_index",
                    "reference_index",
                    "reference_type",
                    "steps",
                    "scale",
                }
                <= tools[0].parameters["properties"].keys()
            )
        self.plugin.config["llm_model"] = "invalid"
        with self.assertRaisesRegex(ValueError, "聊天生图模型"):
            make_tools(self.plugin)

    async def test_llm_batch_count_and_same_turn_deduplication(self):
        self.plugin.config.update(enable_llm_tool=True, max_user_tasks=4)
        event = Event()
        kwargs = {"prompt": "三张橘猫", "count": 3}
        self.assertIsNone(await self.plugin.generate_as_tool(event, "nai5", kwargs))
        self.assertIsNone(await self.plugin.generate_as_tool(event, "nai5", kwargs))
        await self.finish()
        self.assertEqual(self.plugin.router.generate.await_count, 3)
        self.assertEqual(self.plugin.context.send_message.await_count, 3)
        self.assertEqual(len(self.plugin.store.jobs(self.plugin._key(event))), 3)

    def test_tool_description_teaches_english_tags_and_matches_batch_limit(self):
        from astrbot_plugin_nai_series.tools import make_tools

        self.plugin.config["batch_max_count"] = 4
        for tool in make_tools(self.plugin):
            if not tool.name.endswith("_image"):
                continue
            self.assertIn("preset", tool.parameters["properties"])
            self.assertIn("英文 Danbooru", tool.description)
            self.assertIn("数量、位置、否定", tool.description)
            self.assertIn("画师串和负面词由插件", tool.description)
            self.assertIn(
                "英文 NAI 正向 tags", tool.parameters["properties"]["prompt"]["description"]
            )
            self.assertEqual(tool.parameters["properties"]["count"]["maximum"], 4)
        self.plugin.config["batch_max_count"] = 6
        self.assertEqual(make_tools(self.plugin)[0].parameters["properties"]["count"]["maximum"], 6)

    async def test_snapshot_survives_preset_and_model_edits_in_queue(self):
        self.plugin.translator.translate = AsyncMock(return_value="translated cat")
        event = Event()
        self.plugin._submit(event, self.plugin._model("nai5"), "cat")
        self.plugin.config["presets"][1]["artist_prompt"] = "WRONG"
        self.plugin.config["presets"][1]["negative_prompt"] = "WRONG"
        self.plugin.config["model_nai5"] = "nai-diffusion-5-curated"
        await self.finish()
        req = self.plugin.router.generate.call_args.args[0]
        self.assertEqual(
            (req.model, req.prompt, req.negative_prompt),
            ("nai-diffusion-5-full", "style5, translated cat", "bad5"),
        )

    async def test_translation_sections_are_split_in_sent_request_and_reroll(self):
        event = Event()
        self.plugin.translator.translate = AsyncMock(
            return_value="POSITIVE:\r\ncat, garden\r\n\r\nUNDESIRED:\r\nblurry, watermark"
            "\r\nOPTIONAL CHARACTER PROMPTS:\r\nCHAR1: blue eyes\r\nCHAR2: green scarf"
        )
        await self.execute(event, "nai5", "两只猫在花园")
        generated = self.plugin.router.generate.await_args.args[0]
        self.assertEqual(generated.prompt, "style5, cat, garden")
        self.assertEqual(generated.character_prompts, ("blue eyes", "green scarf"))
        self.assertEqual(generated.negative_prompt, "bad5, blurry, watermark")
        [item async for item in self.plugin.cmd_reroll(event)]
        await self.finish()
        self.plugin.translator.translate.assert_awaited_once()
        self.assertEqual(self.plugin.router.generate.await_args.args[0], generated)

    async def test_inline_negative_section_and_missing_positive(self):
        event = Event()
        self.plugin.translator.translate = AsyncMock(return_value="positive: cat undesired: blur")
        await self.execute(event, "nai5", "一只猫")
        generated = self.plugin.router.generate.await_args.args[0]
        self.assertEqual(
            (generated.prompt, generated.negative_prompt), ("style5, cat", "bad5, blur")
        )
        self.plugin.router.generate.reset_mock()
        self.plugin.translator.translate.return_value = "POSITIVE:\nUNDESIRED:\nblur"
        job = await self.execute(event, "nai5", "两只猫")
        self.plugin.router.generate.assert_not_awaited()
        self.assertIn("缺少正向提示词", job["generation_error"])

    async def test_global_capacity_counts_waiters_and_cancel_before_start(self):
        self.plugin.config.update(max_user_tasks=10, queue_limit=3)
        gate = asyncio.Event()
        self.plugin.router.generate.side_effect = lambda request: None

        async def generate(request):
            await gate.wait()
            return [GeneratedImage(png())], "test"

        self.plugin.router.generate.side_effect = generate
        event = Event()
        ids = [self.plugin._submit(event, "nai-diffusion-5-full", f"cat {n}") for n in range(3)]
        with self.assertRaisesRegex(ValueError, "队列已满"):
            self.plugin._submit(Event("2"), "nai-diffusion-5-full", "cat")
        await self.plugin.queue.cancel(self.plugin._key(event), ids[2])
        await asyncio.sleep(0)
        self.assertEqual(self.plugin.router.generate.await_count, 2)
        gate.set()
        await self.finish()
        self.assertEqual(self.plugin.pending, 0)
        self.assertEqual(
            self.plugin.store.job(ids[2], self.plugin._key(event))["state"], "cancelled"
        )

    async def test_restart_only_recovers_unsubmitted_or_generated(self):
        owner = self.plugin._key(Event())
        req = asdict(GenerationRequest("nai-diffusion-5-full", "style, cat", "bad5"))
        for state in ["queued", "translating", "running", "generated", "sending"]:
            self.plugin.store.save_job(
                {
                    "id": state,
                    "state": state,
                    "owner": owner,
                    "umo": Event.unified_msg_origin,
                    "request": req,
                    "created": time.time(),
                    "original_prompt": "cat",
                    "artist": "style",
                    "silent": True,
                    "raw": True,
                    "preview": None,
                }
            )
        self.plugin.store.image_path("generated").write_bytes(png())
        self.plugin.queue.start()
        await self.finish()
        self.assertEqual(self.plugin.router.generate.await_count, 2)
        self.assertEqual(self.plugin.context.send_message.await_count, 3)
        self.assertEqual(self.plugin.store.job("running", owner)["state"], "interrupted")
        self.assertEqual(self.plugin.store.job("sending", owner)["state"], "send_unknown")

    async def test_two_owners_cannot_recover_same_jobs(self):
        self.plugin.queue.start()
        other = BackgroundQueue(self.plugin.store, {}, self.plugin._process_job)
        with self.assertRaisesRegex(ValueError, "已有"):
            other.start()
        await self.plugin.queue.close()
        other.start()
        await other.close()

    async def test_shutdown_does_not_repeat_paid_generation(self):
        gate = asyncio.Event()

        async def generate(request):
            await gate.wait()
            return [GeneratedImage(png())], "test"

        self.plugin.router.generate.side_effect = generate
        event = Event()
        task_id = self.plugin._submit(event, "nai-diffusion-5-full", "cat")
        await asyncio.sleep(0)
        await self.plugin.queue.close()
        self.assertEqual(
            self.plugin.store.job(task_id, self.plugin._key(event))["state"], "interrupted"
        )
        self.plugin.queue = BackgroundQueue(self.plugin.store, {}, self.plugin._process_job)
        self.plugin.queue.start()
        await self.finish()
        self.assertEqual(self.plugin.router.generate.await_count, 1)

    async def test_silent_failure_and_owner_scoped_retrieval(self):
        self.plugin.config["enable_llm_tool"] = True
        self.plugin.context.send_message.side_effect = TimeoutError("unknown")
        event = Event()
        await self.plugin.generate_as_tool(event, "nai5", {"prompt": "cat"})
        await self.finish()
        job = self.plugin.store.jobs()[0]
        self.assertEqual(job["state"], "send_unknown")
        self.assertEqual(self.plugin.context.send_message.await_count, 1)
        denied = [r async for r in self.plugin.cmd_retrieve(Event("other"), job["id"])]
        self.assertIn("未找到", denied[0])
        images = [r async for r in self.plugin.cmd_retrieve(event, job["id"])]
        self.assertIsInstance(images[0], list)
        self.assertEqual(self.plugin.router.generate.await_count, 1)

    async def test_tool_status_guard_leaves_other_tools_untouched(self):
        from astrbot.api.event import MessageChain

        self.plugin.config["enable_llm_tool"] = True
        event = Event()
        await self.plugin.silence_tool_status(event, SimpleNamespace(system_prompt=""))
        await event.send(MessageChain(type="tool_call").message("调用工具 nai5_generate_image"))
        await event.send(MessageChain(type="tool_call").message("调用工具 search"))
        self.assertEqual(len(event.messages), 1)

    async def test_none_platform_match_is_not_success(self):
        self.plugin.context.send_message.return_value = False
        job = await self.execute(Event(), "nai-diffusion-5-full", "cat", silent=True)
        self.assertEqual(job["state"], "send_unknown")

    async def test_terminate_uses_real_tool_manager_api_and_releases_owner(self):
        from astrbot.core.provider.func_tool_manager import FunctionToolManager
        from astrbot_plugin_nai_series.tools import make_tools

        manager = FunctionToolManager()
        self.plugin.context.provider_manager = SimpleNamespace(llm_tools=manager)
        self.plugin._tool_names = [tool.name for tool in make_tools(self.plugin)]
        self.plugin.queue.start()
        await self.plugin.terminate()
        self.assertIsNone(self.plugin.queue.lock)

    async def test_llm_preamble_suppressed_but_normal_final_preserved(self):
        from astrbot.core.message.message_event_result import MessageEventResult, ResultContentType

        self.plugin.config["enable_llm_tool"] = True
        event = Event()
        await self.plugin.silence_tool_status(event, SimpleNamespace(system_prompt=""))
        event.result = (
            MessageEventResult()
            .message("正在生成")
            .set_result_content_type(ResultContentType.LLM_RESULT)
        )
        await self.plugin.silence_tool_reply(event)
        self.assertIsNone(event.result)
        await self.plugin.before_tool(event, SimpleNamespace(name="nai5_generate_image"), {})
        await event.send(MessageEventResult().message("已生成"))
        self.assertFalse(event.messages)
        other = Event()
        await self.plugin.silence_tool_status(other, SimpleNamespace(system_prompt=""))
        await self.plugin.agent_done(other, None, None)
        other.result = (
            MessageEventResult()
            .message("正常聊天")
            .set_result_content_type(ResultContentType.LLM_RESULT)
        )
        await self.plugin.silence_tool_reply(other)
        self.assertEqual(other.result.chain[0].text, "正常聊天")

    async def test_streamed_preamble_is_not_sent_before_tool_selection(self):
        from astrbot.api.event import MessageChain

        self.plugin.config["enable_llm_tool"] = True
        event = Event()

        async def send_stream(generator, use_fallback=False):
            async for chain in generator:
                await event.send(chain)

        event.send_streaming = send_stream
        await self.plugin.silence_tool_status(event, SimpleNamespace(system_prompt=""))

        async def stream():
            yield MessageChain().message("正在画")
            await self.plugin.before_tool(event, SimpleNamespace(name="nai5_generate_image"), {})

        await event.send_streaming(stream(), True)
        self.assertFalse(event.messages)
