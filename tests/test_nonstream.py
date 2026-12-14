"""Exercise both relay transports with actual HTTP requests and no paid API calls."""

import asyncio
import base64
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from aiohttp import ClientConnectionError, ClientTimeout, web
from astrbot_plugin_nai_series.models import GenerationRequest
from astrbot_plugin_nai_series.providers import (
    GenerationError,
    OfficialNovelAIProvider,
    OpenAIImagesProvider,
    ProviderRouter,
    download_image,
    openai_response_objects,
)
from test_behavior import NaiSeriesPlugin
from test_core import PNG

HAS_ASTRBOT = NaiSeriesPlugin is not None

B64 = base64.b64encode(PNG).decode()
URI = f"data:image/png;base64,{B64}"
REQUEST = GenerationRequest("nai-diffusion-5-full", "cat", "")


def chat(content):
    return {"choices": [{"index": 0, "message": {"content": content}, "finish_reason": "stop"}]}


def sse(*objects):
    return (
        ": heartbeat\n\n"
        + "".join("data: " + json.dumps(item) + "\n\n" for item in objects)
        + "data: [DONE]\n\n"
    )


class RelayTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.requests = []
        self.body = json.dumps({"data": [{"b64_json": B64}]}).encode()
        self.content_type = "application/json"
        self.status = 200
        self.model_status = {}
        self.download_status = 200
        self.downloads = []

        async def generate(request):
            payload = await request.json()
            self.requests.append((request.path, payload, dict(request.headers)))
            status = self.model_status.get(payload.get("model"), self.status)
            if self.content_type == "text/event-stream":
                response = web.StreamResponse(
                    status=status, headers={"Content-Type": self.content_type}
                )
                await response.prepare(request)
                for offset in range(0, len(self.body), 17):
                    await response.write(self.body[offset : offset + 17])
                    await asyncio.sleep(0)
                await response.write_eof()
                return response
            return web.Response(body=self.body, status=status, content_type=self.content_type)

        async def image(request):
            self.downloads.append(request.path)
            return web.Response(body=PNG, status=self.download_status, content_type="image/png")

        app = web.Application()
        app.router.add_post("/v1/images/generations", generate)
        app.router.add_post("/v1/chat/completions", generate)
        app.router.add_get("/image.png", image)
        app.router.add_get("/image(with-parentheses).png", image)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        self.base_url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
        self.image_url = self.base_url + "/image.png"
        self.provider = OpenAIImagesProvider("mock", self.base_url + "/v1", "fake-credential")
        # Production still rejects private downloads. The test enables only this mock GET.
        self.public_ip = patch(
            "astrbot_plugin_nai_series.providers.ipaddress",
            SimpleNamespace(ip_address=lambda _: SimpleNamespace(is_global=True)),
        )

    async def asyncTearDown(self):
        await self.runner.cleanup()

    def set_json(self, value):
        self.content_type = "application/json"
        self.body = json.dumps(value).encode()

    async def assert_image(self):
        with self.public_ip:
            images = await self.provider.generate(REQUEST)
        self.assertEqual([item.data for item in images], [PNG])

    async def test_default_missing_field_and_all_three_routes(self):
        for stream in (None, False, True):
            config = {}
            for name in ("primary", "secondary", "third"):
                config[f"{name}_base_url"] = self.base_url + "/v1"
                config[f"{name}_api_key"] = "fake-credential"
            if stream is not None:
                config["use_stream"] = stream
            router = ProviderRouter(config)
            for provider in router.providers:
                await provider.generate(REQUEST)
                _, payload, headers = self.requests[-1]
                self.assertEqual(payload["stream"], stream is True)
                self.assertNotIn("event-stream", headers.get("Accept", ""))
        official = ProviderRouter(
            {
                "primary_base_url": "https://image.novelai.net/v1",
                "primary_api_key": "fake-credential",
                "use_stream": True,
            }
        )
        self.assertIsInstance(official.providers[0], OfficialNovelAIProvider)

    async def test_nonstream_formats_with_both_switch_values(self):
        for stream in (False, True):
            self.provider.use_stream = stream
            formats = [
                {"data": [{"b64_json": B64}]},
                {"data": [{"url": self.image_url}]},
                chat(f"图片：![cat]({self.image_url})"),
                chat(URI),
                chat(f"![cat]({URI})"),
                chat(
                    [
                        {"type": "text", "text": "图片："},
                        {"type": "image_url", "image_url": {"url": self.image_url}},
                    ]
                ),
                chat(
                    [
                        {"type": "text", "text": "图片："},
                        {"type": "text", "text": f"![]({self.image_url})"},
                    ]
                ),
                chat([{"type": "image_url", "image_url": {"url": URI}}]),
                chat(["图片：", {"type": "text", "text": URI}]),
                chat(f'![cat](<{self.image_url}> "生成图")'),
            ]
            for response in formats:
                with self.subTest(stream=stream, format=formats.index(response)):
                    self.set_json(response)
                    await self.assert_image()
                    self.assertEqual(self.requests[-1][1]["stream"], stream)
        self.assertTrue(self.downloads)

    async def test_img2img_obeys_switch_and_preserves_reference(self):
        for stream in (False, True):
            self.provider.use_stream = stream
            await self.provider.generate(
                GenerationRequest(
                    "nai-diffusion-5-full",
                    "cat",
                    "",
                    action="img2img",
                    image=B64,
                    strength=0.7,
                    noise=0.2,
                )
            )
            payload = self.requests[-1][1]
            self.assertEqual(payload["stream"], stream)
            self.assertEqual(payload["action"], "img2img")
            self.assertEqual(payload["image"], B64)
            self.assertEqual((payload["strength"], payload["noise"]), (0.7, 0.2))

    async def test_sse_fallback_images_and_split_chat_content(self):
        markdown = f"![]({self.image_url})"
        formats = [
            sse({"data": [{"b64_json": B64}]}),
            sse({"data": [{"url": self.image_url}]}),
            sse(chat(URI)),
            sse(
                *[
                    {"choices": [{"index": 0, "delta": {"content": text}}]}
                    for text in (markdown[:8], markdown[8:])
                ]
            ),
            sse(
                *[
                    {"choices": [{"index": 0, "delta": {"content": text}}]}
                    for text in (URI[:25], URI[25:80], URI[80:])
                ]
            ),
            sse({"image": B64, "final": False}, {"image": B64, "final": True}),
        ]
        for stream in (False, True):
            self.provider.use_stream = stream
            for content_type in ("text/event-stream", "application/json"):
                self.content_type = content_type
                for response in formats:
                    with self.subTest(stream=stream, content_type=content_type):
                        self.body = response.encode()
                        await self.assert_image()

    async def test_standard_image_generation_completed_event_uses_top_level_b64_json(self):
        self.content_type = "text/event-stream"
        self.body = sse({"type": "image_generation.completed", "b64_json": B64}).encode()
        await self.assert_image()

    async def test_markdown_image_url_with_parentheses_is_downloaded(self):
        image_url = self.base_url + "/image(with-parentheses).png"
        self.set_json(chat(f"![cat]({image_url})"))
        with self.public_ip:
            images = await self.provider.generate(REQUEST)
        self.assertEqual([item.data for item in images], [PNG])

    async def test_multiple_images_and_content_parts(self):
        self.set_json(
            chat(
                [
                    {"type": "text", "text": f"![]({self.image_url})"},
                    {"type": "image_url", "image_url": {"url": URI}},
                ]
            )
        )
        with self.public_ip:
            images = await self.provider.generate(REQUEST)
        self.assertEqual(len(images), 2)

    async def test_http_and_errors_are_distinct_and_do_not_echo_body(self):
        for stream in (False, True):
            self.provider.use_stream = stream
            self.status = 429
            self.set_json({"error": {"message": "do-not-log-response-body-fake-credential"}})
            with self.assertRaisesRegex(GenerationError, "HTTP 429") as context:
                await self.provider.generate(REQUEST)
            self.assertEqual(context.exception.status, 429)
            self.assertNotIn("fake-credential", str(context.exception))
            self.assertNotIn("do-not-log", str(context.exception))
            self.status = 200
            cases = [
                ({"data": []}, "没有图片"),
                (chat("已生成，但没有图片链接"), "没有图片"),
                ({"unrecognized": "fake-credential"}, "格式无法识别"),
                ([], "格式无法识别"),
                ({"data": {}}, "格式无法识别"),
                ({"data": ["bad"]}, "格式无法识别"),
                ({"data": [{"b64_json": "bad-base64"}]}, "Base64 格式无法识别"),
                ({"data": [{"b64_json": 123}]}, "格式无法识别"),
                ({"data": [{"b64_json": base64.b64encode(b"not-image").decode()}]}, "有效图片"),
                (chat({"invalid": True}), "content 应为文本或数组"),
                (chat([123]), "content 数组条目无效"),
                (
                    chat([{"type": "image_url", "image_url": {"url": "data:image/png;base64,?"}}]),
                    "data URI",
                ),
                ({"choices": {}}, "choices 应为数组"),
                ({"choices": [123]}, "choices 数组条目无效"),
                ({"choices": [{"message": "bad"}]}, "message 应为对象"),
            ]
            for response, message in cases:
                self.set_json(response)
                with self.assertRaisesRegex(GenerationError, message) as context:
                    await self.provider.generate(REQUEST)
                self.assertNotIn("fake-credential", str(context.exception))
            for body, message in [
                ("<html>fake-credential</html>", "格式无法识别"),
                ("data: not-json\n\n", "格式无法识别"),
                (sse({"error": {"message": "fake-credential"}}), "上游错误"),
            ]:
                self.body = body.encode()
                with self.assertRaisesRegex(GenerationError, message) as context:
                    await self.provider.generate(REQUEST)
                self.assertNotIn("fake-credential", str(context.exception))

    async def test_download_failure_keeps_http_separate_from_generation_http(self):
        self.set_json({"data": [{"url": self.image_url}]})
        self.download_status = 403
        with (
            self.public_ip,
            self.assertRaisesRegex(GenerationError, "URL 下载失败.*HTTP 403") as context,
        ):
            await self.provider.generate(REQUEST)
        # Download rejection must never trigger a new paid generation via another route.
        self.assertIsNone(context.exception.status)
        self.assertEqual(len(self.requests), 1)

    async def test_download_network_errors_and_invalid_address(self):
        self.set_json({"data": [{"url": self.image_url}]})
        for error, expected in (
            (asyncio.TimeoutError(), "下载超时"),
            (ClientConnectionError(), "网络连接错误"),
        ):
            with patch("aiohttp.ClientSession.get", side_effect=error):
                with self.public_ip, self.assertRaisesRegex(GenerationError, expected):
                    await self.provider.generate(REQUEST)
        with self.assertRaisesRegex(GenerationError, "地址无效"):
            await download_image("file:///fake-credential", ClientTimeout(total=1))
        with self.assertRaisesRegex(GenerationError, "内网"):
            await download_image(self.image_url, ClientTimeout(total=1))

    async def test_generation_timeout_network_and_size_errors(self):
        for error, message in (
            (asyncio.TimeoutError(), "图片请求超时"),
            (ClientConnectionError(), "图片网络请求失败"),
        ):
            with patch("aiohttp.ClientSession.post", side_effect=error):
                with self.assertRaisesRegex(GenerationError, message):
                    await self.provider.generate(REQUEST)
        with patch(
            "astrbot_plugin_nai_series.providers.read_limited",
            AsyncMock(side_effect=GenerationError("图片接口响应超出大小限制")),
        ):
            with self.assertRaisesRegex(GenerationError, "超出大小限制"):
                await self.provider.generate(REQUEST)

    async def test_router_does_not_retry_parse_or_download_errors(self):
        for error in (GenerationError("返回里没有图片"), GenerationError("URL 下载失败: HTTP 403")):
            first = SimpleNamespace(name="first", request_mode="openai", generate=AsyncMock())
            second = SimpleNamespace(name="second", request_mode="openai", generate=AsyncMock())
            first.generate.side_effect = error
            router = ProviderRouter({})
            router.providers = [first, second]
            with self.assertRaises(GenerationError):
                await router.generate(REQUEST)
            second.generate.assert_not_awaited()

    async def test_router_retries_the_preferred_site_on_each_new_request(self):
        first = SimpleNamespace(
            name="primary", request_mode="openai", generate=AsyncMock(return_value=["a"])
        )
        second = SimpleNamespace(
            name="secondary", request_mode="openai", generate=AsyncMock(return_value=["b"])
        )
        router = ProviderRouter({})
        router.providers = [first, second]
        self.assertEqual((await router.generate(REQUEST))[1], "primary")
        self.assertEqual((await router.generate(REQUEST))[1], "primary")
        first.generate.side_effect = GenerationError("unauthorized", status=401)
        self.assertEqual((await router.generate(REQUEST))[1], "secondary")
        first.generate.reset_mock()
        self.assertEqual((await router.generate(REQUEST))[1], "secondary")
        first.generate.assert_awaited_once()
        first.generate.side_effect = GenerationError("server error", status=500)
        second.generate.reset_mock()
        with self.assertRaises(GenerationError):
            await router.generate(REQUEST)
        second.generate.assert_not_awaited()

    def test_multiline_sse_and_malformed_encoding(self):
        body = b'event: message\ndata: {"data":\ndata: []}\n\ndata: [DONE]\n\n'
        self.assertEqual(openai_response_objects(body), [{"data": []}])
        for body in (b"\xff", b"data: []\n\n"):
            with self.assertRaisesRegex(GenerationError, "格式无法识别"):
                openai_response_objects(body)

    @unittest.skipUnless(HAS_ASTRBOT, "Requires AstrBot")
    async def test_translation_always_restarts_from_the_configured_model(self):
        from astrbot_plugin_nai_series.translator import PromptTranslator

        self.set_json(chat("cat"))
        translator = PromptTranslator(
            {
                "translator_base_url": self.base_url,
                "translator_api_key": "test",
                "translator_model": "first",
                "translator_models": ["second"],
            }
        )
        await translator.translate("猫")
        await translator.translate("猫")
        self.model_status["first"] = 503
        await translator.translate("猫")
        await translator.translate("猫")
        self.model_status["first"] = 200
        await translator.translate("猫")
        self.assertEqual(
            [req[1]["model"] for req in self.requests],
            ["first", "first", "first", "second", "first", "second", "first"],
        )

        self.set_json(chat("ERROR: rejected"))
        before = len(self.requests)
        with self.assertRaisesRegex(ValueError, "翻译模型返回错误"):
            await translator.translate("猫")
        self.assertEqual([req[1]["model"] for req in self.requests[before:]], ["first"])
        self.assertEqual(translator.next_index, 0)

        self.set_json(chat("cat"))
        translator.next_index = 1
        self.model_status["second"] = 503
        before = len(self.requests)
        await translator.translate("猫")
        await translator.translate("猫")
        self.assertEqual(
            [req[1]["model"] for req in self.requests[before:]],
            ["second", "first", "second", "first"],
        )
        self.assertEqual(translator.next_index, 1)

    @unittest.skipUnless(HAS_ASTRBOT, "Requires AstrBot")
    async def test_vision_translation_includes_image_and_user_changes(self):
        from astrbot_plugin_nai_series.translator import PromptTranslator

        self.set_json(chat("POSITIVE: red hair, cat"))
        translator = PromptTranslator(
            {
                "translator_base_url": self.base_url,
                "translator_api_key": "test",
                "translator_model": "vision",
                "translator_system_prompt": "custom NAI rules",
            }
        )
        self.assertEqual(
            await translator.translate("帮我将角色改成红发", image=PNG), "POSITIVE: red hair, cat"
        )
        messages = self.requests[-1][1]["messages"]
        self.assertIn("custom NAI rules", messages[0]["content"])
        self.assertIn("Apply the user's requested changes", messages[0]["content"])
        self.assertEqual(messages[1]["content"][0]["text"], "帮我将角色改成红发")
        self.assertEqual(messages[1]["content"][1]["image_url"]["url"], URI)
        await translator.translate("change the character", image=PNG)
        await translator.translate("", image=PNG)
        self.assertEqual(len(self.requests), 3)
        self.assertEqual(
            self.requests[-1][1]["messages"][1]["content"][0]["text"],
            "Describe the reference image.",
        )
        self.set_json(chat("ERROR: rejected"))
        with self.assertRaisesRegex(ValueError, "未发起付费生图"):
            await translator.translate("cat", image=PNG)
        translator.enabled = False
        with self.assertRaisesRegex(ValueError, "需要启用"):
            await translator.translate("cat", image=PNG)
        translator.enabled = True
        with self.assertRaisesRegex(ValueError, "图片格式"):
            await translator.translate("cat", image=b"bad")

    @unittest.skipUnless(HAS_ASTRBOT, "Requires AstrBot")
    async def test_inline_role_translation_with_english_scene_and_optional_image(self):
        from astrbot_plugin_nai_series.translator import (
            CharacterCaption,
            PromptTranslator,
            split_translated_prompt,
        )

        translator = PromptTranslator(
            {
                "translator_base_url": self.base_url,
                "translator_api_key": "test",
                "translator_model_prompt": "custom rules",
            }
        )
        self.set_json(chat("POSITIVE: garden\nCHAR1: blue hair, white hat\nUNDESIRED: text"))
        for image in (None, PNG):
            reply = await translator.translate(
                "garden", image=image, characters=("蓝色长发戴着白色帽子的女仆",)
            )
            system, user = self.requests[-1][1]["messages"]
            self.assertIn("custom rules", system["content"])
            self.assertIn("exactly 1", system["content"])
            content = user["content"]
            if image:
                self.assertEqual(content[1]["image_url"]["url"], URI)
                content = content[0]["text"]
            self.assertEqual(content, "Scene: garden\nCHAR1: 蓝色长发戴着白色帽子的女仆")
            self.assertEqual(
                split_translated_prompt(reply, required_count=1),
                ("garden", "text", (CharacterCaption("blue hair, white hat"),)),
            )
            self.assertEqual(
                split_translated_prompt(reply, separate_characters=False),
                ("garden, blue hair, white hat", "text", ()),
            )
        self.assertEqual(len(self.requests), 2)

    @unittest.skipUnless(HAS_ASTRBOT, "Requires AstrBot")
    def test_character_fields_are_isolated_in_structured_and_flat_prompts(self):
        from astrbot_plugin_nai_series.translator import CharacterCaption, split_translated_prompt

        text = (
            "User: cafe\n**POSITIVE:** cafe\n**CHAR1_POS:** (0, 1)\n"
            "char1_neg： glasses\n**CHAR1:** blonde hair\nUNDESIRED: text"
        )
        for separator in ("\n", "\r\n", "\\\n", r"\n"):
            with self.subTest(separator=separator):
                reply = text.replace("\n", separator)
                self.assertEqual(
                    split_translated_prompt(reply),
                    ("cafe", "text", (CharacterCaption("blonde hair", "glasses", (0, 1)),)),
                )
                self.assertEqual(
                    split_translated_prompt(reply, separate_characters=False),
                    ("cafe, blonde hair", "text", ()),
                )

    @unittest.skipUnless(HAS_ASTRBOT, "Requires AstrBot")
    async def test_avatar_translation_sends_each_labeled_image_separately(self):
        from astrbot_plugin_nai_series.translator import PromptTranslator

        self.set_json(chat("POSITIVE: two characters\nCHAR1: red hair\nCHAR2: blue hair"))
        translator = PromptTranslator(
            {"translator_base_url": self.base_url, "translator_api_key": "test"}
        )
        await translator.translate("角色1 追赶 角色2", avatars=(PNG, PNG))
        system, user = self.requests[-1][1]["messages"]
        self.assertIn("visible appearance", system["content"])
        self.assertEqual(
            [part["type"] for part in user["content"]],
            ["text", "text", "image_url", "text", "image_url"],
        )
        self.assertEqual(user["content"][0]["text"], "角色1 追赶 角色2")
        self.assertIn("角色1 / CHAR1", user["content"][1]["text"])
        self.assertEqual(user["content"][2]["image_url"]["url"], URI)
        self.assertIn("角色2 / CHAR2", user["content"][3]["text"])
        self.assertEqual(user["content"][4]["image_url"]["url"], URI)

    @unittest.skipUnless(HAS_ASTRBOT, "Requires AstrBot")
    async def test_scene_reference_only_uses_scene_image_and_respects_user_text(self):
        from astrbot_plugin_nai_series.translator import PromptTranslator

        self.set_json(chat("POSITIVE: running, moonlit street"))
        translator = PromptTranslator(
            {
                "translator_base_url": self.base_url,
                "translator_api_key": "test",
                "translator_system_prompt": "custom NAI rules",
            }
        )
        result = await translator.translate(
            "保留奔跑动作，改成夜晚", image=PNG, scene_reference=True
        )
        self.assertEqual(result, "POSITIVE: running, moonlit street")
        system, user = self.requests[-1][1]["messages"]
        self.assertIn("custom NAI rules", system["content"])
        self.assertIn("setting, actions, pose, composition", system["content"])
        self.assertIn("do not copy or infer the primary subject's identity", system["content"])
        self.assertIn("Respect explicit user instructions", system["content"])
        self.assertEqual(user["content"][0]["text"], "保留奔跑动作，改成夜晚")
        self.assertEqual(len(user["content"]), 2)
        self.assertEqual(user["content"][1]["image_url"]["url"], URI)
        with self.assertRaisesRegex(ValueError, "场景参考"):
            await translator.translate("cat", scene_reference=True)
        with self.assertRaisesRegex(ValueError, "场景参考"):
            await translator.translate("cat", image=PNG, avatars=(PNG,), scene_reference=True)

    @unittest.skipUnless(HAS_ASTRBOT, "Requires AstrBot")
    async def test_selected_translator_does_not_change_global_current_model(self):
        from astrbot_plugin_nai_series.translator import PromptTranslator

        self.set_json(chat("cat"))
        translator = PromptTranslator(
            {
                "translator_base_url": self.base_url,
                "translator_api_key": "key",
                "translator_model": "first",
                "translator_models": ["second"],
            }
        )
        await translator.translate("猫", start_model="second")
        await translator.translate("猫")
        self.model_status["first"] = 503
        await translator.translate("猫", start_model="first")
        self.assertEqual(
            [req[1]["model"] for req in self.requests],
            ["second", "first", "first", "second"],
        )
        self.assertEqual(translator.next_index, 0)

    @unittest.skipUnless(HAS_ASTRBOT, "Requires AstrBot")
    async def test_translation_prompts_are_selected_for_each_attempt(self):
        from astrbot_plugin_nai_series.translator import PromptTranslator

        self.set_json(chat("cat"))
        translator = PromptTranslator(
            {
                "translator_base_url": self.base_url,
                "translator_api_key": "primary-key",
                "translator_model": "first",
                "translator_model_prompt": "first rules",
                "translator_models": [
                    {"model": "second", "system_prompt": "second rules"},
                    " legacy ",
                    {"model": "blank", "system_prompt": " \n "},
                ],
                "translator_system_prompt": "global rules",
                "translator_custom_prefix": "shared prefix",
                "translator_connections": [
                    {
                        "name": "remote",
                        "model": "first",
                        "base_url": self.base_url,
                        "api_key": "remote-key",
                        "system_prompt": " remote rules ",
                    },
                ],
            }
        )
        self.assertEqual(
            translator.migrated_models[1],
            {"__template_key": "model", "model": "legacy", "system_prompt": ""},
        )
        self.model_status.update({"first": 503, "second": 503, "legacy": 503})
        await translator.translate("雨夜", image=PNG, scene_reference=True)
        expected = [
            ("first", "first rules"),
            ("second", "second rules"),
            ("legacy", "global rules"),
            ("blank", "global rules"),
        ]
        self.assertEqual(
            [
                (data["model"], data["messages"][0]["content"].split("\n\n")[1])
                for _, data, _ in self.requests
            ],
            expected,
        )
        for _, data, _ in self.requests:
            system = data["messages"][0]["content"]
            self.assertTrue(system.startswith("shared prefix\n\n"))
            self.assertIn("SCENE REFERENCE", system)
        self.model_status["first"] = 200
        await translator.translate("猫", start_model="remote")
        _, data, headers = self.requests[-1]
        self.assertEqual(headers["Authorization"], "Bearer remote-key")
        self.assertEqual(data["model"], "first")
        self.assertEqual(data["messages"][0]["content"], "shared prefix\n\nremote rules")

    @unittest.skipUnless(HAS_ASTRBOT, "Requires AstrBot")
    async def test_translation_connection_fallback_uses_its_own_credentials(self):
        from astrbot_plugin_nai_series.translator import PromptTranslator

        self.set_json(chat("cat"))
        translator = PromptTranslator(
            {
                "translator_base_url": "http://127.0.0.1:1",
                "translator_api_key": "first-key",
                "translator_model": "first",
                "translator_connections": [
                    {
                        "name": "backup",
                        "base_url": self.base_url,
                        "api_key": "backup-key",
                        "model": "second",
                    }
                ],
            }
        )
        self.assertEqual(await translator.translate("猫"), "cat")
        self.assertEqual(self.requests[0][1]["model"], "second")
        self.assertEqual(self.requests[0][2]["Authorization"], "Bearer backup-key")

    @unittest.skipUnless(HAS_ASTRBOT, "Requires AstrBot")
    async def test_translator_stream_switch_and_content_array(self):
        from astrbot_plugin_nai_series.translator import PromptTranslator

        self.set_json(chat([{"type": "text", "text": "POSITIVE: cat"}, "\nUNDESIRED: bad"]))
        for stream in (None, False, True):
            config = {
                "translator_base_url": self.base_url + "/v1",
                "translator_api_key": "fake-credential",
            }
            if stream is not None:
                config["use_stream"] = stream
            translator = PromptTranslator(config)
            result = await translator.translate("一只猫")
            self.assertEqual("POSITIVE: cat\nUNDESIRED: bad", result)
            self.assertEqual(self.requests[-1][1]["stream"], stream is True)
        self.body = sse(
            {"choices": [{"index": 0, "delta": {"content": "POSITIVE: cat"}}]},
            {"choices": [{"index": 0, "delta": {"content": "\nUNDESIRED: bad"}}]},
        ).encode()
        self.content_type = "text/event-stream"
        translator = PromptTranslator(
            {
                "translator_base_url": self.base_url + "/v1",
                "translator_api_key": "fake-credential",
                "use_stream": False,
            }
        )
        for stream in (False, True):
            translator.use_stream = stream
            self.assertEqual("POSITIVE: cat\nUNDESIRED: bad", await translator.translate("一只猫"))

    @unittest.skipUnless(HAS_ASTRBOT, "Requires AstrBot")
    async def test_translator_errors_are_safe_and_distinct(self):
        from astrbot_plugin_nai_series.translator import PromptTranslator

        translator = PromptTranslator(
            {
                "translator_base_url": self.base_url,
                "translator_api_key": "fake-credential",
            }
        )
        self.status = 503
        self.set_json({"error": {"message": "do-not-log-fake-credential"}})
        with patch("astrbot_plugin_nai_series.translator.logger.warning") as log:
            with self.assertRaisesRegex(ValueError, "翻译接口 HTTP 503") as context:
                await translator.translate("猫")
            self.assertNotIn("fake-credential", str(log.call_args))
            self.assertNotIn("do-not-log", str(log.call_args))
        self.assertNotIn("fake-credential", str(context.exception))
        self.status = 200
        cases = [
            ({"choices": []}, "没有文本"),
            ({"choices": [{}]}, "没有文本"),
            ({"choices": [123]}, "格式无法识别"),
            ({"choices": [{"message": "bad"}]}, "格式无法识别"),
            (
                {"choices": [{"message": {"content": "cat"}, "finish_reason": "length"}]},
                "未完整返回",
            ),
            ({"error": {"message": "fake-credential"}}, "上游错误"),
            ({"choices": [{"message": {"content": "  ERROR: rejected"}}]}, "翻译模型返回错误"),
            ({"choices": [{"message": {"content": "error: rejected"}}]}, "翻译模型返回错误"),
            (chat("```text\nERROR: rejected\n```"), "翻译模型返回错误"),
        ]
        for response, message in cases:
            self.set_json(response)
            with self.assertRaisesRegex(ValueError, message) as context:
                await translator.translate("猫")
            self.assertNotIn("fake-credential", str(context.exception))
            self.assertIn("未发起付费生图", str(context.exception))
        for error, message in (
            (asyncio.TimeoutError(), "翻译请求超时"),
            (ClientConnectionError(), "翻译网络请求失败"),
        ):
            with patch("aiohttp.ClientSession.post", side_effect=error):
                with self.assertRaisesRegex(ValueError, message):
                    await translator.translate("猫")
        self.body = b"<html>do-not-log-fake-credential</html>"
        with self.assertRaisesRegex(ValueError, "格式无法识别") as context:
            await translator.translate("猫")
        self.assertNotIn("fake-credential", str(context.exception))


@unittest.skipUnless(HAS_ASTRBOT, "Requires AstrBot")
class ErrorDeliveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_background_reason_reaches_notifications_and_task_status(self):
        from test_behavior import Event, PluginTests

        await PluginTests.asyncSetUp(self)
        try:
            self.plugin.router.generate.side_effect = GenerationError("图片接口返回里没有图片")
            event = Event()
            self.plugin._submit(event, "nai-diffusion-5-full", "cat")
            await PluginTests.finish(self)
            job = self.plugin.store.jobs()[0]
            self.assertEqual(job["generation_error"], "图片接口返回里没有图片")
            text = " ".join(
                item.text
                for call in self.plugin.context.send_message.call_args_list
                for item in call.args[1].chain
                if hasattr(item, "text")
            )
            self.assertIn("返回里没有图片", text)
            status = [item async for item in self.plugin.cmd_tasks(event)]
            self.assertIn("返回里没有图片", str(status))
            self.plugin.translator.translate = AsyncMock(
                side_effect=ValueError("翻译接口 HTTP 503")
            )
            self.plugin._submit(event, "nai-diffusion-5-full", "猫")
            await PluginTests.finish(self)
            self.assertIn("翻译接口 HTTP 503", self.plugin.store.jobs()[0]["generation_error"])
            self.assertEqual(self.plugin.router.generate.await_count, 1)
        finally:
            await PluginTests.asyncTearDown(self)
