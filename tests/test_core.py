import base64
import io
import json
import sys
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from aiohttp import web
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from astrbot_plugin_nai_series.models import (
    GenerationRequest,
    find_preset,
    model_family,
    normalize_model,
    parse_presets,
    reference_strength_max,
    reference_types,
)
from astrbot_plugin_nai_series.providers import (
    GenerationError,
    OfficialNovelAIProvider,
    OpenAIImagesProvider,
    ProviderRouter,
)

_buffer = io.BytesIO()
Image.new("RGB", (64, 64), "orange").save(_buffer, format="PNG")
PNG = _buffer.getvalue()


class CoreTests(unittest.IsolatedAsyncioTestCase):
    def test_character_prompt_validation_and_json_round_trip(self):
        from dataclasses import asdict

        request = GenerationRequest("nai5", "scene", "bad", character_prompts=[" girl ", "boy"])
        self.assertEqual(request.character_prompts, ("girl", "boy"))
        restored = GenerationRequest(**json.loads(json.dumps(asdict(request))))
        self.assertEqual(restored.character_prompts, ("girl", "boy"))
        self.assertFalse(restored.has_character_options)
        for params in (
            {"character_positions": [(1, 0)]},
            {"character_positions": [None, (False, 0)]},
            {"character_positions": [(0, float("nan")), None]},
            {"character_positions": [(0, 2), None]},
            {"character_negative_prompts": ["wrong count"]},
            {"character_negative_prompts": [False, ""]},
            {"character_negative_prompts": ["x" * 2001, ""]},
        ):
            with self.subTest(field=next(iter(params))), self.assertRaises(ValueError):
                GenerationRequest("nai5", "scene", "", character_prompts=("girl", "boy"), **params)
        for invalid in ("girl", [""], ["   "], [5], ["a"] * 23, ["a" * 2001]):
            with self.subTest(invalid_type=type(invalid).__name__):
                with self.assertRaises(ValueError):
                    GenerationRequest("nai5", "scene", "", character_prompts=invalid)
        for model, limit in (
            ("nai4-curated", 6),
            ("nai5-curated", 22),
            ("nai-diffusion-5-full-cr", 22),
        ):
            with self.subTest(model=model):
                GenerationRequest(model, "scene", "", character_prompts=["a"] * limit)
                with self.assertRaisesRegex(ValueError, f"最多支持 {limit}"):
                    GenerationRequest(model, "scene", "", character_prompts=["a"] * (limit + 1))
        for model in ("custom", "nai-diffusion-3"):
            with self.assertRaisesRegex(ValueError, "NAI"):
                GenerationRequest(model, "scene", "", character_prompts=("girl",))
        with self.assertRaisesRegex(ValueError, "文生图"):
            GenerationRequest(
                "nai5", "scene", "", action="img2img", image="image", character_prompts=("girl",)
            )

    async def test_character_prompts_native_and_openai_requests(self):
        prompts = ("red hair, smiling", "blue hair, reading")
        for model in ("nai-diffusion-4-5-full", "nai-diffusion-5-full"):
            with self.subTest(model=model):
                native = OfficialNovelAIProvider("native", f"http://127.0.0.1:{self.port}", "test")
                await native.generate(
                    GenerationRequest(
                        model, "two people", "bad", character_prompts=prompts, request_mode="openai"
                    )
                )
                params = self.requests[-1][1]["parameters"]
                self.assertEqual(
                    params["params_version"], 4 if model.startswith("nai-diffusion-5-") else 3
                )
                self.assertEqual(params["v4_prompt"]["caption"]["base_caption"], "two people")
                self.assertEqual(
                    params["v4_prompt"]["caption"]["char_captions"],
                    [{"char_caption": item, "centers": [{"x": 0.5, "y": 0.5}]} for item in prompts],
                )
                self.assertTrue(params["v4_prompt"]["use_order"])
                self.assertEqual(
                    params["v4_negative_prompt"]["caption"]["char_captions"],
                    [{"char_caption": "", "centers": [{"x": 0.5, "y": 0.5}]}] * 2,
                )
                self.assertFalse(any(key.startswith("director_reference_") for key in params))
                relay = OpenAIImagesProvider("relay", f"http://127.0.0.1:{self.port}", "test")
                native_relay = OfficialNovelAIProvider(
                    "relay", f"http://127.0.0.1:{self.port}/relay/v1", "test"
                )
                await relay.generate(
                    GenerationRequest(
                        model, "two people", "bad", character_prompts=prompts, request_mode="openai"
                    )
                )
                path, payload = self.requests[-1]
                self.assertEqual(path, "/v1/images/generations")
                self.assertEqual(
                    payload["prompt"],
                    "two people\n\nCharacter 1: red hair, smiling\nCharacter 2: blue hair, reading",
                )
                self.assertEqual(payload["negative_prompt"], "bad")
                self.assertFalse(any(key.startswith("director_reference_") for key in payload))
                await native_relay.generate(
                    GenerationRequest(
                        model, "two people", "bad", character_prompts=prompts, request_mode="native"
                    )
                )
                path, payload = self.requests[-1]
                self.assertEqual(path, "/relay/v1/ai/generate-image")
                self.assertEqual(
                    [
                        item["char_caption"]
                        for item in payload["parameters"]["v4_prompt"]["caption"]["char_captions"]
                    ],
                    list(prompts),
                )

    def test_reference_capabilities_and_validation(self):
        for model in ("nai4", "nai-diffusion-4-5-curated"):
            self.assertEqual(reference_strength_max(model), 1.0)
            self.assertEqual(set(reference_types(model)), {"character", "style", "character&style"})
            GenerationRequest(
                model,
                "cat",
                "",
                precise_reference_type="style",
                precise_reference_strength=1.0,
                precise_reference_image="image",
                request_mode="native",
            )
            with self.assertRaisesRegex(ValueError, "0–1"):
                GenerationRequest(
                    model,
                    "cat",
                    "",
                    precise_reference_type="style",
                    precise_reference_strength=1.1,
                    precise_reference_image="image",
                )
            with self.assertRaisesRegex(ValueError, "仅支持 NAI 5"):
                GenerationRequest(
                    model,
                    "cat",
                    "",
                    precise_reference_type="costume",
                    precise_reference_image="image",
                )
        for model in ("nai5", "nai-diffusion-5-curated"):
            self.assertEqual(reference_strength_max(model), 5.0)
            self.assertIn("costume", reference_types(model))
        self.assertEqual(reference_types("custom"), ())
        with self.assertRaisesRegex(ValueError, "原生"):
            GenerationRequest(
                "nai5",
                "cat",
                "",
                precise_reference_type="style",
                precise_reference_image="image",
                request_mode="openai",
            )
        with self.assertRaisesRegex(ValueError, "协议"):
            GenerationRequest("nai5", "cat", "", request_mode="bad")

    async def test_each_site_applies_its_own_protocol_and_credentials(self):
        base = f"http://127.0.0.1:{self.port}/relay"
        router = ProviderRouter(
            {
                "image_endpoints": [
                    {
                        "id": "native-relay",
                        "base_url": base,
                        "api_key": "native-key",
                        "request_mode": "native",
                        "supports_precise_reference": True,
                    },
                    {
                        "id": "openai-relay",
                        "base_url": base + "/v1",
                        "api_key": "openai-key",
                        "request_mode": "openai",
                    },
                ],
                "use_stream": True,
            }
        )
        cases = (
            (
                GenerationRequest("nai-diffusion-5-full", "cat", "", request_mode="openai"),
                "native-relay",
                4,
            ),
            (
                GenerationRequest("nai-diffusion-4-5-full", "cat", ""),
                "native-relay",
                3,
            ),
            (
                GenerationRequest(
                    "nai-diffusion-5-full",
                    "cat",
                    "",
                    action="img2img",
                    image=base64.b64encode(PNG).decode(),
                ),
                "native-relay",
                4,
            ),
            (
                GenerationRequest("nai-diffusion-5-full", "cat", "", request_mode="native"),
                "openai-relay",
                None,
            ),
            (
                GenerationRequest(
                    "nai-diffusion-4-5-full",
                    "cat",
                    "",
                    precise_reference_type="style",
                    precise_reference_image=base64.b64encode(PNG).decode(),
                ),
                "native-relay",
                3,
            ),
        )
        for request, site_id, version in cases:
            with self.subTest(site=site_id, version=version, action=request.action):
                images, actual_id = await router.generate(request, site_id=site_id)
                self.assertEqual((images[0].data, actual_id), (PNG, site_id))
                path, payload = self.requests[-1]
                if version:
                    self.assertEqual(path, "/relay/v1/ai/generate-image")
                    self.assertEqual(self.native_auth[-1], "Bearer native-key")
                    self.assertEqual(payload["parameters"]["params_version"], version)
                    self.assertNotIn("stream", payload)
                else:
                    self.assertEqual(path, "/relay/v1/images/generations")
                    self.assertEqual(self.openai_auth[-1], "Bearer openai-key")
                    self.assertTrue(payload["stream"])

        self.native_status = 401
        ordinary = GenerationRequest("nai-diffusion-5-full", "cat", "")
        attempted = len(self.requests)
        with self.assertRaises(GenerationError) as rejection:
            await router.generate(ordinary, site_id="native-relay")
        self.assertEqual(rejection.exception.status, 401)
        self.assertEqual(
            [path for path, _ in self.requests[attempted:]], ["/relay/v1/ai/generate-image"]
        )
        self.assertEqual(router.next_index, 0)
        attempted = len(self.requests)
        _, actual_id = await router.generate(ordinary)
        self.assertEqual(actual_id, "openai-relay")
        self.assertEqual(
            [path for path, _ in self.requests[attempted:]],
            ["/relay/v1/ai/generate-image", "/relay/v1/images/generations"],
        )

    async def test_site_model_override_preserves_the_wire_model_id(self):
        original = "nai-diffusion-5-full"
        ordinary = GenerationRequest(original, "cat", "")
        character = GenerationRequest(
            original, "cat", "", precise_reference_type="character", precise_reference_image="image"
        )
        cr = "nai-diffusion-5-full-cr"
        for mode, override, reference_model, request, expected in (
            ("openai", " Vendor/Model-A ", cr, ordinary, "Vendor/Model-A"),
            ("openai", "  ", cr, ordinary, original),
            ("native", "nai5", cr, ordinary, "nai5"),
            ("native", "", cr, ordinary, original),
            ("native", "custom-standard", f" {cr} ", character, cr),
            ("native", f" {cr} ", "  ", character, cr),
            ("native", "", "", character, original),
        ):
            with self.subTest(mode=mode, override=override, reference_model=reference_model):
                router = ProviderRouter(
                    {
                        "image_endpoints": [
                            {
                                "id": "site",
                                "base_url": f"http://127.0.0.1:{self.port}/relay",
                                "api_key": "test",
                                "request_mode": mode,
                                "supports_precise_reference": True,
                                "model": override,
                                "precise_reference_model": reference_model,
                            }
                        ]
                    }
                )
                await router.generate(request, site_id="site")
                path, payload = self.requests[-1]
                self.assertEqual(payload["model"], expected)
                self.assertEqual(request.model, original)
                if request.precise_reference_type:
                    self.assertEqual(path, "/relay/v1/ai/generate-image")
                    params = payload["parameters"]
                    ref = params["director_reference_descriptions"][0]
                    self.assertEqual(ref["caption"]["base_caption"], "character")
                    self.assertEqual(params["director_reference_images"], ["image"])

    async def test_precise_site_uses_compatible_model_and_reference_geometry(self):
        router = ProviderRouter(
            {
                "image_endpoints": [
                    {
                        "id": name,
                        "base_url": f"http://127.0.0.1:{self.port}/relay",
                        "api_key": name,
                        "request_mode": "native",
                        "supports_precise_reference": True,
                        **overrides,
                    }
                    for name, overrides in (
                        (
                            "legacy",
                            {
                                "model": "nai-diffusion-5-full",
                                "precise_reference_model": "nai-diffusion-4-5-full",
                            },
                        ),
                        ("default", {}),
                    )
                ]
            }
        )
        request = GenerationRequest(
            "nai-diffusion-5-full",
            "cat",
            "",
            precise_reference_type="costume",
            precise_reference_image="image",
        )
        with self.assertRaises(GenerationError):
            await router.generate(request, site_id="legacy")
        self.assertEqual(self.requests, [])
        images, selected = await router.generate(request)
        self.assertEqual((images[0].data, selected), (PNG, "default"))
        self.assertEqual(self.native_auth, ["Bearer default"])
        self.assertEqual(self.requests[0][1]["model"], request.model)

        reference = base64.b64encode(PNG).decode("ascii")
        character = GenerationRequest(
            request.model,
            "cat",
            "",
            precise_reference_type="character",
            precise_reference_image=reference,
        )
        await router.generate(character, site_id="legacy")
        path, payload = self.requests[-1]
        self.assertEqual(path, "/relay/v1/ai/generate-image")
        self.assertEqual(payload["model"], "nai-diffusion-4-5-full")
        sent_image = base64.b64decode(payload["parameters"]["director_reference_images"][0])
        with Image.open(io.BytesIO(sent_image)) as image:
            self.assertEqual(image.size, (1472, 1472))
        self.assertEqual(character.precise_reference_image, reference)

    def test_precise_reference_model_geometry(self):
        from astrbot_plugin_nai_series.references import normalize_image

        for size, expected in (
            ((160, 100), (1536, 1024)),
            ((100, 100), (1472, 1472)),
            ((100, 160), (1024, 1536)),
        ):
            source = io.BytesIO()
            Image.new("RGBA", size, (255, 0, 0, 128)).save(source, format="PNG")
            data = normalize_image(source.getvalue(), precise=True, reference_model="nai4")
            with Image.open(io.BytesIO(data)) as image:
                self.assertEqual(image.size, expected)
                self.assertEqual(image.mode, "RGB")
                self.assertEqual(image.getpixel((expected[0] // 2, expected[1] // 2)), (128, 0, 0))
        data = normalize_image(PNG, precise=True)
        with Image.open(io.BytesIO(data)) as image:
            self.assertEqual(image.size, (1024, 1024))

    async def test_native_site_accepts_full_generation_url(self):
        router = ProviderRouter(
            {
                "image_endpoints": [
                    {
                        "id": "root-native",
                        "base_url": f"http://127.0.0.1:{self.port}/ai/generate-image",
                        "api_key": "test",
                        "request_mode": "native",
                    }
                ]
            }
        )
        request = GenerationRequest("nai-diffusion-5-full", "cat", "")
        images, site_id = await router.generate(request, site_id="root-native")
        self.assertEqual((images[0].data, site_id), (PNG, "root-native"))
        path, payload = self.requests[-1]
        self.assertEqual(path, "/ai/generate-image")
        self.assertEqual(payload["parameters"]["params_version"], 4)

    def test_official_json_and_final_sse(self):
        provider = OfficialNovelAIProvider("native", "https://image.novelai.net", "test")
        encoded = base64.b64encode(PNG).decode()
        native = json.dumps({"images": [{"image": encoded, "index": 0, "seed": 12}]}).encode()
        self.assertEqual(provider._parse_json_image(native)[0].data, PNG)
        self.assertEqual(
            provider._parse_json_image(json.dumps({"image": encoded}).encode())[0].data, PNG
        )
        stream = (
            "data: "
            + json.dumps({"image": encoded, "final": False})
            + "\n\ndata: "
            + json.dumps({"image": encoded, "final": True})
            + "\n\ndata: [DONE]\n"
        )
        self.assertEqual(len(provider._parse_sse_images(stream.encode())), 1)

    async def asyncSetUp(self):
        self.requests = []
        self.native_auth = []
        self.openai_auth = []
        self.native_status = 200

        async def images(request):
            self.requests.append((request.path, await request.json()))
            self.openai_auth.append(request.headers.get("Authorization"))
            return web.json_response({"data": [{"b64_json": base64.b64encode(PNG).decode()}]})

        async def official(request):
            self.requests.append((request.path, await request.json()))
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w") as archive:
                archive.writestr("image_0.png", PNG)
            return web.Response(body=buffer.getvalue(), status=201, content_type="application/zip")

        async def native_relay(request):
            self.requests.append((request.path, await request.json()))
            self.native_auth.append(request.headers.get("Authorization"))
            if self.native_status == 201:
                return web.Response(body=PNG, status=201, content_type="image/png")
            return web.json_response(
                {"images": [{"image": base64.b64encode(PNG).decode()}]},
                status=self.native_status,
            )

        app = web.Application()
        app.router.add_post("/v1/images/generations", images)
        app.router.add_post("/ai/generate-image", official)
        app.router.add_post("/relay/v1/ai/generate-image", native_relay)
        app.router.add_post("/relay/v1/images/generations", images)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]

    async def asyncTearDown(self):
        await self.runner.cleanup()

    def test_aliases_and_model_specific_presets(self):
        self.assertEqual(model_family("nai4"), "nai4")
        self.assertEqual(model_family("nai-diffusion-4-5-curated"), "nai4")
        self.assertEqual(model_family("nai-diffusion-5-full"), "nai5")
        self.assertEqual(normalize_model("nai5"), "nai-diffusion-5-full")
        self.assertEqual(normalize_model("nai4"), "nai-diffusion-4-5-full")
        presets = parse_presets(
            json.dumps(
                [
                    {
                        "name": "4风格",
                        "model": "nai4",
                        "artist_prompt": "style4",
                        "negative_prompt": "bad4",
                    },
                    {
                        "name": "5风格",
                        "model": "nai5",
                        "artist_prompt": "style5",
                        "negative_prompt": "bad5",
                    },
                ],
                ensure_ascii=False,
            )
        )
        self.assertEqual(find_preset(presets, "4风格", "nai4").negative_prompt, "bad4")
        self.assertIsNone(find_preset(presets, "5风格", "nai4"))

    async def test_openai_images_payload_does_not_send_seed(self):
        provider = OpenAIImagesProvider("test", f"http://127.0.0.1:{self.port}/v1", "secret")
        request = GenerationRequest("nai-diffusion-5-full", "style5, apple", "bad5", steps=28)
        images = await provider.generate(request)
        self.assertEqual(images[0].data, PNG)
        path, payload = self.requests[0]
        self.assertEqual(path, "/v1/images/generations")
        self.assertEqual(payload["model"], "nai-diffusion-5-full")
        self.assertNotIn("seed", payload)
        self.assertNotIn("sm", payload)
        self.assertNotIn("sm_dyn", payload)
        self.assertEqual(payload["negative_prompt"], "bad5")

    async def test_sampling_parameters_reach_both_image_apis(self):
        base_url = f"http://127.0.0.1:{self.port}"
        expected = {
            "steps": 17,
            "scale": 6.5,
            "cfg_rescale": 0.35,
            "sampler": "k_euler",
            "noise_schedule": "native",
            "seed": 0,
            "sm": True,
            "sm_dyn": True,
        }
        for provider in (OpenAIImagesProvider, OfficialNovelAIProvider):
            with self.subTest(provider=provider.__name__):
                site = provider("test", base_url, "secret")
                await site.generate(GenerationRequest("nai5", "cat", "", **expected))
                body = self.requests[-1][1]
                params = body.get("parameters", body)
                self.assertEqual({k: params[k] for k in expected}, expected)

                await site.generate(
                    GenerationRequest(
                        "nai5",
                        "cat",
                        "",
                        action="img2img",
                        image=base64.b64encode(PNG).decode(),
                        **expected,
                    )
                )
                body = self.requests[-1][1]
                params = body.get("parameters", body)
                self.assertEqual(params["seed"], 0)
                self.assertFalse(params.get("sm"))
                self.assertFalse(params.get("sm_dyn"))

    async def test_official_zip_payload(self):
        provider = OfficialNovelAIProvider("official", f"http://127.0.0.1:{self.port}", "secret")
        images = await provider.generate(
            GenerationRequest("nai-diffusion-4-5-full", "apple", "bad")
        )
        self.assertEqual(images[0].data, PNG)
        self.assertEqual(self.requests[0][0], "/ai/generate-image")
        self.assertEqual(self.requests[0][1]["parameters"]["negative_prompt"], "bad")
        self.assertIn(self.requests[0][1]["parameters"]["seed"], range(2**32))
        self.assertEqual(self.requests[0][1]["model"], "nai-diffusion-4-5-full")

    async def test_precise_reference_payloads_and_relay_opt_in(self):
        image = base64.b64encode(PNG).decode()
        request = GenerationRequest(
            "nai-diffusion-5-full",
            "cat",
            "bad",
            precise_reference_type="character&style",
            precise_reference_strength=3.5,
            precise_reference_image=image,
        )
        expected = {
            "director_reference_descriptions": [
                {
                    "caption": {"base_caption": "character&style", "char_captions": []},
                    "legacy_uc": False,
                }
            ],
            "director_reference_images": [image],
            "director_reference_strength_values": [3.5],
            "director_reference_secondary_strength_values": [0.0],
            "director_reference_information_extracted": [1.0],
        }
        official = OfficialNovelAIProvider("official", f"http://127.0.0.1:{self.port}", "secret")
        await official.generate(request)
        payload = self.requests[-1][1]
        self.assertEqual(payload["action"], "generate")
        for key, value in expected.items():
            self.assertEqual(payload["parameters"][key], value)
        self.assertFalse(any("fidelity" in key.lower() for key in payload["parameters"]))
        relay = OpenAIImagesProvider("relay", f"http://127.0.0.1:{self.port}", "secret")
        count = len(self.requests)
        with self.assertRaisesRegex(GenerationError, "未启用"):
            await relay.generate(request)
        self.assertEqual(len(self.requests), count)

    async def test_precise_routing_restarts_from_first_supported_site(self):
        request = GenerationRequest(
            "nai-diffusion-5-full",
            "cat",
            "",
            precise_reference_type="style",
            precise_reference_image=base64.b64encode(PNG).decode(),
        )
        ordinary = GenerationRequest("nai-diffusion-5-full", "cat", "")
        unsupported = SimpleNamespace(
            name="primary",
            request_mode="openai",
            supports_precise_reference=False,
            generate=AsyncMock(return_value=["a"]),
        )
        first = SimpleNamespace(
            name="secondary",
            request_mode="native",
            supports_precise_reference=True,
            generate=AsyncMock(return_value=["b"]),
        )
        second = SimpleNamespace(
            name="third",
            request_mode="native",
            supports_precise_reference=True,
            generate=AsyncMock(return_value=["c"]),
        )
        router = ProviderRouter({})
        router.providers = [unsupported, first, second]
        self.assertEqual(router.precise_reference_routes, ["secondary", "third"])
        self.assertEqual((await router.generate(request))[1], "secondary")
        self.assertEqual((await router.generate(request))[1], "secondary")
        self.assertEqual((await router.generate(ordinary))[1], "primary")
        self.assertEqual((await router.generate(request, start_route="primary"))[1], "secondary")
        with self.assertRaisesRegex(GenerationError, "不支持精准参考"):
            await router.generate(request, site_id="primary")
        self.assertEqual(unsupported.generate.await_count, 1)
        first.generate.side_effect = GenerationError("unavailable", status=401)
        self.assertEqual((await router.generate(request))[1], "third")
        first.generate.side_effect = None
        self.assertEqual((await router.generate(request))[1], "secondary")
        self.assertEqual((await router.generate(ordinary))[1], "primary")
        first.generate.side_effect = GenerationError("unavailable", status=401)
        self.assertEqual((await router.generate(request, start_route="secondary"))[1], "third")
        with self.assertRaises(GenerationError):
            await router.generate(request, site_id="secondary")
        first.generate.side_effect = None
        self.assertEqual((await router.generate(request))[1], "secondary")
        second.generate.reset_mock()
        first.generate.side_effect = GenerationError("uncertain timeout")
        with self.assertRaises(GenerationError):
            await router.generate(request, start_route="secondary")
        second.generate.assert_not_awaited()

    async def test_image_routing_restarts_and_fails_over_only_on_definite_rejection(self):
        request = GenerationRequest("nai-diffusion-5-full", "cat", "")
        for status in (401, 403, 404):
            with self.subTest(status=status):
                first = SimpleNamespace(
                    name="primary",
                    request_mode="openai",
                    supports_precise_reference=False,
                    generate=AsyncMock(return_value=["first"]),
                )
                second = SimpleNamespace(
                    name="secondary",
                    request_mode="native",
                    supports_precise_reference=True,
                    generate=AsyncMock(return_value=["second"]),
                )
                router = ProviderRouter({})
                router.providers = [first, second]
                self.assertEqual((await router.generate(request))[1], "primary")
                self.assertEqual((await router.generate(request))[1], "primary")
                second.generate.assert_not_awaited()
                first.generate.side_effect = GenerationError("definitely rejected", status=status)
                self.assertEqual((await router.generate(request))[1], "secondary")
                first.generate.side_effect = None
                self.assertEqual((await router.generate(request))[1], "primary")
                self.assertEqual(first.generate.await_count, 4)
                self.assertEqual(second.generate.await_count, 1)

        for status in (None, 500, 502, 503):
            with self.subTest(uncertain=status):
                first = SimpleNamespace(
                    name="primary",
                    request_mode="openai",
                    supports_precise_reference=False,
                    generate=AsyncMock(side_effect=GenerationError("uncertain", status=status)),
                )
                second = SimpleNamespace(
                    name="secondary",
                    request_mode="native",
                    supports_precise_reference=True,
                    generate=AsyncMock(return_value=["second"]),
                )
                router = ProviderRouter({})
                router.providers = [first, second]
                with self.assertRaises(GenerationError):
                    await router.generate(request)
                second.generate.assert_not_awaited()
                first.generate.side_effect = None
                first.generate.return_value = ["first"]
                self.assertEqual((await router.generate(request))[1], "primary")

    async def test_explicit_site_and_legacy_route_do_not_change_automatic_site(self):
        request = GenerationRequest("nai-diffusion-5-full", "cat", "")
        first = SimpleNamespace(
            name="primary",
            request_mode="openai",
            supports_precise_reference=False,
            generate=AsyncMock(return_value=["first"]),
        )
        second = SimpleNamespace(
            name="secondary",
            request_mode="native",
            supports_precise_reference=True,
            generate=AsyncMock(return_value=["second"]),
        )
        third = SimpleNamespace(
            name="third",
            request_mode="native",
            supports_precise_reference=True,
            generate=AsyncMock(return_value=["third"]),
        )
        router = ProviderRouter({})
        router.providers = [first, second, third]
        self.assertEqual((await router.generate(request))[1], "primary")
        self.assertEqual((await router.generate(request, site_id="secondary"))[1], "secondary")
        self.assertEqual((await router.generate(request))[1], "primary")
        first.generate.reset_mock()
        second.generate.side_effect = GenerationError("rejected", status=403)
        with self.assertRaises(GenerationError):
            await router.generate(request, site_id="secondary")
        first.generate.assert_not_awaited()
        third.generate.assert_not_awaited()
        self.assertEqual((await router.generate(request))[1], "primary")
        self.assertEqual((await router.generate(request, start_route="secondary"))[1], "third")
        self.assertEqual((await router.generate(request))[1], "primary")
        second.generate.side_effect = None
        second.generate.return_value = ["second"]
        self.assertEqual((await router.generate(request, start_route="secondary"))[1], "secondary")
        self.assertEqual((await router.generate(request))[1], "primary")
        router.next_index = 1
        second.generate.side_effect = GenerationError("rejected", status=403)
        self.assertEqual((await router.generate(request))[1], "third")
        second.generate.side_effect = None
        self.assertEqual((await router.generate(request))[1], "secondary")

    async def test_native_relay_uses_original_nai_payload_with_precise_reference(self):
        encoded = base64.b64encode(PNG).decode()
        request = GenerationRequest(
            "nai-diffusion-5-full",
            "cat in a maid outfit",
            "blurry",
            precise_reference_type="costume",
            precise_reference_image=encoded,
        )
        base = f"http://127.0.0.1:{self.port}/relay"
        for url in (base, base + "/v1/"):
            with self.subTest(url=url):
                router = ProviderRouter(
                    {
                        "image_endpoints": [
                            {
                                "id": "primary",
                                "base_url": url,
                                "api_key": "mock-key",
                                "request_mode": "native",
                                "supports_precise_reference": True,
                            }
                        ],
                        "use_stream": True,
                    }
                )
                images, route = await router.generate(request)
                self.assertEqual((images[0].data, route), (PNG, "primary"))
                path, payload = self.requests[-1]
                self.assertEqual(path, "/relay/v1/ai/generate-image")
                self.assertEqual(self.native_auth[-1], "Bearer mock-key")
                self.assertEqual(set(payload), {"input", "model", "action", "parameters"})
                self.assertEqual(payload["action"], "generate")
                self.assertEqual(payload["model"], request.model)
                self.assertEqual(payload["input"], request.prompt)
                params = payload["parameters"]
                self.assertEqual(params["negative_prompt"], request.negative_prompt)
                self.assertEqual(params["params_version"], 4)
                self.assertEqual(params["image_format"], "png")
                self.assertEqual(params["director_reference_images"], [encoded])
                self.assertEqual(
                    params["director_reference_descriptions"],
                    [
                        {
                            "caption": {"base_caption": "costume", "char_captions": []},
                            "legacy_uc": False,
                        }
                    ],
                )
                self.assertEqual(params["director_reference_strength_values"], [1.0])
                self.assertEqual(params["director_reference_secondary_strength_values"], [0.0])
                self.assertEqual(params["director_reference_information_extracted"], [1.0])
                await router.generate(GenerationRequest(request.model, "cat", ""))
                path, payload = self.requests[-1]
                self.assertEqual(path, "/relay/v1/ai/generate-image")
                self.assertNotIn("stream", payload)
                self.assertNotIn("director_reference_images", payload["parameters"])

        self.native_status = 201
        images, route = await router.generate(request)
        self.assertEqual((images[0].data, images[0].mime, route), (PNG, "image/png", "primary"))

        self.native_status = 502
        before = len(self.requests)
        with self.assertRaises(GenerationError):
            await router.generate(request)
        self.assertEqual(
            [path for path, _ in self.requests[before:]], ["/relay/v1/ai/generate-image"]
        )

    async def test_precise_route_configuration_and_missing_image(self):
        router = ProviderRouter(
            {
                "primary_base_url": "https://relay.example/v1",
                "primary_api_key": "test",
                "primary_precise_reference": True,
                "request_mode": "native",
                "secondary_base_url": "https://relay2.example/v1",
                "secondary_api_key": "test",
                "third_base_url": "https://image.novelai.net",
                "third_api_key": "test",
            }
        )
        self.assertEqual(router.precise_reference_routes, ["primary", "third"])
        request = GenerationRequest(
            "nai-diffusion-5-full",
            "cat",
            "",
            precise_reference_type="character",
            precise_reference_id="a" * 64,
        )
        for provider in (router.providers[0], router.providers[2]):
            with self.assertRaisesRegex(GenerationError, "参考图不可用"):
                await provider.generate(request)


if __name__ == "__main__":
    unittest.main()
