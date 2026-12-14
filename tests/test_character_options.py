"""Verify translated character options through local chat and image HTTP endpoints."""

import unittest

import test_behavior as behavior
import test_core
import test_nonstream

SCENE = "咖啡店卡座里，左边金发女生和中间黑发男生牵着手微笑，右边戴眼镜的绿发女生举着咖啡杯调侃地看着他们"
BASE = "2girls, 1boy, cafe, booth seating, wooden table, coffee cups, warm indoor lighting, medium shot, very aesthetic, masterpiece"
NEGATIVE = "lowres, worst quality, bad quality, very displeasing, artistic error, jpeg artifacts, bad anatomy, bad hands, watermark"
CHARACTERS = (
    (
        "girl, blonde hair, sitting, mutual#holding hands, smiling",
        "black hair, green hair, glasses",
        0.25,
    ),
    (
        "boy, black hair, sitting, mutual#holding hands, smiling",
        "blonde hair, green hair, glasses",
        0.5,
    ),
    (
        "girl, green hair, glasses, sitting, holding cup, coffee cup, teasing smile, source#looking at another",
        "blonde hair, black hair",
        0.75,
    ),
)


@unittest.skipIf(behavior.NaiSeriesPlugin is None, "Requires AstrBot")
class CharacterOptionTests(unittest.IsolatedAsyncioTestCase):
    finish = behavior.PluginTests.finish

    async def asyncSetUp(self):
        await behavior.PluginTests.asyncSetUp(self)
        self.addAsyncCleanup(behavior.PluginTests.asyncTearDown, self)
        self.event = behavior.Event()
        self.llm = test_nonstream.RelayTests()
        self.images = test_core.CoreTests()
        for server in (self.llm, self.images):
            await server.asyncSetUp()
            self.addAsyncCleanup(server.asyncTearDown)
        self.plugin.translator = behavior.PromptTranslator(
            {"translator_base_url": self.llm.base_url, "translator_api_key": "test"}
        )
        # Put the incompatible site first to verify automatic selection of the native site.
        self.plugin.router = behavior.ProviderRouter(
            {
                "image_endpoints": [
                    {
                        "id": mode,
                        "request_mode": mode,
                        "base_url": f"http://127.0.0.1:{self.images.port}/relay/v1",
                        "api_key": "test",
                    }
                    for mode in ("openai", "native")
                ]
            }
        )

    async def submit_scene(self, translation, flags=""):
        """Queue an ordinary chat task using the supplied local translator response.

        Args:
            translation: The complete content returned by the translation endpoint.
            flags: Optional trailing generation arguments.
        """
        self.llm.set_json(test_nonstream.chat(translation))
        replies = [item async for item in self.plugin.cmd_nai5(self.event, SCENE + flags)]
        self.assertIn("已提交", replies[0])
        await self.finish()

    async def test_cafe_character_pairs_survive_native_delivery_and_reroll(self):
        translation = f"User: {SCENE}\nPOSITIVE:\n{BASE}\nUNDESIRED:\n{NEGATIVE}"
        for i, (prompt, uc, x) in enumerate(CHARACTERS, 1):
            translation += f"\nCHAR{i}:\n{prompt}\nCHAR{i}_UC:\n{uc}\nCHAR{i}_POS:\n{x}, 0.5"
        await self.submit_scene(translation)
        system, user = self.llm.requests[0][1]["messages"]
        self.assertIn("CHAR1_UC", system["content"])
        self.assertIn("CHAR1_POS", system["content"])
        self.assertEqual(user["content"], SCENE)
        self.assertEqual(len(self.images.requests), 1)
        path, body = self.images.requests[0]
        self.assertEqual(path, "/relay/v1/ai/generate-image")
        params = body["parameters"]
        positive = params["v4_prompt"]["caption"]
        negative = params["v4_negative_prompt"]["caption"]
        self.assertTrue(params["v4_prompt"]["use_coords"])
        self.assertEqual(positive["base_caption"], f"style5, {BASE}")
        self.assertEqual(body["input"], positive["base_caption"])
        self.assertEqual(negative["base_caption"], f"bad5, {NEGATIVE}")
        self.assertEqual(params["negative_prompt"], negative["base_caption"])
        info = "".join([msg async for msg in self.plugin.cmd_parameters(self.event)])
        for caption in (positive, negative):
            self.assertEqual(len(caption["char_captions"]), 3)
        for index, (prompt, uc, x) in enumerate(CHARACTERS):
            centers = [{"x": x, "y": 0.5}]
            for caption, expected in ((positive, prompt), (negative, uc)):
                actual = caption["char_captions"][index]
                self.assertEqual(actual["char_caption"], expected)
                self.assertEqual(actual["centers"], centers)
            self.assertIn(f"角色{index + 1}负面: {uc}", info)
            self.assertIn(f"角色{index + 1}坐标: {x}, 0.5", info)

        replies = [item async for item in self.plugin.cmd_reroll(self.event)]
        self.assertIn("已提交", replies[0])
        await self.finish()
        self.assertEqual(len(self.llm.requests), 1)
        self.assertEqual(len(self.images.requests), 2)
        second = self.images.requests[1][1]["parameters"]
        for key in ("v4_prompt", "v4_negative_prompt"):
            self.assertEqual(second[key], params[key])

    async def test_out_of_order_options_align_with_slots_and_missing_values(self):
        reply = "POSITIVE: cafe\nCHAR2: black hair\nCHAR2_UC: glasses\nCHAR1: blonde hair"
        for suffix, x in (("", 0.5), ("\nCHAR1_POS: 0.25, 0.5", 0.25)):
            with self.subTest(suffix=suffix):
                self.images.requests.clear()
                await self.submit_scene(reply + suffix)
                self.assertEqual(len(self.images.requests), 1)
                params = self.images.requests[0][1]["parameters"]
                self.assertEqual(params["v4_prompt"]["use_coords"], bool(suffix))
                for key, expected in (
                    ("v4_prompt", ["blonde hair", "black hair"]),
                    ("v4_negative_prompt", ["", "glasses"]),
                ):
                    roles = params[key]["caption"]["char_captions"]
                    self.assertEqual([role["char_caption"] for role in roles], expected)
                    self.assertEqual(
                        [role["centers"] for role in roles],
                        [[{"x": x, "y": 0.5}], [{"x": 0.5, "y": 0.5}]],
                    )

    async def test_explicit_chat_options_override_only_the_matching_translated_fields(self):
        await self.submit_scene(
            "POSITIVE: cafe\nCHAR1: blonde hair\nCHAR1_UC: glasses\nCHAR1_POS: 0.25, 0.4\n"
            "CHAR2: black hair\nCHAR2_UC: cap\nCHAR2_POS: 0.75, 0.5",
            " --角色1 金发女生 --负面1 red hair --角色2 黑发男生 --坐标2 0.8,0.6",
        )
        self.assertEqual(len(self.images.requests), 1)
        params = self.images.requests[0][1]["parameters"]
        negatives = params["v4_negative_prompt"]["caption"]["char_captions"]
        self.assertEqual([item["char_caption"] for item in negatives], ["red hair", "cap"])
        self.assertEqual(
            [item["centers"] for item in negatives],
            [[{"x": 0.25, "y": 0.4}], [{"x": 0.8, "y": 0.6}]],
        )

    async def test_invalid_character_options_never_reach_an_image_endpoint(self):
        for suffix in (
            "CHAR1_POS: 1.1, 0.5",
            "CHAR1_POS: NaN, 0",
            "CHAR1_POS: 0.2",
            "CHAR1_POS: 0, 1\nCHAR1_POS: 1, 0",
            "CHAR1_UC: red hair\nCHAR1_UC: blue hair",
            "CHAR2_UC: red hair",
            "CHAR2_POS: 0.4, 0.9",
        ):
            with self.subTest(suffix=suffix):
                await self.submit_scene(f"POSITIVE: cafe\nCHAR1: blonde hair\n{suffix}")
                self.assertFalse(self.images.requests)
                self.assertEqual(self.plugin.store.jobs(limit=1)[0]["state"], "failed")

    async def test_incompatible_pinned_site_or_no_native_site_stops_before_generation(self):
        reply = "POSITIVE: cafe\nCHAR1: blonde hair\nCHAR1_POS: 0.25, 0.5"
        for flags in (" --生站 openai", ""):
            with self.subTest(flags=flags):
                if not flags:
                    self.plugin.router.providers.pop()
                await self.submit_scene(reply, flags)
                self.assertFalse(self.images.requests)
                job = self.plugin.store.jobs(limit=1)[0]
                self.assertIn("原生", job["generation_error"])
                self.assertEqual(job["state"], "failed")

    async def test_raw_manual_controls_and_v45_grid(self):
        self.plugin.config["character_references"] = [{"id": "tea", "prompt": "blonde hair"}]
        text = "cafe --角色 tea --负面1 glasses --坐标1 0.25，1 --raw"
        for handler, xy in (
            (self.plugin.cmd_nai4, (0.3, 0.9)),
            (self.plugin.cmd_nai5, (0.25, 1)),
        ):
            replies = [item async for item in handler(self.event, text)]
            self.assertIn("已提交", replies[0])
            await self.finish()
            params = self.images.requests[-1][1]["parameters"]
            self.assertTrue(params["v4_prompt"]["use_coords"])
            for key, expected in (("v4_prompt", "blonde hair"), ("v4_negative_prompt", "glasses")):
                role = params[key]["caption"]["char_captions"][0]
                self.assertEqual(role["char_caption"], expected)
                self.assertEqual(role["centers"], [{"x": xy[0], "y": xy[1]}])
        self.assertFalse(self.llm.requests)
        self.assertEqual(len(self.images.requests), 2)

    async def test_bad_manual_controls_reject_before_translation(self):
        for flags in ("--坐标1 NaN,0", "--负面2 glasses", "--坐标1 0,-0.1", "--坐标0 0,1"):
            with self.subTest(flags=flags):
                args = f"喝咖啡 --角色1 金发女生 {flags}"
                replies = [item async for item in self.plugin.cmd_nai5(self.event, args)]
                self.assertIn("未完成", replies[0])
        self.assertFalse(self.llm.requests)
        self.assertFalse(self.images.requests)
