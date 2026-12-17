"""Check model-specific character limits against local translation and image servers."""

import unittest

import test_behavior as behavior
import test_character_options as options
import test_nonstream


@unittest.skipIf(behavior.NaiSeriesPlugin is None, "Requires AstrBot")
class CharacterLimitTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = options.CharacterOptionTests.asyncSetUp
    finish = behavior.PluginTests.finish

    async def test_full_cast_arrives_in_numeric_order_with_matching_options(self):
        for handler, count in ((self.plugin.cmd_nai4, 6), (self.plugin.cmd_nai5, 22)):
            with self.subTest(count=count):
                self.images.requests.clear()
                # Use V4.5 grid centers so both models preserve every distinct position.
                centers = [
                    {"x": (2 * (i % 5) + 1) / 10, "y": (2 * (i // 5) + 1) / 10}
                    for i in range(count)
                ]
                translation = "POSITIVE: group photo\nUNDESIRED: blurry"
                for n in range(count, 0, -1):
                    pos = centers[n - 1]
                    translation += (
                        f"\nCHAR{n}: member {n}\nCHAR{n}_UC: hat {n}"
                        f"\nCHAR{n}_POS: {pos['x']}, {pos['y']}"
                    )
                self.llm.set_json(test_nonstream.chat(translation))
                replies = [reply async for reply in handler(self.event, f"{count}人合影")]
                self.assertIn("已提交", replies[0])
                await self.finish()
                text = self.llm.requests[-1][1]["messages"][0]["content"]
                self.assertIn(f"CHAR{count}:", text)
                self.assertNotIn("two to four", text)
                self.assertEqual(len(self.images.requests), 1)
                path, body = self.images.requests[0]
                self.assertEqual(path, "/relay/v1/ai/generate-image")
                params = body["parameters"]
                self.assertTrue(params["v4_prompt"]["use_coords"])
                for key, label in (("v4_prompt", "member"), ("v4_negative_prompt", "hat")):
                    self.assertEqual(
                        params[key]["caption"]["char_captions"],
                        [
                            {"char_caption": f"{label} {n}", "centers": [pos]}
                            for n, pos in enumerate(centers, 1)
                        ],
                    )

    async def test_excess_translated_characters_stop_before_generation(self):
        for handler, limit in ((self.plugin.cmd_nai4, 6), (self.plugin.cmd_nai5, 22)):
            with self.subTest(limit=limit):
                translation = "POSITIVE: group photo" + "".join(
                    f"\nCHAR{n}: member {n}" for n in range(1, limit + 2)
                )
                self.llm.set_json(test_nonstream.chat(translation))
                replies = [reply async for reply in handler(self.event, f"{limit + 1}人合影")]
                self.assertIn("已提交", replies[0])
                await self.finish()
                self.assertFalse(self.images.requests)
                job = self.plugin.store.jobs(limit=1)[0]
                self.assertEqual(job["state"], "failed")
                self.assertIn("角色", job["generation_error"])
                self.assertIn(str(limit), job["generation_error"])

    async def test_manual_double_digit_roles_and_controls_use_numeric_order(self):
        roles = " ".join(f"--角色{n} member {n}" for n in range(22, 0, -1))
        args = f"group photo {roles} --负面10 hat --坐标22 0.85,0.6 --raw"
        replies = [reply async for reply in self.plugin.cmd_nai5(self.event, args)]
        self.assertIn("已提交", replies[0])
        await self.finish()
        self.assertFalse(self.llm.requests)
        self.assertEqual(len(self.images.requests), 1)
        params = self.images.requests[0][1]["parameters"]
        positive = params["v4_prompt"]["caption"]["char_captions"]
        negative = params["v4_negative_prompt"]["caption"]["char_captions"]
        self.assertEqual(
            [item["char_caption"] for item in positive], [f"member {n}" for n in range(1, 23)]
        )
        self.assertEqual(negative[9]["char_caption"], "hat")
        self.assertEqual(positive[21]["centers"], [{"x": 0.85, "y": 0.6}])

    async def test_excess_manual_roles_stop_before_translation(self):
        args = "合影 " + " ".join(f"--角色{n} 成员{n}" for n in range(1, 8))
        replies = [reply async for reply in self.plugin.cmd_nai4(self.event, args)]
        self.assertIn("最多支持 6", replies[0])
        self.assertFalse(self.llm.requests)
        self.assertFalse(self.images.requests)
