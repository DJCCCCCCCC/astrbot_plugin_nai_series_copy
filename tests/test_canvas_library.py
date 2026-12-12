"""Verify paged library metadata and authenticated, on-demand image access."""

import base64
import hashlib
import io
import json
import os
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import test_behavior as behavior
from PIL import Image
from test_behavior import png


@unittest.skipIf(behavior.NaiSeriesPlugin is None, "Requires AstrBot")
class CanvasLibraryTests(unittest.IsolatedAsyncioTestCase):
    asyncTearDown = behavior.PluginTests.asyncTearDown

    async def asyncSetUp(self):
        await behavior.PluginTests.asyncSetUp(self)
        self.request = SimpleNamespace(username="alice", query={}, headers={})
        web = patch("astrbot_plugin_nai_series.main.web_request", self.request)
        web.start()
        self.addCleanup(web.stop)

    async def test_gallery_paginates_visible_images_without_reading_contents(self):
        store = self.plugin.store
        jobs = [
            {
                "id": f"{index:012x}",
                "created": index,
                "owner": "session:chat",
                "origin": "command",
                "state": "delivered",
                "original_prompt": f"cat {index}",
                "request": {"model": "nai5"},
            }
            for index in range(34)
        ]
        jobs[32].update(origin="canvas", owner="dashboard:another-user")
        store.save_jobs(jobs)
        image = png()
        for index, job in enumerate(jobs):
            if index not in (3, 33):
                store.image_path(job["id"]).write_bytes(image)
        expected = [jobs[i]["id"] for i in reversed(range(32)) if i != 3]
        with patch.object(Path, "read_bytes", side_effect=AssertionError("Read image on list")):
            for page in range(2):
                self.request.query = {"view": "gallery", "page": str(page)}
                data = json.loads((await self.plugin.library()).body)
                rows = data["images"]
                self.assertEqual([r["id"] for r in rows], expected[page * 30 : (page + 1) * 30])
                self.assertTrue(all(r["image"] is True for r in rows))
                self.assertEqual(data["has_more"], page == 0)
                self.assertFalse(data.get("rankings"))
                self.assertFalse(data.get("presets"))

    async def test_presets_paginate_without_reading_previews_or_jobs(self):
        self.plugin.config["presets"] = [
            {"id": f"p{i}", "name": f"Preset {i}", "model": "nai5"} for i in range(31)
        ]
        self.plugin.store.preview_path(self.plugin._load_presets()[-1]).write_bytes(png())
        with (
            patch.object(Path, "read_bytes", side_effect=AssertionError("Read preview on list")),
            patch.object(self.plugin.store, "jobs", side_effect=AssertionError("Scanned jobs")),
        ):
            for page in range(2):
                self.request.query = {"view": "presets", "page": str(page)}
                data = json.loads((await self.plugin.library()).body)
                self.assertEqual(len(data["presets"]), 30 if page == 0 else 1)
                self.assertIs(data["presets"][0]["image"], page == 1)
                self.assertEqual(data["has_more"], page == 0)
                self.assertFalse(data.get("rankings"))
                self.assertFalse(data.get("images"))

    async def test_ranking_still_returns_nicknames_and_counts(self):
        self.plugin.store.put("user_name:qq:123", "Alice")
        with self.plugin.store.connect() as db:
            db.execute(
                "INSERT INTO usage VALUES ('task', 'qq:123', ?, 'generated')",
                (date.today().isoformat(),),
            )
        self.request.query = {"view": "ranking"}
        with patch.object(self.plugin, "_load_presets", side_effect=AssertionError):
            data = json.loads((await self.plugin.library()).body)
        for period in ("day", "week", "total"):
            self.assertEqual(
                data["rankings"][period], [{"user": "qq:123", "nickname": "Alice", "count": 1}]
            )

    async def test_all_image_access_rechecks_canvas_owner_and_login(self):
        task_id = "012345abcdef"
        self.plugin.store.save_job(
            {
                "id": task_id,
                "created": 123,
                "state": "delivered",
                "origin": "canvas",
                "owner": "dashboard:" + hashlib.sha256(b"alice").hexdigest(),
            }
        )
        path = self.plugin.store.image_path(task_id)
        Image.new("RGB", (1024, 768), "red").save(path, format="JPEG")
        for kind in ("thumbnail", "original", "download"):
            with self.subTest(kind=kind):
                self.request.query = {"view": "gallery", "id": task_id, "kind": kind}
                self.request.username = "alice"
                response = await self.plugin.library_image()
                self.assertEqual(response.status_code, 200)
                if kind == "download":
                    self.assertEqual(Path(response.path).read_bytes(), path.read_bytes())
                    self.assertEqual(response.media_type, "image/jpeg")
                    self.assertTrue(response.filename.endswith((".jpg", ".jpeg")))
                else:
                    payload = json.loads(response.body)
                    content = base64.b64decode(payload["image"], validate=True)
                    if kind == "original":
                        self.assertEqual(payload["format"], "jpeg")
                        self.assertEqual(content, path.read_bytes())
                    else:
                        self.request.headers = {"if-none-match": response.headers["etag"]}
                        self.assertEqual((await self.plugin.library_image()).status_code, 304)
                        with Image.open(io.BytesIO(content)) as thumb:
                            self.assertEqual(thumb.format.lower(), payload["format"])
                            self.assertLess(thumb.width, 1024)
                            thumb.load()
                self.request.username = "bob"
                self.assertIn((await self.plugin.library_image()).status_code, (403, 404))
                self.request.username = ""
                self.assertEqual((await self.plugin.library_image()).status_code, 401)

    async def test_preset_thumbnail_refreshes_after_replacement_and_removal(self):
        preset = self.plugin._load_presets()[0]
        path = self.plugin.store.preview_path(preset)
        self.request.query = {
            "view": "presets",
            "id": preset.id,
            "family": preset.family,
            "kind": "thumbnail",
        }
        Image.new("RGB", (720, 960), "red").save(path)
        response = await self.plugin.library_image()
        first = json.loads(response.body)
        self.assertEqual(json.loads((await self.plugin.library_image()).body), first)
        self.request.headers = {"if-none-match": response.headers["etag"]}
        replacement_time = path.stat().st_mtime_ns + 2_000_000_000
        Image.new("RGB", (720, 960), "blue").save(path)
        os.utime(path, ns=(replacement_time, replacement_time))
        second = json.loads((await self.plugin.library_image()).body)
        self.assertNotEqual(first["image"], second["image"])
        self.request.query["kind"] = "original"
        full = json.loads((await self.plugin.library_image()).body)
        self.assertEqual(base64.b64decode(full["image"]), path.read_bytes())
        self.request.query["kind"] = "thumbnail"
        self.request.query["family"] = "nai5"
        self.assertEqual((await self.plugin.library_image()).status_code, 404)
        self.request.query["family"] = preset.family
        path.unlink()
        self.assertEqual((await self.plugin.library_image()).status_code, 404)
