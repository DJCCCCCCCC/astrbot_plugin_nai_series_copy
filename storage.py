"""Atomic, credential-free session and preview storage."""

import hashlib
import json
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path

APNG_COVER_KEY = "apng_cover"
VISIBLE_JOBS = "(json_extract(value, '$.origin') IS NOT 'canvas' OR owner = ?)"


class Store:
    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.previews = root / "previews"
        self.previews.mkdir(exist_ok=True)
        self.outputs = root / "outputs"
        self.outputs.mkdir(exist_ok=True)
        self.database = root / "state.sqlite3"
        with self.connect() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, owner TEXT NOT NULL, created REAL NOT NULL, value TEXT NOT NULL)"
            )
            db.execute("CREATE INDEX IF NOT EXISTS jobs_owner ON jobs(owner, created)")
            db.execute("CREATE INDEX IF NOT EXISTS jobs_gallery ON jobs(created DESC, id DESC)")
            db.execute(
                "CREATE TABLE IF NOT EXISTS usage (job_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, day TEXT NOT NULL, status TEXT NOT NULL)"
            )
            db.execute("CREATE INDEX IF NOT EXISTS usage_user_day ON usage(user_id, day)")
            db.execute(
                "CREATE TABLE IF NOT EXISTS personal_characters ("
                "role_key TEXT NOT NULL, owner TEXT NOT NULL, role_id TEXT NOT NULL, "
                "prompt TEXT NOT NULL, PRIMARY KEY (role_key, owner))"
            )
        self.database.chmod(0o600)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.database, timeout=10)
        try:
            with db:
                yield db
        finally:
            db.close()

    def get(self, key, default=None):
        with self.connect() as db:
            row = db.execute("SELECT value FROM state WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def put(self, key, value):
        with self.connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO state VALUES (?, ?)",
                (key, json.dumps(value, ensure_ascii=False)),
            )

    def apng_settings(self) -> tuple[str, bool]:
        """Return the cover reference and whether chat jobs use it by default."""
        settings = self.get(APNG_COVER_KEY, "")
        if isinstance(settings, dict):
            return settings.get("cover_id", ""), settings.get("enabled") is True
        # Older versions stored the cover ID directly.
        return (settings if isinstance(settings, str) else ""), False

    def preview_path(self, preset):
        key = hashlib.sha256(f"{preset.family}:{preset.id}".encode()).hexdigest()
        return self.previews / f"{key}.png"

    def save_job(self, job):
        with self.connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO jobs VALUES (?, ?, ?, ?)",
                (job["id"], job["owner"], job["created"], json.dumps(job, ensure_ascii=False)),
            )
            if job["state"] == "running":
                db.execute("UPDATE usage SET status='running' WHERE job_id=?", (job["id"],))
            elif job["state"] == "generated":
                db.execute("UPDATE usage SET status='generated' WHERE job_id=?", (job["id"],))
            elif job["state"] in {"failed", "cancelled"}:
                db.execute("DELETE FROM usage WHERE job_id=? AND status='reserved'", (job["id"],))

    def save_jobs(self, jobs, daily_limit=0):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if daily_limit and jobs[0].get("usage_user"):
                used = db.execute(
                    "SELECT COUNT(*) FROM usage WHERE user_id=? AND day=?",
                    (jobs[0]["usage_user"], jobs[0]["usage_day"]),
                ).fetchone()[0]
                if used + len(jobs) > daily_limit:
                    raise ValueError(f"今日生图额度不足，已使用或预留 {used}/{daily_limit} 张")
            db.executemany(
                "INSERT INTO jobs VALUES (?, ?, ?, ?)",
                [
                    (job["id"], job["owner"], job["created"], json.dumps(job, ensure_ascii=False))
                    for job in jobs
                ],
            )
            db.executemany(
                "INSERT INTO usage VALUES (?, ?, ?, 'reserved')",
                [
                    (job["id"], job["usage_user"], job["usage_day"])
                    for job in jobs
                    if job.get("usage_user")
                ],
            )

    def claim(self, key):
        with self.connect() as db:
            result = db.execute("INSERT OR IGNORE INTO state VALUES (?, ?)", (key, "true"))
            return result.rowcount == 1

    def jobs(self, owner=None, limit=None, origin=None):
        query, args = "SELECT value FROM jobs", []
        if owner is not None:
            query += " WHERE owner=?"
            args.append(owner)
        if origin is not None:
            query += " AND " if owner is not None else " WHERE "
            query += "json_extract(value, '$.origin')=?"
            args.append(origin)
        query += " ORDER BY created DESC"
        if limit is not None:
            query += " LIMIT ?"
            args.append(limit)
        with self.connect() as db:
            return [json.loads(row[0]) for row in db.execute(query, args)]

    def job(self, task_id, owner):
        with self.connect() as db:
            row = db.execute(
                "SELECT value FROM jobs WHERE id=? AND owner=?", (task_id, owner)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def image_path(self, task_id):
        return self.outputs / (hashlib.sha256(task_id.encode()).hexdigest() + ".png")

    def apng_path(self, task_id):
        return self.image_path(task_id).with_suffix(".apng.png")

    def reference_path(self, reference_id):
        if not re.fullmatch(r"[a-f0-9]{64}", reference_id):
            raise ValueError("参考图编号无效")
        folder = self.root / "references"
        folder.mkdir(mode=0o700, exist_ok=True)
        return folder / (reference_id + ".png")

    def save_reference(self, owner, data):
        reference_id = hashlib.sha256(owner.encode() + b"\0" + data).hexdigest()
        path = self.reference_path(reference_id)
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(data)
        temporary.chmod(0o600)
        temporary.replace(path)
        return reference_id

    def prune_jobs(self, cutoff, active):
        for job in self.jobs():
            if job["state"] in active or job.get("updated", job["created"]) >= cutoff:
                continue
            self.image_path(job["id"]).unlink(missing_ok=True)
            self.image_path(job["id"]).with_suffix(".tmp").unlink(missing_ok=True)
            self.apng_path(job["id"]).unlink(missing_ok=True)
            self.apng_path(job["id"]).with_suffix(".tmp").unlink(missing_ok=True)
            with self.connect() as db:
                db.execute("DELETE FROM jobs WHERE id=?", (job["id"],))
                db.execute(
                    "DELETE FROM state WHERE key=?",
                    ("completion:" + (job.get("batch_id") or job["id"]),),
                )
        keep = set()
        for job in self.jobs():
            request = job.get("request", {})
            keep.update(
                (
                    request.get("reference_id"),
                    request.get("precise_reference_id"),
                    job.get("vision_reference_id"),
                    job.get("apng_cover_id"),
                )
            )
            keep.update(job.get("avatar_reference_ids", ()))
        with self.connect() as db:
            for key, value in db.execute("SELECT key, value FROM state"):
                state = json.loads(value)
                if key == APNG_COVER_KEY:
                    cover_id = state.get("cover_id") if isinstance(state, dict) else state
                    if isinstance(cover_id, str):
                        keep.add(cover_id)
                elif isinstance(state, dict):
                    request = state.get("last_request") or {}
                    keep.update((request.get("reference_id"), request.get("precise_reference_id")))
        for path in (self.root / "references").glob("*.png"):
            if path.stem not in keep and path.stat().st_mtime < cutoff:
                path.unlink()
