"""Meal history in SQLite (one file, no server)."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS meals (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  TEXT NOT NULL,
    standard    TEXT NOT NULL,
    score       INTEGER NOT NULL,
    grade       TEXT NOT NULL,
    shares      TEXT NOT NULL,
    food_shares TEXT NOT NULL,
    advice      TEXT NOT NULL,
    thumb       TEXT,
    scorable    INTEGER NOT NULL DEFAULT 1
);
"""


class MealStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)
            cols = {r["name"] for r in c.execute("PRAGMA table_info(meals)")}
            if "scorable" not in cols:  # databases created before the scorable flag existed
                c.execute("ALTER TABLE meals ADD COLUMN scorable INTEGER NOT NULL DEFAULT 1")

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def add(self, result: dict, thumb: str | None = None, when: datetime | None = None) -> int:
        when = when or datetime.now()
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO meals (created_at, standard, score, grade, shares, food_shares, advice, thumb, scorable)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (when.isoformat(timespec="seconds"), result["standard"], result["score"], result["grade"],
                 json.dumps(result["shares"]), json.dumps(result["food_shares"]),
                 json.dumps(result["advice"], ensure_ascii=False), thumb, int(result.get("scorable", True))),
            )
            return int(cur.lastrowid)

    def list(self, limit: int = 50) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM meals ORDER BY created_at DESC, id DESC LIMIT ?", (limit,)).fetchall()
        return [self._row(r) for r in rows]

    def delete(self, meal_id: int) -> bool:
        with self._conn() as c:
            return c.execute("DELETE FROM meals WHERE id = ?", (meal_id,)).rowcount > 0

    def weekly_summary(self, days: int = 7, now: datetime | None = None) -> dict:
        now = now or datetime.now()
        since = (now - timedelta(days=days)).isoformat(timespec="seconds")
        with self._conn() as c:
            rows = c.execute("SELECT * FROM meals WHERE created_at >= ? ORDER BY created_at", (since,)).fetchall()
        all_meals = [self._row(r) for r in rows]
        # unscorable plates (mostly "other", no food) have no meaningful score -> not averaged
        meals = [m for m in all_meals if m["scorable"]]
        skipped = len(all_meals) - len(meals)
        if not meals:
            return {"days": days, "meals": 0, "unscorable": skipped, "avg_score": None, "avg_shares": None,
                    "by_day": []}
        avg = {k: round(sum(m["shares"][k] for m in meals) / len(meals), 4) for k in meals[0]["shares"]}
        by_day: dict[str, list[int]] = {}
        for m in meals:
            by_day.setdefault(m["created_at"][:10], []).append(m["score"])
        return {
            "days": days,
            "meals": len(meals),
            "unscorable": skipped,
            "avg_score": round(sum(m["score"] for m in meals) / len(meals), 1),
            "avg_shares": avg,
            "by_day": [{"date": d, "avg_score": round(sum(s) / len(s), 1), "meals": len(s)}
                       for d, s in sorted(by_day.items())],
        }

    @staticmethod
    def _row(r: sqlite3.Row) -> dict:
        return {
            "id": r["id"], "created_at": r["created_at"], "standard": r["standard"],
            "score": r["score"], "grade": r["grade"], "shares": json.loads(r["shares"]),
            "food_shares": json.loads(r["food_shares"]), "advice": json.loads(r["advice"]),
            "thumb": r["thumb"], "scorable": bool(r["scorable"]),
        }
