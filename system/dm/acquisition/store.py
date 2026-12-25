"""Append-only attempts. Successful observations and their charges commit together."""

import json
import sqlite3
from contextlib import closing, contextmanager
from fcntl import LOCK_EX, LOCK_NB, flock
from math import isfinite
from pathlib import Path

from .common import canonical, digest, distribution

_SCHEMA = """
CREATE TABLE IF NOT EXISTS origin (mode TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS attempts (
 id INTEGER PRIMARY KEY, started TEXT DEFAULT CURRENT_TIMESTAMP,
 model TEXT NOT NULL, request_keys TEXT NOT NULL, execution TEXT NOT NULL,
 results TEXT, seconds REAL
);
CREATE TABLE IF NOT EXISTS observations (
 key TEXT PRIMARY KEY, attempt INTEGER NOT NULL REFERENCES attempts(id),
 payload TEXT NOT NULL, checksum TEXT NOT NULL
);
"""


@contextmanager
def store(path, write=False):
    path = Path(path).resolve()
    if not write and not path.exists():
        yield Store(None)
        return
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.with_suffix(path.suffix + ".lock").open("a") as lock:
            flock(lock, LOCK_EX | LOCK_NB)
            with closing(sqlite3.connect(path.as_uri() + "?mode=rwc", uri=True)) as db:
                db.executescript(_SCHEMA)
                yield Store(db)
        return
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        yield Store(db)


class Store:
    def __init__(self, db):
        self.db = db

    def mode(self, requested=None):
        if self.db is None:
            return "local_dm"
        row = self.db.execute("SELECT mode FROM origin").fetchone()
        if row is None and requested:
            with self.db:
                self.db.execute("INSERT INTO origin VALUES(?)", (requested,))
        if row and requested and row[0] != requested:
            raise ValueError("do not mix injected and local DM observations")
        return row[0] if row else requested or "local_dm"

    def accounting(self):
        if self.db is None:
            return {}
        count, cost, unknown = self.db.execute(
            "SELECT count(*),total(seconds),count(*)-count(seconds) FROM attempts"
        ).fetchone()
        return {"batches": count, "card_seconds": cost, "unsettled_batches": unknown}

    def get(self, key, width):
        if self.db is None:
            return None
        row = self.db.execute(
            "SELECT payload,checksum FROM observations WHERE key=?", (key,)
        ).fetchone()
        if row is None:
            return None
        data = json.loads(row[0])
        if digest([key, data]) != row[1]:
            raise ValueError("damaged observation")
        distribution(data["probs"], width)
        return data

    def start(self, tier, keys, execution):
        with self.db:
            return self.db.execute(
                "INSERT INTO attempts(model,request_keys,execution) VALUES(?,?,?)",
                (tier, canonical(keys), canonical(execution)),
            ).lastrowid

    def finish(self, attempt, actions, obs):
        if [a.key for a in actions] != [o.key for o in obs]:
            raise ValueError("executor did not return the requested batch")
        seconds = 0.0
        failures = {}
        with self.db:
            for a, o in zip(actions, obs, strict=True):
                cost = o.card_seconds
                if cost is None or not isfinite(cost) or cost < 0:
                    raise ValueError("invalid measured cost")
                seconds += cost
                if o.invalid or o.overflow:
                    failures[a.key] = o.error or "invalid"
                    continue
                width = {"S0": 2, "S1": 2, "S2": len(a.members) + 2, "S4": 5}[a.kind]
                data = {
                    "probs": distribution(o.probabilities, width),
                    "tokens": a.tokens,
                    "rate": cost * 1e6 / a.tokens,
                    "mass": o.label_mass,
                    "source": "measured",
                }
                self.db.execute(
                    "INSERT INTO observations VALUES(?,?,?,?)",
                    (a.key, attempt, canonical(data), digest([a.key, data])),
                )
            self.db.execute(
                "UPDATE attempts SET results=?,seconds=? WHERE id=?",
                (canonical(failures), seconds, attempt),
            )
        return failures, seconds
