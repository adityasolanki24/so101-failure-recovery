"""Push VoLo episodes to Alloy, flag failures, approve episodes for training, compare agent vs VLA.

Alloy (alloy-sdk, Python 3.12) stores files and indexes them for SQL; it has no episode, tag or approve API.
So the layout is the contract (proposed to the training gate; confirm before relying on it):

  so101/episodes/<run_id>/<episode_id>/episode.mcap       telemetry, steps, failures, frames (episode_log.py)
  so101/episodes/<run_id>/<episode_id>/metadata.json      outcome, failure_classes, first_failure, plan, ...
  so101/approved/<episode_id>/approval_metadata.json      {"episode_id", "episode_ref", "decision": "approved" |
                                                           "rejected", "reviewer", "reason", "decided_at"}
Alloy files cannot be overwritten or deleted, so every decision is a new upload under
so101/approved/<episode_id>/<decided_at>/approval_metadata.json and the latest decided_at wins.
The trainer lists so101/approved/ and keeps episodes whose latest decision is "approved".
(Files land under uploads/sdk-uploads/<path> in Alloy; list/download handle that prefix.)

Two stores with the same interface:
  AlloyStore       the real thing; needs ALLOY_API_KEY and ALLOY_DATA_URL (env var names only, never commit values)
  LocalAlloyStore  a folder mirror plus a SQLite index that emulates alloy.mesh.file_meta and alloy.mesh.messages
                   for the /volo/* topics, so the CLI, the stand-in MCP and the eval work offline.
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

SDK_PREFIX = "uploads/sdk-uploads/"
EPISODES = "so101/episodes"
APPROVED = "so101/approved"
VOLO_TOPICS = ("/volo/failure", "/volo/step", "/volo/step_summary")


def _now():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def approval_record(episode_id, episode_ref, decision, reviewer, reason):
    if decision not in ("approved", "rejected"):
        raise ValueError("decision must be 'approved' or 'rejected'")
    return {"schema": "volo.so101.approval.v1", "episode_id": episode_id, "episode_ref": episode_ref,
            "decision": decision, "reviewer": reviewer, "reason": reason, "decided_at": _now()}


def latest_decisions(records):
    """records: iterable of approval dicts -> {episode_id: latest record}."""
    out = {}
    for r in records:
        cur = out.get(r["episode_id"])
        if cur is None or r["decided_at"] > cur["decided_at"]:
            out[r["episode_id"]] = r
    return out


def compare_rows(summaries):
    """summaries: /volo/step_summary payloads -> per policy: n, ok rate, mean duration/path/load/jerk."""
    agg = {}
    for s in summaries:
        if s.get("duration_s", 0) <= 0:
            continue
        a = agg.setdefault(s["policy"], {"n": 0, "ok": 0, "duration_s": 0., "path_rad": 0., "max_load": 0.,
                                         "mean_abs_load": 0., "jerk": 0.})
        a["n"] += 1
        a["ok"] += bool(s.get("ok"))
        for k in ("duration_s", "path_rad", "max_load", "mean_abs_load", "jerk"):
            a[k] += float(s.get(k, 0.))
    for a in agg.values():
        n = a["n"]
        a["ok_rate"] = a.pop("ok") / n
        for k in ("duration_s", "path_rad", "max_load", "mean_abs_load", "jerk"):
            a[k] = round(a[k] / n, 4)
    return agg


class _Common:
    def push_episode(self, folder):
        """Upload episode.mcap and metadata.json of one episode folder. Returns the episode ref."""
        folder = Path(folder)
        meta = json.loads((folder / "metadata.json").read_text())
        ref = f"{EPISODES}/{meta['run_id']}/{meta['episode_id']}"
        for name in ("episode.mcap", "metadata.json"):    # local/ (jpgs, failures.json) stays on disk
            self.upload_file(folder / name, ref)
        return ref

    def decide(self, episode_id, decision, *, reviewer, reason="", episode_ref=None):
        rec = approval_record(episode_id, episode_ref or self.find_episode(episode_id), decision, reviewer, reason)
        tmp = Path(os.environ.get("TMPDIR", "/tmp")) / f"volo-approval-{episode_id}-{rec['decided_at']}"
        tmp.mkdir(parents=True, exist_ok=True)
        f = tmp / "approval_metadata.json"
        f.write_text(json.dumps(rec, indent=2))
        self.upload_file(f, f"{APPROVED}/{episode_id}/{rec['decided_at']}")
        shutil.rmtree(tmp, ignore_errors=True)
        return rec

    def approve(self, episode_id, *, reviewer, reason="", episode_ref=None):
        return self.decide(episode_id, "approved", reviewer=reviewer, reason=reason, episode_ref=episode_ref)

    def reject(self, episode_id, *, reviewer, reason="", episode_ref=None):
        return self.decide(episode_id, "rejected", reviewer=reviewer, reason=reason, episode_ref=episode_ref)

    def decisions(self):
        recs = [json.loads(self.read_text(k)) for k in self.list_keys(APPROVED)
                if k.endswith("approval_metadata.json")]
        return latest_decisions(recs)

    def approved_episodes(self):
        return sorted(r["episode_ref"] for r in self.decisions().values() if r["decision"] == "approved")

    def find_episode(self, episode_id):
        for k in self.list_keys(EPISODES):
            parts = k.split("/")
            if len(parts) >= 5 and parts[3] == episode_id:
                return "/".join(parts[:4])
        raise KeyError(f"episode {episode_id} not found under {EPISODES}/")

    def episodes(self):
        """metadata.json of every pushed episode."""
        return [json.loads(self.read_text(k)) for k in self.list_keys(EPISODES) if k.endswith("/metadata.json")]

    def failures(self, *, failure_class=None, run_id=None):
        rows = []
        for m in self.episodes():
            if run_id and m["run_id"] != run_id:
                continue
            for f in m.get("failures", []):
                if failure_class in (None, f["failure_class"]):
                    rows.append(f)
        return rows


class LocalAlloyStore(_Common):
    """Folder mirror of Alloy storage (root/uploads/sdk-uploads/...) plus a SQLite index of the /volo topics."""

    def __init__(self, root):
        self.root = Path(root)
        (self.root / SDK_PREFIX).mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "mesh.sqlite"
        with self._db() as db:
            db.executescript("""
              CREATE TABLE IF NOT EXISTS files (file_id INTEGER PRIMARY KEY, key TEXT UNIQUE, uploaded_at TEXT);
              CREATE TABLE IF NOT EXISTS file_meta (file_id INTEGER, key TEXT, value TEXT, value_num REAL);
              CREATE TABLE IF NOT EXISTS messages (file_id INTEGER, topic TEXT, log_time INTEGER, data TEXT);
            """)

    def _db(self):
        return sqlite3.connect(self.db_path)

    def upload_file(self, local, path, overwrite=False):
        key = f"{SDK_PREFIX}{path.strip('/')}/{Path(local).name}"
        if Path(local).suffix not in (".mcap", ".json", ".yml", ".yaml"):
            raise ValueError(f"Alloy accepts .mcap/.json/.yml/.yaml only: {local}")
        dest = self.root / key
        if dest.exists() and not overwrite:
            raise FileExistsError(key)           # same rule as Alloy: no overwrite
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local, dest)
        self._index(key, dest)
        return key

    def _index(self, key, dest):
        with self._db() as db:
            cur = db.execute("INSERT OR REPLACE INTO files(key, uploaded_at) VALUES (?, ?)", (key, _now()))
            fid = cur.lastrowid
            if dest.suffix == ".json" and "metadata" in dest.name:
                meta = json.loads(dest.read_text())
                for k, v in meta.items():
                    if isinstance(v, (dict, list)):
                        v = json.dumps(v)
                    num = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None
                    db.execute("INSERT INTO file_meta VALUES (?,?,?,?)", (fid, k, str(v), num))
            elif dest.suffix == ".mcap":
                from .episode_log import read_mcap
                for topic, t_ns, payload in read_mcap(dest, VOLO_TOPICS):
                    db.execute("INSERT INTO messages VALUES (?,?,?,?)", (fid, topic, t_ns, json.dumps(payload)))

    def list_keys(self, path=""):
        base = self.root / SDK_PREFIX / path
        if not base.exists():
            return []
        return sorted(str(p.relative_to(self.root / SDK_PREFIX)).replace("\\", "/")
                      for p in base.rglob("*") if p.is_file())

    def read_text(self, key):
        return (self.root / SDK_PREFIX / key).read_text()

    def query(self, sql, params=()):
        """SQL over files / file_meta / messages (names without the alloy.mesh. prefix, which is stripped)."""
        sql = sql.replace("alloy.mesh.", "")
        with self._db() as db:
            db.row_factory = sqlite3.Row
            return [dict(r) for r in db.execute(sql, params).fetchall()]

    def compare(self, run_id=None):
        rows = self.query("SELECT m.data, f.key FROM messages m JOIN files f USING(file_id) "
                          "WHERE m.topic = '/volo/step_summary'")
        return compare_rows(json.loads(r["data"]) for r in rows
                            if run_id is None or f"/{run_id}/" in r["key"])


class AlloyStore(_Common):
    """Real Alloy storage + hosted SQL. Needs ALLOY_API_KEY and ALLOY_DATA_URL in the environment."""

    def __init__(self, base_url=None, api_key=None):
        from alloy import sql, storage   # pip install alloy-sdk (Python 3.12)

        url = base_url or os.environ["ALLOY_DATA_URL"]
        key = api_key or os.environ["ALLOY_API_KEY"]
        self.store = storage.connect(base_url=url, api_key=key)
        try:
            self.db = sql.connect(base_url=url, api_key=key)
        except TypeError:
            self.db = sql.connect()
        self._sql = sql

    def upload_file(self, local, path, overwrite=False):
        return self.store.upload_file(str(local), path=path, overwrite=overwrite)

    def list_keys(self, path=""):
        keys, token = [], None
        while True:
            page = self.store.list_files(path=f"{SDK_PREFIX}{path}", recursive=True, continuation_token=token)
            items = getattr(page, "files", page)
            for it in items:
                k = getattr(it, "key", it if isinstance(it, str) else it.get("key"))
                keys.append(k[len(SDK_PREFIX):] if k.startswith(SDK_PREFIX) else k)
            token = getattr(page, "continuation_token", None)
            if not token:
                return sorted(keys)

    def read_text(self, key):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / Path(key).name
            self.store.download_file(f"{SDK_PREFIX}{key}", str(dest))
            return dest.read_text()

    def query(self, sql_text, params=None):
        return self.db.fetch(sql_text, params=params) if params else self.db.fetch(sql_text)

    def compare(self, run_id=None):
        rows = self.query("SELECT data FROM alloy.mesh.messages WHERE topic = '/volo/step_summary'")
        out = []
        for r in rows:
            d = r["data"] if isinstance(r, dict) else r[0]
            out.append(json.loads(d) if isinstance(d, str) else d)
        return compare_rows(out)


def open_store(local_root=None):
    """AlloyStore if ALLOY_API_KEY is set (and no local root forced), else LocalAlloyStore."""
    if local_root is None and os.environ.get("ALLOY_API_KEY"):
        return AlloyStore()
    return LocalAlloyStore(local_root or os.environ.get("VOLO_LOCAL_ALLOY", "outputs/volo/alloy"))
