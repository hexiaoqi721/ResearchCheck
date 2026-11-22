"""SQLite checkpoints. Never persists API credentials or unbounded chat history."""
import json
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path

from .models import ResearchTask, digest, jsonable, now


class Store:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        # Graph nodes may execute on LangGraph's worker thread. A task lock and
        # sequential graph edges prevent concurrent application writes per task.
        self.db = sqlite3.connect(str(self.root / "researchcheck.sqlite"), timeout=30, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS tasks(id TEXT PRIMARY KEY, spec TEXT NOT NULL,
                status TEXT NOT NULL, created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS stages(task_id TEXT, name TEXT, payload TEXT,
                PRIMARY KEY(task_id,name));
            CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id TEXT, at TEXT, kind TEXT, payload TEXT);
        """)

    def create(self, spec):
        task = ResearchTask(uuid.uuid4().hex[:12], spec)
        data = jsonable(task)
        with self.db:
            self.db.execute("INSERT INTO tasks VALUES(?,?,?,?)", (
                task.id, json.dumps(spec, ensure_ascii=False), task.status, task.created_at))
        self.event(task.id, "created", {"spec_hash": digest(spec)})
        return data

    def get(self, task_id):
        row = self.db.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
        if row is None:
            raise ValueError("未知任务: " + task_id)
        result = dict(row)
        result["spec"] = json.loads(result["spec"])
        return result

    def list(self):
        return [dict(row) for row in self.db.execute(
            "SELECT id,status,created_at FROM tasks ORDER BY created_at DESC")]

    def event(self, task_id, kind, payload):
        with self.db:
            self.db.execute("INSERT INTO events(task_id,at,kind,payload) VALUES(?,?,?,?)",
                            (task_id, now(), kind, json.dumps(payload, ensure_ascii=False)))

    def events(self, task_id):
        return [{**dict(r), "payload": json.loads(r["payload"])} for r in self.db.execute(
            "SELECT * FROM events WHERE task_id=? ORDER BY seq", (task_id,))]

    def status(self, task_id, status):
        with self.db:
            self.db.execute("UPDATE tasks SET status=? WHERE id=?", (status, task_id))

    def stage(self, task_id, name):
        row = self.db.execute("SELECT payload FROM stages WHERE task_id=? AND name=?",
                              (task_id, name)).fetchone()
        return json.loads(row[0]) if row else None

    def save(self, task_id, name, payload):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO stages VALUES(?,?,?)",
                            (task_id, name, json.dumps(payload, ensure_ascii=False)))
        self.event(task_id, "checkpoint", {"stage": name})

    def invalidate(self, task_id, names):
        with self.db:
            self.db.executemany("DELETE FROM stages WHERE task_id=? AND name=?",
                                [(task_id, name) for name in names])

    def revise(self, task_id, spec, reason):
        with self.lock(task_id):
            return self._revise(task_id, spec, reason)

    def _revise(self, task_id, spec, reason):
        old = self.get(task_id)["spec"]
        changed = [k for k in set(old) | set(spec) if old.get(k) != spec.get(k)]
        if not changed:
            raise ValueError("配置没有变化")
        # Verification-only repair preserves paper parsing, retrieved evidence, API analysis.
        names = ["verify", "report", 'graph_workflow'] if set(changed) <= {"verification"} else [
            "ingest", "audit", "verify", "report", 'paper_links', 'evidence_search',
            'qa', 'qa_retrieval', 'qa_retrieval_attempt', 'qa_graph_input', 'qa_model_response', 'qa_raw', 'qa_validated', 'qa_config',
            'graph_workflow', 'graph_qa']
        with self.db:
            self.db.execute("UPDATE tasks SET spec=?,status='created' WHERE id=?",
                            (json.dumps(spec, ensure_ascii=False), task_id))
            self.db.executemany("DELETE FROM stages WHERE task_id=? AND name=?",
                                [(task_id, name) for name in names])
        self.event(task_id, "revision", {"reason": reason, "changed": changed,
                   "before": {k: old.get(k) for k in changed}, "after": {k: spec.get(k) for k in changed},
                   "invalidated": names})

    def task_dir(self, task_id):
        self.get(task_id)  # validate before constructing a filesystem path
        path = self.root / "tasks" / task_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    @contextmanager
    def lock(self, task_id):
        # OS releases the lock if a worker crashes. Supported on macOS/Linux.
        import fcntl
        with (self.task_dir(task_id) / "worker.lock").open("a") as handle:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("任务已有运行中的 worker；请等待当前步骤完成") from None
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def close(self):
        self.db.close()
