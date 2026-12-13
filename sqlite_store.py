"""SQLite persistence layer for experiments, datasets, and audit logs."""
from __future__ import annotations
import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

class SQLiteStore:
    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._init_tables()

    def _init_tables(self) -> None:
        cur = self.conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS experiments (
                experiment_id TEXT PRIMARY KEY,
                benchmark TEXT NOT NULL,
                model_id TEXT NOT NULL,
                dataset_id TEXT NOT NULL,
                seed INTEGER NOT NULL,
                status TEXT NOT NULL,
                experiment_hash TEXT NOT NULL,
                result_hash TEXT NOT NULL,
                created_at TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                action TEXT NOT NULL,
                resource_id TEXT NOT NULL,
                details TEXT NOT NULL
            )
            """
        )
        self.conn.commit()

    def save_experiment(self, record: Dict[str, Any]) -> None:
        # Never silently overwrite an existing experiment ID
        cur = self.conn.cursor()
        cur.execute(
            """
            INSERT INTO experiments (
                experiment_id, benchmark, model_id, dataset_id, seed, status,
                experiment_hash, result_hash, created_at, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["experiment_id"],
                record["benchmark"],
                record["model_id"],
                record["dataset_id"],
                int(record["seed"]),
                record["status"],
                record["experiment_hash"],
                record["result_hash"],
                record["created_at"],
                json.dumps(record),
            ),
        )
        self.conn.commit()

    def list_experiments(self) -> List[Dict[str, Any]]:
        cur = self.conn.cursor()
        cur.execute("SELECT payload_json FROM experiments ORDER BY created_at DESC")
        return [json.loads(row[0]) for row in cur.fetchall()]

    def get_experiment(self, experiment_id: str) -> Optional[Dict[str, Any]]:
        cur = self.conn.cursor()
        cur.execute("SELECT payload_json FROM experiments WHERE experiment_id = ?", (experiment_id,))
        row = cur.fetchone()
        return json.loads(row[0]) if row else None

    def log_audit(self, timestamp: str, action: str, resource_id: str, details: str) -> None:
        cur = self.conn.cursor()
        cur.execute(
            "INSERT INTO audit_logs (timestamp, action, resource_id, details) VALUES (?, ?, ?, ?)",
            (timestamp, action, resource_id, details),
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()
