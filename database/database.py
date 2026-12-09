"""SQLite persistence for shopping history, feedback, and review shadow audits."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from config import DATABASE_NAME


class ShoppingDatabase:
    """Small SQLite repository with backwards-compatible schema migrations."""

    HISTORY_COLUMNS = {
        "query_text": "TEXT",
        "product_title": "TEXT",
        "product_link": "TEXT",
        "real_link": "TEXT",
        "review_fetch_status": "TEXT",
        "review_result": "TEXT",
        "review_trust_score": "REAL",
        "review_suspicious_probability": "REAL",
        "user_feedback": "TEXT DEFAULT 'NONE'",
        "feedback_note": "TEXT",
        "value_breakdown_json": "TEXT",
        "updated_at": "TIMESTAMP",
    }

    def __init__(self, database_name: str | Path | None = None):
        self.database_name = str(database_name or DATABASE_NAME)
        Path(self.database_name).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.database_name)
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.cursor = self.conn.cursor()
        self.create_tables()

    def _ensure_history_columns(self) -> None:
        existing = {
            str(row[1])
            for row in self.cursor.execute("PRAGMA table_info(search_history)")
        }
        for column, definition in self.HISTORY_COLUMNS.items():
            if column not in existing:
                self.cursor.execute(
                    f"ALTER TABLE search_history ADD COLUMN {column} {definition}"
                )

        # Legacy rows stored the query in product_name. Preserve that history while
        # giving all new code an explicit query_text field.
        self.cursor.execute(
            """
            UPDATE search_history
            SET query_text = product_name
            WHERE query_text IS NULL OR TRIM(query_text) = ''
            """
        )
        self.cursor.execute(
            """
            UPDATE search_history
            SET user_feedback = 'NONE'
            WHERE user_feedback IS NULL OR TRIM(user_feedback) = ''
            """
        )

    def create_tables(self) -> None:
        self.cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS search_history(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                product_name TEXT,
                store TEXT,
                price REAL,
                rating REAL,
                reviews INTEGER,
                delivery TEXT,
                deal_score REAL,
                ai_prediction TEXT,
                confidence REAL,
                query_text TEXT,
                product_title TEXT,
                product_link TEXT,
                real_link TEXT,
                review_fetch_status TEXT,
                review_result TEXT,
                review_trust_score REAL,
                review_suspicious_probability REAL,
                user_feedback TEXT DEFAULT 'NONE',
                feedback_note TEXT,
                value_breakdown_json TEXT,
                searched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP
            )
            """
        )
        self._ensure_history_columns()
        self.cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS review_shadow_events(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                search_history_id INTEGER,
                query_text TEXT NOT NULL,
                product_title TEXT NOT NULL,
                store TEXT,
                recommendation TEXT,
                fetch_status TEXT NOT NULL,
                result TEXT NOT NULL,
                reviews_retrieved INTEGER DEFAULT 0,
                reviews_analyzed INTEGER DEFAULT 0,
                coverage TEXT,
                language_coverage TEXT,
                trust_score REAL,
                suspicious_probability REAL,
                reasons_json TEXT NOT NULL DEFAULT '[]',
                recommendation_changed INTEGER NOT NULL DEFAULT 0,
                observed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(search_history_id)
                    REFERENCES search_history(id) ON DELETE SET NULL
            )
            """
        )
        self.cursor.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_search_history_searched_at
            ON search_history(searched_at DESC, id DESC)
            """
        )
        self.cursor.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_review_shadow_observed_at
            ON review_shadow_events(observed_at DESC, id DESC)
            """
        )
        self.cursor.execute(
            """CREATE TABLE IF NOT EXISTS product_risk_features(
                provider TEXT NOT NULL,
                product_id TEXT NOT NULL,
                bundle_json TEXT NOT NULL,
                PRIMARY KEY(provider, product_id)
            )"""
        )
        self.cursor.execute(
            """CREATE TABLE IF NOT EXISTS product_risk_partial_features(
                provider TEXT NOT NULL,
                product_id TEXT NOT NULL,
                evidence_json TEXT NOT NULL,
                observed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY(provider, product_id)
            )"""
        )
        self.cursor.execute(
            """CREATE TABLE IF NOT EXISTS product_risk_events(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                search_history_id INTEGER,
                provider TEXT NOT NULL,
                product_id TEXT,
                result_json TEXT NOT NULL,
                observed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(search_history_id) REFERENCES search_history(id) ON DELETE SET NULL
            )"""
        )
        self.cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_product_risk_identity "
            "ON product_risk_events(provider, product_id, id DESC)"
        )
        self.conn.commit()

    def save_product_risk_features(self, bundle: dict[str, Any]) -> None:
        """Called only by the local, validated evidence importer."""
        with self.conn:
            self.conn.execute(
                "INSERT INTO product_risk_features(provider, product_id, bundle_json) "
                "VALUES(?,?,?) ON CONFLICT(provider,product_id) DO UPDATE SET bundle_json=excluded.bundle_json",
                (bundle["provider"], bundle["product_id"], json.dumps(bundle, allow_nan=False)),
            )

    def get_product_risk_features(self, provider: str, product_id: str) -> dict | None:
        row = self.conn.execute(
            "SELECT bundle_json FROM product_risk_features WHERE provider=? AND product_id=?",
            (provider, product_id),
        ).fetchone()
        return json.loads(row[0]) if row else None

    def save_product_risk_partial_features(self, evidence: dict[str, Any]) -> None:
        """Persist observed live subsets separately from inference-ready vectors."""
        with self.conn:
            self.conn.execute(
                "INSERT INTO product_risk_partial_features(provider,product_id,evidence_json,observed_at) "
                "VALUES(?,?,?,CURRENT_TIMESTAMP) ON CONFLICT(provider,product_id) DO UPDATE SET "
                "evidence_json=excluded.evidence_json, observed_at=CURRENT_TIMESTAMP",
                (evidence["provider"], evidence["product_id"],
                 json.dumps(evidence, allow_nan=False)),
            )

    def get_product_risk_partial_features(self, provider: str, product_id: str) -> dict | None:
        row = self.conn.execute(
            "SELECT evidence_json,observed_at FROM product_risk_partial_features "
            "WHERE provider=? AND product_id=?",
            (provider, product_id),
        ).fetchone()
        if not row:
            return None
        evidence = json.loads(row[0])
        evidence.setdefault("observed_at", row[1])
        return evidence

    def save_product_risk_event(self, result: dict, search_history_id: int | None = None) -> int:
        with self.conn:
            cursor = self.conn.execute(
                "INSERT INTO product_risk_events(search_history_id,provider,product_id,result_json) VALUES(?,?,?,?)",
                (search_history_id, result["provider"], result.get("product_id"),
                 json.dumps(result, allow_nan=False)),
            )
        return int(cursor.lastrowid)

    def get_product_risk_events(self, limit: int = 100) -> list[dict]:
        rows = self.conn.execute(
            "SELECT id,search_history_id,result_json,observed_at FROM product_risk_events ORDER BY id DESC LIMIT ?",
            (max(1, min(int(limit), 500)),),
        ).fetchall()
        return [{"id": row[0], "search_history_id": row[1], "result": json.loads(row[2]),
                 "observed_at": row[3]} for row in rows]

    def save_search(
        self,
        product_name: str,
        store: str | None,
        price: float,
        rating: float,
        reviews: int,
        delivery: str | None,
        deal_score: float,
        ai_prediction: str,
        confidence: float = 0,
        *,
        query_text: str | None = None,
        product_title: str | None = None,
        product_link: str | None = None,
        real_link: str | None = None,
        review_fetch_status: str | None = None,
        review_result: str | None = None,
        review_trust_score: float | None = None,
        review_suspicious_probability: float | None = None,
        value_breakdown: dict[str, Any] | None = None,
    ) -> int:
        breakdown_json = (
            json.dumps(value_breakdown, allow_nan=False)
            if value_breakdown is not None
            else None
        )
        self.cursor.execute(
            """
            INSERT INTO search_history(
                product_name,
                store,
                price,
                rating,
                reviews,
                delivery,
                deal_score,
                ai_prediction,
                confidence,
                query_text,
                product_title,
                product_link,
                real_link,
                review_fetch_status,
                review_result,
                review_trust_score,
                review_suspicious_probability,
                value_breakdown_json,
                user_feedback
            )
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'NONE')
            """,
            (
                product_name,
                store,
                price,
                rating,
                reviews,
                delivery,
                deal_score,
                ai_prediction,
                confidence,
                query_text or product_name,
                product_title,
                product_link,
                real_link,
                review_fetch_status,
                review_result,
                review_trust_score,
                review_suspicious_probability,
                breakdown_json,
            ),
        )
        self.conn.commit()
        return int(self.cursor.lastrowid)

    def save_review_shadow_event(
        self,
        *,
        search_history_id: int | None,
        query_text: str,
        product_title: str,
        store: str | None,
        recommendation: str,
        shadow: dict[str, Any],
        recommendation_changed: bool = False,
    ) -> int:
        self.cursor.execute(
            """
            INSERT INTO review_shadow_events(
                search_history_id,
                query_text,
                product_title,
                store,
                recommendation,
                fetch_status,
                result,
                reviews_retrieved,
                reviews_analyzed,
                coverage,
                language_coverage,
                trust_score,
                suspicious_probability,
                reasons_json,
                recommendation_changed
            )
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                search_history_id,
                query_text,
                product_title,
                store,
                recommendation,
                str(shadow.get("fetch_status") or "ERROR"),
                str(shadow.get("result") or "UNAVAILABLE"),
                int(shadow.get("reviews_retrieved") or 0),
                int(shadow.get("reviews_analyzed") or 0),
                str(shadow.get("coverage") or "NONE"),
                shadow.get("language_coverage"),
                shadow.get("trust_score"),
                shadow.get("suspicious_probability"),
                json.dumps(shadow.get("reasons") or [], ensure_ascii=False),
                int(bool(recommendation_changed)),
            ),
        )
        self.conn.commit()
        return int(self.cursor.lastrowid)

    @staticmethod
    def _row_to_dict(
        cursor: sqlite3.Cursor,
        row: tuple[Any, ...] | None,
    ) -> dict[str, Any] | None:
        if row is None:
            return None
        columns = [description[0] for description in cursor.description]
        return dict(zip(columns, row))

    def get_history(self) -> list[tuple[Any, ...]]:
        self.cursor.execute(
            "SELECT * FROM search_history ORDER BY searched_at DESC, id DESC"
        )
        return self.cursor.fetchall()

    def get_history_records(self, limit: int = 50) -> list[dict[str, Any]]:
        safe_limit = max(1, min(int(limit), 200))
        self.cursor.execute(
            """
            SELECT
                id,
                product_name,
                query_text,
                product_title,
                store,
                price,
                rating,
                reviews,
                delivery,
                deal_score,
                ai_prediction,
                confidence,
                product_link,
                real_link,
                review_fetch_status,
                review_result,
                review_trust_score,
                review_suspicious_probability,
                user_feedback,
                feedback_note,
                searched_at,
                updated_at
            FROM search_history
            ORDER BY searched_at DESC, id DESC
            LIMIT ?
            """,
            (safe_limit,),
        )
        columns = [description[0] for description in self.cursor.description]
        return [dict(zip(columns, row)) for row in self.cursor.fetchall()]

    def get_history_record(self, record_id: int) -> dict[str, Any] | None:
        self.cursor.execute(
            "SELECT * FROM search_history WHERE id = ?",
            (int(record_id),),
        )
        return self._row_to_dict(self.cursor, self.cursor.fetchone())

    def update_history_feedback(
        self,
        record_id: int,
        *,
        feedback: str,
        note: str | None = None,
    ) -> dict[str, Any] | None:
        self.cursor.execute(
            """
            UPDATE search_history
            SET user_feedback = ?, feedback_note = ?, updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (feedback, note, int(record_id)),
        )
        if self.cursor.rowcount == 0:
            return None
        self.conn.commit()
        return self.get_history_record(record_id)

    def delete_history_record(self, record_id: int) -> bool:
        self.cursor.execute(
            "DELETE FROM search_history WHERE id = ?",
            (int(record_id),),
        )
        deleted = self.cursor.rowcount > 0
        self.conn.commit()
        return deleted

    def delete_history(self) -> int:
        self.cursor.execute("DELETE FROM search_history")
        deleted = max(0, int(self.cursor.rowcount))
        self.conn.commit()
        return deleted

    def get_review_shadow_events(self, limit: int = 100) -> list[dict[str, Any]]:
        safe_limit = max(1, min(int(limit), 500))
        self.cursor.execute(
            """
            SELECT
                id,
                search_history_id,
                query_text,
                product_title,
                store,
                recommendation,
                fetch_status,
                result,
                reviews_retrieved,
                reviews_analyzed,
                coverage,
                language_coverage,
                trust_score,
                suspicious_probability,
                reasons_json,
                recommendation_changed,
                observed_at
            FROM review_shadow_events
            ORDER BY observed_at DESC, id DESC
            LIMIT ?
            """,
            (safe_limit,),
        )
        columns = [description[0] for description in self.cursor.description]
        records = []
        for row in self.cursor.fetchall():
            record = dict(zip(columns, row))
            try:
                record["reasons"] = json.loads(record.pop("reasons_json") or "[]")
            except (TypeError, json.JSONDecodeError):
                record["reasons"] = ["Stored diagnostic reason parse nahi ho saka."]
            record["recommendation_changed"] = bool(
                record.get("recommendation_changed")
            )
            records.append(record)
        return records

    def get_feedback_stats(
        self,
        *,
        min_rows: int = 20,
        min_queries: int = 3,
    ) -> dict[str, Any]:
        total_searches = int(
            self.conn.execute("SELECT COUNT(*) FROM search_history").fetchone()[0]
        )
        rows = self.conn.execute(
            """
            SELECT user_feedback, COUNT(*)
            FROM search_history
            WHERE user_feedback IN ('HELPFUL', 'NOT_HELPFUL', 'INCORRECT')
            GROUP BY user_feedback
            """
        ).fetchall()
        counts = {"HELPFUL": 0, "NOT_HELPFUL": 0, "INCORRECT": 0}
        for feedback, count in rows:
            counts[str(feedback)] = int(count)
        unique_queries = int(
            self.conn.execute(
                """
                SELECT COUNT(DISTINCT LOWER(TRIM(COALESCE(NULLIF(query_text, ''), product_name, ''))))
                FROM search_history
                WHERE user_feedback IN ('HELPFUL', 'NOT_HELPFUL', 'INCORRECT')
                """
            ).fetchone()[0]
        )
        labeled_rows = sum(counts.values())
        positives = counts["HELPFUL"]
        negatives = counts["NOT_HELPFUL"] + counts["INCORRECT"]
        missing: list[str] = []
        if labeled_rows < min_rows:
            missing.append(f"Need {min_rows - labeled_rows} more rating(s)")
        if unique_queries < min_queries:
            missing.append(f"Need {min_queries - unique_queries} more distinct query/queries")
        if positives == 0:
            missing.append("Need at least 1 'Helpful' rating")
        if negatives == 0:
            missing.append("Need at least 1 'Not helpful' or 'Wrong match' rating")
        return {
            "total_searches": total_searches,
            "labeled_rows": labeled_rows,
            "helpful_count": counts["HELPFUL"],
            "not_helpful_count": counts["NOT_HELPFUL"],
            "incorrect_count": counts["INCORRECT"],
            "unique_queries": unique_queries,
            "min_rows_required": min_rows,
            "min_queries_required": min_queries,
            "ready_to_train": not missing,
            "missing_requirements": missing,
        }

    def close(self) -> None:
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
