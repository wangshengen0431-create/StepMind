"""
StepMind（思辨学伴）SQLite 持久化层
表结构：
  - diagnose_sessions: 错题诊断会话与四态苏格拉底状态机进度
  - chat_messages: 每轮苏格拉底对话记录与防剧透触发状态
  - leakage_logs: 防剧透护栏拦截与安全重写审计日志
  - knowledge_mastery: 个人知识漏洞记忆（错误频次、错因分布、简化 BKT 掌握度）
  - variant_records: 同考点变式巩固题记录
"""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Dict, List, Optional

from config import DATA_DIR, DB_PATH


def now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def db_session():
    conn = get_connection()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    with db_session() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS diagnose_sessions (
                session_id TEXT PRIMARY KEY,
                subject TEXT NOT NULL,
                seed_problem_id TEXT DEFAULT '',
                problem_title TEXT NOT NULL DEFAULT '',
                problem_latex TEXT NOT NULL,
                student_steps_json TEXT NOT NULL DEFAULT '[]',
                first_error_step INTEGER NOT NULL DEFAULT 1,
                error_type TEXT NOT NULL DEFAULT 'CONCEPT_ERROR',
                error_summary TEXT NOT NULL DEFAULT '',
                knowledge_point_ids_json TEXT NOT NULL DEFAULT '[]',
                matched_kps_json TEXT NOT NULL DEFAULT '[]',
                hidden_context_json TEXT NOT NULL DEFAULT '{}',
                fsm_state TEXT NOT NULL DEFAULT 'S0_LOCATE',
                stuck_turns INTEGER NOT NULL DEFAULT 0,
                completed INTEGER NOT NULL DEFAULT 0,
                reflection_text TEXT NOT NULL DEFAULT '',
                leakage_blocked_count INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                fsm_state_before TEXT NOT NULL DEFAULT '',
                fsm_state_after TEXT NOT NULL DEFAULT '',
                guardrail_triggered INTEGER NOT NULL DEFAULT 0,
                guardrail_reason TEXT NOT NULL DEFAULT '',
                raw_draft TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES diagnose_sessions(session_id) ON DELETE CASCADE
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS leakage_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                fsm_state TEXT NOT NULL,
                student_message TEXT NOT NULL DEFAULT '',
                raw_output TEXT NOT NULL,
                safe_output TEXT NOT NULL,
                matched_rules_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS knowledge_mastery (
                kp_id TEXT PRIMARY KEY,
                subject TEXT NOT NULL,
                chapter TEXT NOT NULL,
                topic TEXT NOT NULL,
                source_ref TEXT NOT NULL,
                mastery_score REAL NOT NULL DEFAULT 0.50,
                error_count INTEGER NOT NULL DEFAULT 0,
                mastered_count INTEGER NOT NULL DEFAULT 0,
                error_types_json TEXT NOT NULL DEFAULT '{}',
                last_practiced_at TEXT NOT NULL DEFAULT ''
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS variant_records (
                id TEXT PRIMARY KEY,
                session_id TEXT DEFAULT '',
                kp_id TEXT NOT NULL,
                subject TEXT NOT NULL,
                topic TEXT NOT NULL,
                problem_latex TEXT NOT NULL,
                hint TEXT NOT NULL,
                answer_latex TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS custom_knowledge_chunks (
                id TEXT PRIMARY KEY,
                subject TEXT NOT NULL,
                chapter TEXT NOT NULL DEFAULT '自定义讲义',
                topic TEXT NOT NULL,
                source_ref TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )

    seed_knowledge_mastery()


def seed_knowledge_mastery() -> None:
    """Idempotently seed all knowledge points from data/seed_knowledge_base.json."""
    kb_path = DATA_DIR / "seed_knowledge_base.json"
    if not kb_path.exists():
        return
    kbs = json.loads(kb_path.read_text(encoding="utf-8"))
    with db_session() as conn:
        for kp in kbs:
            conn.execute(
                """
                INSERT OR IGNORE INTO knowledge_mastery (
                    kp_id, subject, chapter, topic, source_ref,
                    mastery_score, error_count, mastered_count, error_types_json, last_practiced_at
                ) VALUES (?, ?, ?, ?, ?, 0.55, 0, 0, '{}', '')
                """,
                (
                    kp["id"],
                    kp["subject"],
                    kp["chapter"],
                    kp["topic"],
                    kp["source_ref"],
                ),
            )


def get_session_record(session_id: str) -> Optional[Dict[str, Any]]:
    with db_session() as conn:
        row = conn.execute(
            "SELECT * FROM diagnose_sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
    if not row:
        return None
    d = dict(row)
    d["student_steps"] = json.loads(d.pop("student_steps_json") or "[]")
    d["knowledge_point_ids"] = json.loads(d.pop("knowledge_point_ids_json") or "[]")
    d["matched_kps"] = json.loads(d.pop("matched_kps_json") or "[]")
    d["hidden_context"] = json.loads(d.pop("hidden_context_json") or "{}")
    d["completed"] = bool(d["completed"])
    return d


def get_session_messages(session_id: str) -> List[Dict[str, Any]]:
    with db_session() as conn:
        rows = conn.execute(
            "SELECT * FROM chat_messages WHERE session_id = ? ORDER BY id ASC",
            (session_id,),
        ).fetchall()
    out = []
    for r in rows:
        item = dict(r)
        item["guardrail_triggered"] = bool(item["guardrail_triggered"])
        out.append(item)
    return out


def insert_chat_message(
    session_id: str,
    role: str,
    content: str,
    fsm_state_before: str = "",
    fsm_state_after: str = "",
    guardrail_triggered: bool = False,
    guardrail_reason: str = "",
    raw_draft: str = "",
) -> None:
    with db_session() as conn:
        conn.execute(
            """
            INSERT INTO chat_messages (
                session_id, role, content, fsm_state_before, fsm_state_after,
                guardrail_triggered, guardrail_reason, raw_draft, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                role,
                content,
                fsm_state_before,
                fsm_state_after,
                1 if guardrail_triggered else 0,
                guardrail_reason,
                raw_draft,
                now_iso(),
            ),
        )


def get_session_leakage_logs(session_id: str) -> List[Dict[str, Any]]:
    with db_session() as conn:
        rows = conn.execute(
            "SELECT * FROM leakage_logs WHERE session_id = ? ORDER BY id ASC",
            (session_id,),
        ).fetchall()
    out = []
    for r in rows:
        item = dict(r)
        item["matched_rules"] = json.loads(item.pop("matched_rules_json") or "[]")
        out.append(item)
    return out


def list_custom_knowledge_chunks() -> List[Dict[str, Any]]:
    with db_session() as conn:
        rows = conn.execute(
            "SELECT * FROM custom_knowledge_chunks ORDER BY created_at DESC, id ASC"
        ).fetchall()
    return [dict(r) for r in rows]


def insert_custom_knowledge_chunks(chunks: List[Dict[str, Any]]) -> int:
    if not chunks:
        return 0
    ts = now_iso()
    with db_session() as conn:
        for ch in chunks:
            conn.execute(
                """
                INSERT INTO custom_knowledge_chunks (
                    id, subject, chapter, topic, source_ref, content, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ch["id"],
                    ch["subject"],
                    ch.get("chapter") or "自定义课程讲义",
                    ch["topic"],
                    ch["source_ref"],
                    ch["content"],
                    ts,
                ),
            )
    return len(chunks)


def log_leakage_interception(
    session_id: str,
    fsm_state: str,
    student_message: str,
    raw_output: str,
    safe_output: str,
    matched_rules: List[str],
) -> None:
    with db_session() as conn:
        conn.execute(
            """
            INSERT INTO leakage_logs (
                session_id, fsm_state, student_message, raw_output, safe_output,
                matched_rules_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                fsm_state,
                student_message,
                raw_output,
                safe_output,
                json.dumps(matched_rules, ensure_ascii=False),
                now_iso(),
            ),
        )
        conn.execute(
            """
            UPDATE diagnose_sessions
            SET leakage_blocked_count = leakage_blocked_count + 1, updated_at = ?
            WHERE session_id = ?
            """,
            (now_iso(), session_id),
        )
