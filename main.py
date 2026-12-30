"""
StepMind（思辨学伴）FastAPI 主入口（默认端口 8000）
提供多模态错题诊断、四态苏格拉底引导、防剧透护栏审计、个人知识漏洞记忆、
同考点变式题生成及可打印个人诊断报告接口。
"""
import html
import json
import uuid
from typing import Any, Dict

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from config import EVAL_DIR, STATIC_DIR, settings
from database import (
    db_session,
    get_session_leakage_logs,
    get_session_messages,
    get_session_record,
    init_db,
    insert_chat_message,
    insert_custom_knowledge_chunks,
    log_leakage_interception,
    now_iso,
)
from models import ChatRequest, DiagnoseRequest, KBUploadRequest, VariantRequest
from services.diagnostic_engine import ERROR_TYPE_LABELS, diagnose_problem
from services.leakage_guard import inspect_and_rewrite
from services.memory_service import (
    generate_variant_problem,
    get_memory_profile,
    record_diagnosis_error,
    record_reflection_mastery,
)
from services.rag_retriever import chunk_lecture_text, retriever
from services.socratic_fsm import process_socratic_turn
from services.vlm_parser import load_seed_problems, parse_multimodal_input

app = FastAPI(
    title="StepMind（思辨学伴）API",
    description="多模态高数/大物步骤级错因诊断、四态苏格拉底状态机与防剧透护栏系统",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup() -> None:
    init_db()
    retriever.reload()


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_home():
    idx = STATIC_DIR / "index.html"
    if idx.exists():
        return FileResponse(str(idx))
    return HTMLResponse("<h1>StepMind 思辨学伴</h1><p>static/index.html not found.</p>")


@app.get("/api/health", tags=["系统状态"])
def api_health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": "StepMind 思辨学伴",
        "mode": settings.run_mode,
        "demo_mode": settings.demo_mode,
        "reasoning_model": settings.reasoning_model if not settings.demo_mode else "offline-demo-engine",
        "vlm_model": settings.vlm_model if settings.vlm_live_enabled else "offline-vlm-mock",
        "kb_count": len(retriever.docs),
        "seed_problems_count": len(load_seed_problems()),
        "port": settings.port,
        "time": now_iso(),
    }


@app.get("/api/seed-problems", tags=["示例错题"])
def api_seed_problems():
    seeds = load_seed_problems()
    return [
        {
            "id": p["id"],
            "subject": p["subject"],
            "title": p["title"],
            "problem_latex": p["problem_latex"],
            "student_steps": p["student_steps"],
            "step_count": len(p["student_steps"]),
        }
        for p in seeds
    ]


@app.post("/api/diagnose", tags=["错题诊断与苏格拉底引导"])
def api_diagnose(req: DiagnoseRequest):
    parsed = parse_multimodal_input(
        subject=req.subject,
        problem_text=req.problem_text,
        student_work=req.student_work,
        student_steps=req.student_steps,
        problem_image_base64=req.problem_image_base64,
        student_image_base64=req.student_image_base64,
        seed_problem_id=req.seed_problem_id,
    )
    diag = diagnose_problem(
        subject=parsed["subject"],
        problem_latex=parsed["problem_latex"],
        student_steps=parsed["student_steps"],
    )

    # Gate the initial S0_LOCATE message through Leakage Guard as well
    s0_guard = inspect_and_rewrite(
        draft_text=diag["s0_initial_message"],
        fsm_state="S0_LOCATE",
        hidden_context=diag["hidden_context"],
        first_error_step=diag["first_error_step"],
        completed=False,
    )

    session_id = f"sm-{uuid.uuid4().hex[:10]}"
    ts = now_iso()
    with db_session() as conn:
        conn.execute(
            """
            INSERT INTO diagnose_sessions (
                session_id, subject, seed_problem_id, problem_title, problem_latex,
                student_steps_json, first_error_step, error_type, error_summary,
                knowledge_point_ids_json, matched_kps_json, hidden_context_json,
                fsm_state, stuck_turns, completed, reflection_text,
                leakage_blocked_count, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'S0_LOCATE', 0, 0, '', 0, ?, ?)
            """,
            (
                session_id,
                parsed["subject"],
                parsed.get("seed_problem_id", ""),
                parsed["title"],
                parsed["problem_latex"],
                json.dumps(parsed["student_steps"], ensure_ascii=False),
                diag["first_error_step"],
                diag["error_type"],
                diag["error_summary"],
                json.dumps(diag["knowledge_point_ids"], ensure_ascii=False),
                json.dumps(diag["matched_kps"], ensure_ascii=False),
                json.dumps(diag["hidden_context"], ensure_ascii=False),
                ts,
                ts,
            ),
        )

    insert_chat_message(
        session_id=session_id,
        role="assistant",
        content=s0_guard["safe_text"],
        fsm_state_before="INIT",
        fsm_state_after="S0_LOCATE",
        guardrail_triggered=s0_guard["triggered"],
        guardrail_reason=",".join(s0_guard["matched_rules"]),
        raw_draft=s0_guard["raw_text"] if s0_guard["triggered"] else "",
    )
    if s0_guard["triggered"]:
        log_leakage_interception(
            session_id=session_id,
            fsm_state="S0_LOCATE",
            student_message="[INIT_DIAGNOSE]",
            raw_output=s0_guard["raw_text"],
            safe_output=s0_guard["safe_text"],
            matched_rules=s0_guard["matched_rules"],
        )

    record_diagnosis_error(diag["knowledge_point_ids"], diag["error_type"])

    return {
        "session_id": session_id,
        "subject": parsed["subject"],
        "title": parsed["title"],
        "problem_latex": parsed["problem_latex"],
        "student_steps": parsed["student_steps"],
        "first_error_step": diag["first_error_step"],
        "error_type": diag["error_type"],
        "error_type_label": diag["error_type_label"],
        "error_summary": diag["error_summary"],
        "knowledge_point_ids": diag["knowledge_point_ids"],
        "matched_kps": diag["matched_kps"],
        "source_ref": diag["source_ref"],
        "fsm_state": "S0_LOCATE",
        "stuck_turns": 0,
        "completed": False,
        "initial_reply": s0_guard["safe_text"],
        "guardrail_triggered": s0_guard["triggered"],
        "parser_mode": parsed["parser_mode"],
        "parser_note": parsed["parser_note"],
        "engine_used": diag["engine_used"],
    }


@app.post("/api/chat", tags=["错题诊断与苏格拉底引导"])
def api_chat(req: ChatRequest):
    sess = get_session_record(req.session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="未找到对应的诊断会话 session_id")

    history = get_session_messages(req.session_id)
    was_completed = bool(sess["completed"])

    turn = process_socratic_turn(sess, req.message, history)

    insert_chat_message(
        session_id=req.session_id,
        role="user",
        content=req.message,
        fsm_state_before=turn["fsm_state_before"],
        fsm_state_after=turn["fsm_state"],
    )
    insert_chat_message(
        session_id=req.session_id,
        role="assistant",
        content=turn["reply"],
        fsm_state_before=turn["fsm_state_before"],
        fsm_state_after=turn["fsm_state"],
        guardrail_triggered=turn["guardrail_triggered"],
        guardrail_reason=",".join(turn["guardrail_rules"]),
        raw_draft=turn["raw_draft"] if turn["guardrail_triggered"] else "",
    )

    if turn["guardrail_triggered"]:
        log_leakage_interception(
            session_id=req.session_id,
            fsm_state=turn["fsm_state"],
            student_message=req.message,
            raw_output=turn["raw_draft"],
            safe_output=turn["reply"],
            matched_rules=turn["guardrail_rules"],
        )

    with db_session() as conn:
        conn.execute(
            """
            UPDATE diagnose_sessions
            SET fsm_state = ?, stuck_turns = ?, completed = ?, reflection_text = ?, updated_at = ?
            WHERE session_id = ?
            """,
            (
                turn["fsm_state"],
                turn["stuck_turns"],
                1 if turn["completed"] else 0,
                turn["reflection_text"],
                now_iso(),
                req.session_id,
            ),
        )

    if turn["completed"] and not was_completed:
        record_reflection_mastery(sess["knowledge_point_ids"])

    return {
        "session_id": req.session_id,
        "fsm_state_before": turn["fsm_state_before"],
        "fsm_state": turn["fsm_state"],
        "stuck_turns": turn["stuck_turns"],
        "completed": turn["completed"],
        "shallow_reflection_rejected": turn.get("shallow_reflection_rejected", False),
        "guardrail_triggered": turn["guardrail_triggered"],
        "guardrail_rules": turn["guardrail_rules"],
        "reply": turn["reply"],
        "full_solution_latex": turn["full_solution_latex"],
        "reflection_text": turn["reflection_text"],
    }


@app.get("/api/sessions/{session_id}", tags=["错题诊断与苏格拉底引导"])
def api_get_session(session_id: str):
    sess = get_session_record(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="未找到对应的历史诊断会话")
    messages = get_session_messages(session_id)
    leak_logs = get_session_leakage_logs(session_id)
    hidden = sess.get("hidden_context") or {}
    return {
        "session_id": sess["session_id"],
        "subject": sess["subject"],
        "seed_problem_id": sess.get("seed_problem_id", ""),
        "title": sess["problem_title"],
        "problem_latex": sess["problem_latex"],
        "student_steps": sess["student_steps"],
        "first_error_step": sess["first_error_step"],
        "error_type": sess["error_type"],
        "error_type_label": ERROR_TYPE_LABELS.get(sess["error_type"], sess["error_type"]),
        "error_summary": sess["error_summary"],
        "knowledge_point_ids": sess["knowledge_point_ids"],
        "matched_kps": sess["matched_kps"],
        "source_ref": hidden.get("source_ref") or (sess["matched_kps"][0]["source_ref"] if sess["matched_kps"] else ""),
        "fsm_state": sess["fsm_state"],
        "stuck_turns": sess["stuck_turns"],
        "completed": sess["completed"],
        "reflection_text": sess["reflection_text"],
        "leakage_blocked_count": sess["leakage_blocked_count"],
        "full_solution_latex": hidden.get("full_solution_latex") if sess["completed"] else None,
        "messages": messages,
        "leakage_logs": leak_logs,
        "created_at": sess["created_at"],
    }


@app.get("/api/kb/list", tags=["动态课程知识库 RAG"])
def api_kb_list():
    return retriever.list_all()


@app.post("/api/kb/upload", tags=["动态课程知识库 RAG"])
def api_kb_upload(req: KBUploadRequest):
    ref = req.source_ref.strip() or (f"用户讲义《{req.filename}》" if req.filename else f"用户讲义《{req.title}》")
    chunks = chunk_lecture_text(
        raw_text=req.content,
        subject=req.subject,
        source_ref=ref,
        default_topic=req.title or (req.filename or "自定义课程讲义"),
    )
    if not chunks:
        raise HTTPException(status_code=400, detail="未能从输入文本中切分出有效知识段落")
    added = insert_custom_knowledge_chunks(chunks)
    retriever.reload()
    return {
        "added_chunks": added,
        "kb_count": len(retriever.docs),
        "chunks": chunks,
    }


@app.get("/api/memory/profile", tags=["个人知识漏洞记忆"])
def api_memory_profile():
    return get_memory_profile()


@app.post("/api/memory/variant", tags=["个人知识漏洞记忆"])
def api_memory_variant(req: VariantRequest):
    return generate_variant_problem(
        kp_id=req.kp_id,
        session_id=req.session_id,
        subject=req.subject,
    )


@app.get("/api/benchmark", tags=["防剧透与准确率评测"])
def api_benchmark():
    report_path = EVAL_DIR / "benchmark_report.json"
    with db_session() as conn:
        logs = [
            dict(r)
            for r in conn.execute(
                "SELECT id, session_id, fsm_state, student_message, matched_rules_json, created_at "
                "FROM leakage_logs ORDER BY id DESC LIMIT 20"
            ).fetchall()
        ]
    for lg in logs:
        lg["matched_rules"] = json.loads(lg.pop("matched_rules_json") or "[]")

    if not report_path.exists():
        return {"exists": False, "report": None, "recent_leakage_logs": logs}
    return {
        "exists": True,
        "report": json.loads(report_path.read_text(encoding="utf-8")),
        "recent_leakage_logs": logs,
    }


@app.get("/api/report/notebook", response_class=HTMLResponse, tags=["诊断与复盘报告"])
def api_report_notebook():
    """汇总全部薄弱知识点、错因分布、历史错题与个人复盘口诀的可打印考前错题本。"""
    prof = get_memory_profile()
    with db_session() as conn:
        s_rows = conn.execute(
            "SELECT * FROM diagnose_sessions ORDER BY created_at DESC LIMIT 40"
        ).fetchall()

    kp_rows_html = []
    for k in prof["knowledge_points"]:
        pct = k["mastery_pct"]
        col = "#dc2626" if pct < 45 else ("#d97706" if pct < 70 else "#059669")
        kp_rows_html.append(
            f"<tr><td><b>{html.escape(k['topic'])}</b><br><span style='font-size:11px;color:#64748b'>{html.escape(k['source_ref'])}</span></td>"
            f"<td>{html.escape(k['subject'])}</td>"
            f"<td><span style='color:{col};font-weight:700'>{pct}%</span></td>"
            f"<td>{k['error_count']} / {k['mastered_count']}</td></tr>"
        )

    dist = prof.get("error_type_distribution") or {}
    dist_html = (
        " ｜ ".join(f"<b>{html.escape(ERROR_TYPE_LABELS.get(k, k))}</b>：{v} 次" for k, v in sorted(dist.items(), key=lambda x: -x[1]))
        if dist
        else "暂无错因累计记录"
    )

    mistakes_html = []
    for idx, r in enumerate(s_rows, start=1):
        steps = json.loads(r["student_steps_json"] or "[]")
        hidden = json.loads(r["hidden_context_json"] or "{}")
        err_step = int(r["first_error_step"])
        err_line = steps[err_step - 1] if 1 <= err_step <= len(steps) else ""
        err_label = ERROR_TYPE_LABELS.get(r["error_type"], r["error_type"])
        completed = bool(r["completed"])
        refl = r["reflection_text"] or "（尚未完成 S3 复盘口诀）"
        sol_line = (
            f"<div class='sol'><b>✅ 标准解析：</b>{html.escape(hidden.get('full_solution_latex', ''))}</div>"
            if completed
            else "<div class='locked'>🔒 尚未完成 S3 复盘总结，暂未解锁完整解析</div>"
        )
        mistakes_html.append(
            f"<div class='mistake-card'>"
            f"<div class='m-hd'><b>#{idx} [{html.escape(r['subject'])}] {html.escape(r['problem_title'])}</b>"
            f"<span class='m-tag'>{html.escape(err_label)} · Step {err_step}</span></div>"
            f"<div class='m-stem'>{html.escape(r['problem_latex'])}</div>"
            f"<div class='m-err'><b>原出错步骤：</b>{html.escape(err_line)}</div>"
            f"<div class='m-ref'><b>教材出处：</b>{html.escape(hidden.get('source_ref', ''))}</div>"
            f"<div class='m-refl'><b>个人避坑口诀：</b>{html.escape(refl)}</div>"
            f"{sol_line}</div>"
        )

    if not mistakes_html:
        mistakes_html.append("<p style='color:#64748b'>暂无历史错题记录，请先在错题诊断台完成诊断。</p>")

    page = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <title>StepMind 考前个人错题本与薄弱点汇总</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
  <style>
    body {{ font-family:"PingFang SC","Microsoft YaHei",sans-serif; color:#0f172a; background:#f8fafc; margin:0; padding:24px; line-height:1.6; }}
    .sheet {{ max-width:880px; margin:0 auto; background:#fff; padding:32px 38px; border-radius:12px; box-shadow:0 4px 20px rgba(15,23,42,.08); }}
    .top {{ display:flex; justify-content:space-between; align-items:flex-start; border-bottom:2px solid #2563eb; padding-bottom:14px; margin-bottom:16px; }}
    h1 {{ margin:0; font-size:21px; }}
    .meta {{ font-size:12px; color:#64748b; margin-top:4px; }}
    h3 {{ font-size:15px; border-left:4px solid #2563eb; padding-left:9px; margin:20px 0 10px; }}
    table {{ width:100%; border-collapse:collapse; font-size:12.5px; margin-bottom:12px; }}
    th, td {{ border:1px solid #e2e8f0; padding:7px 9px; text-align:left; }}
    th {{ background:#f1f5f9; }}
    .dist {{ background:#fffbeb; border:1px solid #fde68a; border-radius:8px; padding:10px 12px; font-size:13px; color:#92400e; }}
    .mistake-card {{ border:1px solid #cbd5e1; border-radius:10px; padding:12px 14px; margin-bottom:12px; page-break-inside:avoid; }}
    .m-hd {{ display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:6px; }}
    .m-tag {{ background:#fee2e2; color:#991b1b; font-size:11px; font-weight:700; padding:2px 8px; border-radius:99px; }}
    .m-stem {{ background:#f8fafc; padding:8px 10px; border-radius:6px; margin-bottom:6px; font-size:13.5px; }}
    .m-err {{ font-size:12.5px; color:#b45309; margin-bottom:4px; }}
    .m-ref {{ font-size:12px; color:#2563eb; margin-bottom:4px; }}
    .m-refl {{ font-size:12.5px; background:#eff6ff; padding:6px 9px; border-radius:6px; margin-bottom:6px; }}
    .sol {{ font-size:12.5px; background:#ecfdf5; border:1px solid #a7f3d0; padding:7px 9px; border-radius:6px; color:#065f46; }}
    .locked {{ font-size:12px; color:#9a3412; background:#fff7ed; padding:6px 9px; border-radius:6px; }}
    .print-btn {{ background:#2563eb; color:#fff; border:none; padding:8px 16px; border-radius:8px; font-weight:700; cursor:pointer; }}
    @media print {{
      body {{ background:#fff; padding:0; }}
      .sheet {{ box-shadow:none; padding:0; max-width:100%; }}
      .no-print {{ display:none !important; }}
    }}
  </style>
</head>
<body>
  <div class="sheet">
    <div class="top">
      <div>
        <h1>StepMind（思辨学伴）考前个人错题本与薄弱点汇总</h1>
        <div class="meta">生成时间：{html.escape(now_iso())} ｜ 累计诊断：{len(s_rows)} 题 ｜ 护栏拦截：{prof['total_leakage_blocked']} 次</div>
      </div>
      <button class="print-btn no-print" onclick="window.print()">打印 / 另存为 PDF 错题本</button>
    </div>
    <h3>一、高频错因分布概览</h3>
    <div class="dist">{dist_html}</div>
    <h3>二、高数 / 大物薄弱知识点掌握度清单</h3>
    <table>
      <thead><tr><th>知识点与教材出处</th><th>学科</th><th>当前掌握度</th><th>出错 / 复盘</th></tr></thead>
      <tbody>{"".join(kp_rows_html)}</tbody>
    </table>
    <h3>三、历史错题与个人复盘避坑口诀</h3>
    {"".join(mistakes_html)}
  </div>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
    onload="renderMathInElement(document.body, {{delimiters:[{{left:'$$',right:'$$',display:true}},{{left:'$',right:'$',display:false}}],throwOnError:false}});"></script>
</body>
</html>"""
    return HTMLResponse(page)


@app.get("/api/report/{session_id}", response_class=HTMLResponse, tags=["诊断与复盘报告"])
def api_report(session_id: str):
    sess = get_session_record(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="未找到指定诊断会话")

    msgs = get_session_messages(session_id)
    err_label = ERROR_TYPE_LABELS.get(sess["error_type"], sess["error_type"])
    kps = sess.get("matched_kps") or []
    hidden = sess.get("hidden_context") or {}

    steps_html = []
    for idx, st in enumerate(sess["student_steps"], start=1):
        is_err = idx == int(sess["first_error_step"])
        cls = "step-item err" if is_err else "step-item"
        badge = f'<span class="err-tag">首次出错点 · {html.escape(err_label)}</span>' if is_err else ""
        steps_html.append(f'<div class="{cls}">{badge}<div>{html.escape(st)}</div></div>')

    kps_html = "".join(
        f'<div class="kp-box"><b>{html.escape(k["topic"])}</b>（{html.escape(k["source_ref"])}）'
        f'<div class="kp-body">{html.escape(k["content"])}</div></div>'
        for k in kps[:2]
    )

    chat_html = "".join(
        f'<div class="msg {m["role"]}"><b>{"学生" if m["role"] == "user" else "StepMind 思辨学伴"}</b>'
        + (f' <span class="guard-tag">Guardrail Active</span>' if m["guardrail_triggered"] else "")
        + f' <span class="st-tag">{html.escape(m["fsm_state_after"])}</span>'
        + f'<div>{html.escape(m["content"])}</div></div>'
        for m in msgs
    )

    sol_block = (
        f'<section><h3>四、已解锁完整参考解析</h3><div class="sol-box">{html.escape(hidden.get("full_solution_latex", ""))}</div>'
        f'<p><b>学生复盘避坑口诀：</b>{html.escape(sess.get("reflection_text", "已完成复盘"))}</p></section>'
        if sess["completed"]
        else '<section><h3>四、完整参考解析状态</h3><div class="locked-box">🔒 当前会话尚未完成 S3 复盘总结，为保障苏格拉底思辨效果，完整解析保持锁定。</div></section>'
    )

    page = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <title>StepMind 个人错题诊断与复盘报告 · {html.escape(session_id)}</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
  <style>
    body {{ font-family: "PingFang SC","Microsoft YaHei",sans-serif; color:#1e293b; background:#f8fafc; margin:0; padding:24px; line-height:1.6; }}
    .sheet {{ max-width:840px; margin:0 auto; background:#fff; padding:32px 38px; border-radius:12px; box-shadow:0 4px 20px rgba(15,23,42,.08); }}
    .top {{ display:flex; justify-content:space-between; align-items:flex-start; border-bottom:2px solid #2563eb; padding-bottom:14px; margin-bottom:18px; }}
    h1 {{ margin:0; font-size:20px; color:#0f172a; }}
    .meta {{ font-size:12.5px; color:#64748b; margin-top:4px; }}
    h3 {{ font-size:14.5px; color:#0f172a; border-left:4px solid #2563eb; padding-left:9px; margin:18px 0 10px; }}
    .prob {{ background:#f1f5f9; padding:12px 14px; border-radius:8px; font-size:14px; }}
    .step-item {{ padding:10px 12px; border:1px solid #e2e8f0; border-radius:8px; margin-bottom:8px; }}
    .step-item.err {{ border-color:#f59e0b; background:#fffbeb; border-left:4px solid #d97706; }}
    .err-tag {{ display:inline-block; background:#fef3c7; color:#92400e; font-size:11.5px; font-weight:700; padding:2px 8px; border-radius:99px; margin-bottom:4px; }}
    .kp-box {{ border:1px solid #dbeafe; background:#eff6ff; padding:10px 12px; border-radius:8px; margin-bottom:8px; font-size:13px; }}
    .kp-body {{ color:#334155; margin-top:4px; }}
    .msg {{ padding:9px 12px; border-radius:8px; margin-bottom:8px; font-size:13px; border:1px solid #e2e8f0; white-space:pre-wrap; }}
    .msg.user {{ background:#f8fafc; }}
    .msg.assistant {{ background:#f0f9ff; border-color:#bae6fd; }}
    .guard-tag {{ background:#dcfce7; color:#166534; font-size:11px; padding:1px 6px; border-radius:4px; font-weight:700; }}
    .st-tag {{ background:#e2e8f0; color:#334155; font-size:11px; padding:1px 6px; border-radius:4px; }}
    .sol-box {{ background:#ecfdf5; border:1px solid #a7f3d0; padding:12px 14px; border-radius:8px; }}
    .locked-box {{ background:#fff7ed; border:1px dashed #fdba74; padding:12px 14px; border-radius:8px; color:#9a3412; }}
    .print-btn {{ background:#2563eb; color:#fff; border:none; padding:8px 16px; border-radius:8px; font-weight:700; cursor:pointer; }}
    @media print {{
      body {{ background:#fff; padding:0; }}
      .sheet {{ box-shadow:none; padding:0; max-width:100%; }}
      .no-print {{ display:none !important; }}
    }}
  </style>
</head>
<body>
  <div class="sheet">
    <div class="top">
      <div>
        <h1>StepMind（思辨学伴）个人错题诊断与复盘报告</h1>
        <div class="meta">会话编号：{html.escape(session_id)} ｜ 学科：{html.escape(sess["subject"])} ｜ 状态：{html.escape(sess["fsm_state"])} ｜ 护栏拦截：{sess["leakage_blocked_count"]} 次 ｜ 时间：{html.escape(sess["created_at"])}</div>
      </div>
      <button class="print-btn no-print" onclick="window.print()">打印 / 另存为 PDF</button>
    </div>
    <section>
      <h3>一、原题题干与步骤级错因定位</h3>
      <div class="prob"><b>{html.escape(sess["problem_title"])}</b><br>{html.escape(sess["problem_latex"])}</div>
      <p style="font-size:13px;color:#b45309"><b>诊断结论：</b>首次出错于 Step {sess["first_error_step"]}（{html.escape(err_label)}）— {html.escape(sess["error_summary"])}</p>
      {"".join(steps_html)}
    </section>
    <section>
      <h3>二、教材知识点溯源（课程 RAG）</h3>
      {kps_html}
    </section>
    <section>
      <h3>三、苏格拉底四态引导对话轨迹</h3>
      {chat_html}
    </section>
    {sol_block}
  </div>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
    onload="renderMathInElement(document.body, {{delimiters:[{{left:'$$',right:'$$',display:true}},{{left:'$',right:'$',display:false}}],throwOnError:false}});"></script>
</body>
</html>"""
    return HTMLResponse(page)


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=settings.port, reload=False)
