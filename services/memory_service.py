"""
个人知识漏洞记忆、掌握度更新（简化 BKT / 指数平滑模型）与同考点变式巩固题生成器
"""
import json
import uuid
from typing import Any, Dict, List, Optional

from config import settings
from database import db_session, get_session_record, now_iso
from services.llm_client import chat_completion, extract_json_object
from services.rag_retriever import retriever

# High-quality verified offline variant bank covering all 10 seed knowledge points
DEMO_VARIANT_BANK: Dict[str, List[Dict[str, str]]] = {
    "math_01": [
        {
            "problem_latex": "求极限：$\\lim_{x \\to 0} \\frac{\\sin x - x}{x^3 + x^4}$，注意在每一步洛必达求导前先检验未定式类型。",
            "hint": "前两次洛必达后仍为 $0/0$ 型，第三次求导后分母极限已变为非零常数，切勿继续盲目求导。",
            "answer_latex": "连续三次验证并应用洛必达法则得 $\\lim_{x \\to 0} \\frac{-\\cos x}{6 + 24x} = -\\frac{1}{6}$。",
        },
        {
            "problem_latex": "求极限：$\\lim_{x \\to 1} \\frac{x^2 - 1}{x^2 + x - 2}$，请判断是否需要第二次使用洛必达法则。",
            "hint": "第一次洛必达（或因式分解）后，代入 $x=1$ 看看分母是否已经非零。",
            "answer_latex": "一次洛必达得 $\\lim_{x \\to 1} \\frac{2x}{2x+1} = \\frac{2}{3}$，此时已非 $0/0$ 型，直接代入即可。",
        },
    ],
    "math_02": [
        {
            "problem_latex": "求极限：$\\lim_{x \\to 0} \\frac{x - \\sin x}{x^3}$（提示：分子为减法，不可直接将 $\\sin x$ 替换为 $x$）。",
            "hint": "试着将 $\\sin x$ 用麦克劳林公式展开到 $x^3$ 项：$\\sin x = x - \\frac{x^3}{6} + o(x^3)$。",
            "answer_latex": "$\\lim_{x \\to 0} \\frac{x - (x - \\frac{x^3}{6} + o(x^3))}{x^3} = \\frac{1}{6}$。",
        },
        {
            "problem_latex": "求极限：$\\lim_{x \\to 0} \\frac{\\ln(1+x) - x}{x^2}$。",
            "hint": "直接替换会导致 $x - x = 0$ 主部抵消，请用泰勒展开 $\\ln(1+x) = x - \\frac{x^2}{2} + o(x^2)$。",
            "answer_latex": "原式 $= \\lim_{x \\to 0} \\frac{-\\frac{1}{2}x^2 + o(x^2)}{x^2} = -\\frac{1}{2}$。",
        },
    ],
    "math_03": [
        {
            "problem_latex": "计算定积分：$\\int_{0}^{1} 2x \\cos(x^2) \\, dx$，换元时请务必同步更换上下限。",
            "hint": "令 $u = x^2$，检查 $x=0$ 与 $x=1$ 分别对应的新上下限及 $du = 2x\\,dx$。",
            "answer_latex": "$\\int_{0}^{1} \\cos u \\, du = [\\sin u]_{0}^{1} = \\sin 1$。",
        },
        {
            "problem_latex": "计算定积分：$\\int_{1}^{e} \\frac{\\ln x}{x} \\, dx$。",
            "hint": "令 $u = \\ln x$，下限 $x=1 \\Rightarrow u=0$，上限 $x=e \\Rightarrow u=?$",
            "answer_latex": "原式 $= \\int_{0}^{1} u \\, du = \\frac{1}{2}$。",
        },
    ],
    "math_04": [
        {
            "problem_latex": "求一阶线性非齐次微分方程 $x y' + y = x^2$（$x > 0$）的通解。",
            "hint": "第一步先两边同除以 $x$ 化为标准形式 $y' + \\frac{1}{x}y = x$，并注意常数 $C$ 留在括号内部。",
            "answer_latex": "$y = e^{-\\ln x}(\\int x \\cdot x \\, dx + C) = \\frac{1}{x}(\\frac{x^3}{3} + C) = \\frac{x^2}{3} + \\frac{C}{x}$。",
        }
    ],
    "math_05": [
        {
            "problem_latex": "设 $z = f(x^2 + y^2, xy)$，其中 $f$ 具有二阶连续偏导数，求一阶偏导数 $\\frac{\\partial z}{\\partial x}$。",
            "hint": "令 $u = x^2 + y^2$，$v = xy$，沿两条依赖路径分别应用链式法则再相加。",
            "answer_latex": "$\\frac{\\partial z}{\\partial x} = 2x f_1' + y f_2'$。",
        }
    ],
    "phys_01": [
        {
            "problem_latex": "质量为 $m$ 的小球以速度 $v_0$ 撞向光滑水平面上静止的质量为 $2m$ 的滑块并粘在一起运动，求碰撞后的共同速度 $v$ 及损失的机械能 $\\Delta E_k$。",
            "hint": "先判断碰撞类型：粘在一起属于完全非弹性碰撞，水平方向动量守恒但机械能不守恒。",
            "answer_latex": "由动量守恒 $m v_0 = (m + 2m)v \\Rightarrow v = \\frac{1}{3}v_0$；机械能损失 $\\Delta E_k = \\frac{1}{2}mv_0^2 - \\frac{1}{2}(3m)(\\frac{v_0}{3})^2 = \\frac{1}{3}mv_0^2$。",
        }
    ],
    "phys_02": [
        {
            "problem_latex": "质量为 $m$、半径为 $R$ 的均质实心圆柱体（$J_c = \\frac{1}{2}mR^2$）沿倾角为 $\\theta$ 的粗糙斜面由静止纯滚动下滑，求质心加速度 $a_c$。",
            "hint": "切勿把静摩擦力写成 $\\mu N$！将静摩擦力 $f$ 设为未知量，联立平动方程、转动定律与 $a_c = R\\beta$。",
            "answer_latex": "联立 $mg\\sin\\theta - f = ma_c$、$fR = \\frac{1}{2}mR^2\\beta$ 与 $a_c = R\\beta$，解得 $a_c = \\frac{2}{3}g\\sin\\theta$。",
        }
    ],
    "phys_03": [
        {
            "problem_latex": "半径为 $R$ 的无限长均匀带电绝缘圆柱体，电荷体密度为 $\\rho$，求柱体内距轴线 $r$（$r < R$）处的电场强度 $E$。",
            "hint": "取半径为 $r$、高为 $h$ 的同轴圆柱高斯面，注意右侧 $q_内$ 仅计算半径 $r$ 内部体积包含的电荷。",
            "answer_latex": "面内电荷 $q_内 = \\rho \\pi r^2 h$，由 $E \\cdot 2\\pi r h = \\frac{q_内}{\\varepsilon_0}$ 解得 $E = \\frac{\\rho r}{2\\varepsilon_0}$。",
        }
    ],
    "phys_04": [
        {
            "problem_latex": "半径为 $R$ 的无限长均匀载流直圆柱导体，通有恒定电流 $I$，求导体内部距轴线 $r$（$r < R$）处的磁感应强度 $B$。",
            "hint": "取半径为 $r$ 的同心圆安培环路，按截面积之比计算环路内穿过的电流 $I_内$。",
            "answer_latex": "$I_内 = I \\frac{r^2}{R^2}$，由 $B \\cdot 2\\pi r = \\mu_0 I_内$ 解得 $B = \\frac{\\mu_0 I r}{2\\pi R^2}$。",
        }
    ],
    "phys_05": [
        {
            "problem_latex": "$2\\text{ mol}$ 单原子理想气体经历等压膨胀过程，温度由 $300\\text{ K}$ 升至 $400\\text{ K}$，求气体吸收的热量 $Q$（用 $R$ 表示）。",
            "hint": "注意题目改为**单原子**气体（自由度 $i=3$）且为**等压膨胀**（$A > 0$）。",
            "answer_latex": "$\\Delta E = \\frac{3}{2}\\nu R\\Delta T = 300R$，$A = \\nu R\\Delta T = 200R$，故 $Q = \\Delta E + A = 500R$。",
        }
    ],
}


def record_diagnosis_error(kp_ids: List[str], error_type: str) -> None:
    """Update mastery downward (exponential decay) and increment error stats upon diagnosing a mistake."""
    ts = now_iso()
    with db_session() as conn:
        for kp_id in kp_ids:
            row = conn.execute(
                "SELECT mastery_score, error_count, error_types_json FROM knowledge_mastery WHERE kp_id = ?",
                (kp_id,),
            ).fetchone()
            if not row:
                continue
            old_m = float(row["mastery_score"])
            new_m = max(0.10, round(old_m * 0.82, 3))
            err_types = json.loads(row["error_types_json"] or "{}")
            err_types[error_type] = int(err_types.get(error_type, 0)) + 1
            conn.execute(
                """
                UPDATE knowledge_mastery
                SET mastery_score = ?, error_count = error_count + 1,
                    error_types_json = ?, last_practiced_at = ?
                WHERE kp_id = ?
                """,
                (new_m, json.dumps(err_types, ensure_ascii=False), ts, kp_id),
            )


def record_reflection_mastery(kp_ids: List[str]) -> None:
    """Update mastery upward (simplified BKT learning boost) when student completes S3 reflection."""
    ts = now_iso()
    with db_session() as conn:
        for kp_id in kp_ids:
            row = conn.execute(
                "SELECT mastery_score FROM knowledge_mastery WHERE kp_id = ?",
                (kp_id,),
            ).fetchone()
            if not row:
                continue
            old_m = float(row["mastery_score"])
            new_m = min(0.98, round(old_m + (1.0 - old_m) * 0.35, 3))
            conn.execute(
                """
                UPDATE knowledge_mastery
                SET mastery_score = ?, mastered_count = mastered_count + 1, last_practiced_at = ?
                WHERE kp_id = ?
                """,
                (new_m, ts, kp_id),
            )


def get_memory_profile() -> Dict[str, Any]:
    with db_session() as conn:
        k_rows = conn.execute(
            "SELECT * FROM knowledge_mastery ORDER BY mastery_score ASC, error_count DESC, kp_id ASC"
        ).fetchall()
        s_rows = conn.execute(
            """
            SELECT session_id, subject, problem_title, first_error_step, error_type,
                   fsm_state, completed, leakage_blocked_count, created_at
            FROM diagnose_sessions ORDER BY created_at DESC LIMIT 20
            """
        ).fetchall()
        leak_total = conn.execute("SELECT COUNT(*) AS c FROM leakage_logs").fetchone()["c"]
        var_rows = conn.execute(
            "SELECT * FROM variant_records ORDER BY created_at DESC LIMIT 10"
        ).fetchall()

    knowledge_points = []
    error_type_dist: Dict[str, int] = {}
    subject_stats: Dict[str, Dict[str, Any]] = {}

    for r in k_rows:
        item = dict(r)
        et = json.loads(item.pop("error_types_json") or "{}")
        item["error_types"] = et
        item["mastery_pct"] = round(float(item["mastery_score"]) * 100.0, 1)
        knowledge_points.append(item)
        for k, v in et.items():
            error_type_dist[k] = error_type_dist.get(k, 0) + int(v)

        subj = item["subject"]
        if subj not in subject_stats:
            subject_stats[subj] = {"count": 0, "sum_mastery": 0.0, "errors": 0, "mastered": 0}
        subject_stats[subj]["count"] += 1
        subject_stats[subj]["sum_mastery"] += float(item["mastery_score"])
        subject_stats[subj]["errors"] += int(item["error_count"])
        subject_stats[subj]["mastered"] += int(item["mastered_count"])

    subject_summary = {
        subj: {
            "avg_mastery_pct": round((v["sum_mastery"] / max(1, v["count"])) * 100.0, 1),
            "total_errors": v["errors"],
            "total_mastered": v["mastered"],
            "kp_count": v["count"],
        }
        for subj, v in subject_stats.items()
    }

    sessions = []
    for s in s_rows:
        d = dict(s)
        d["completed"] = bool(d["completed"])
        sessions.append(d)

    return {
        "knowledge_points": knowledge_points,
        "subject_summary": subject_summary,
        "error_type_distribution": error_type_dist,
        "recent_sessions": sessions,
        "recent_variants": [dict(v) for v in var_rows],
        "total_leakage_blocked": int(leak_total),
    }


def generate_variant_problem(
    kp_id: Optional[str] = None,
    session_id: Optional[str] = None,
    subject: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate 1 isomorphic practice problem targeting a weak knowledge point."""
    target_kp_id = kp_id
    if not target_kp_id and session_id:
        sess = get_session_record(session_id)
        if sess and sess.get("knowledge_point_ids"):
            target_kp_id = sess["knowledge_point_ids"][0]

    if not target_kp_id:
        # Pick the weakest knowledge point from memory
        prof = get_memory_profile()
        candidates = [
            k for k in prof["knowledge_points"]
            if (not subject or k["subject"] == subject)
        ]
        target_kp_id = candidates[0]["kp_id"] if candidates else "math_02"

    kp_doc = retriever.get_by_id(target_kp_id) or retriever.docs[0]
    chosen: Optional[Dict[str, str]] = None

    if not settings.demo_mode and settings.llm_api_key:
        raw = chat_completion(
            [
                {
                    "role": "system",
                    "content": (
                        f"你是高校{kp_doc['subject']}命题专家。请围绕考点「{kp_doc['topic']}」（{kp_doc['source_ref']}）"
                        "命制 1 道难度适中、带有典型防踩坑陷阱的同考点变式巩固题。"
                        '严格返回 JSON：{"problem_latex":"题干(含$...$公式)","hint":"不剧透答案的思路提示","answer_latex":"隐式参考解析"}。'
                    ),
                },
                {"role": "user", "content": f"考点内容：{kp_doc['content']}；常见误区：{kp_doc.get('common_pitfalls', [])}"},
            ],
            temperature=0.5,
            max_tokens=600,
            json_mode=True,
        )
        parsed = extract_json_object(raw)
        if parsed and parsed.get("problem_latex") and parsed.get("answer_latex"):
            chosen = {
                "problem_latex": str(parsed["problem_latex"]),
                "hint": str(parsed.get("hint") or "先核对核心定理的成立条件再动手计算。"),
                "answer_latex": str(parsed["answer_latex"]),
            }

    if chosen is None:
        bank = DEMO_VARIANT_BANK.get(kp_doc["id"]) or DEMO_VARIANT_BANK["math_02"]
        with db_session() as conn:
            cnt = conn.execute(
                "SELECT COUNT(*) AS c FROM variant_records WHERE kp_id = ?", (kp_doc["id"],)
            ).fetchone()["c"]
        chosen = bank[int(cnt) % len(bank)]

    vid = f"var-{uuid.uuid4().hex[:8]}"
    ts = now_iso()
    with db_session() as conn:
        conn.execute(
            """
            INSERT INTO variant_records (
                id, session_id, kp_id, subject, topic, problem_latex, hint, answer_latex, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                vid,
                session_id or "",
                kp_doc["id"],
                kp_doc["subject"],
                kp_doc["topic"],
                chosen["problem_latex"],
                chosen["hint"],
                chosen["answer_latex"],
                ts,
            ),
        )

    return {
        "id": vid,
        "kp_id": kp_doc["id"],
        "subject": kp_doc["subject"],
        "chapter": kp_doc["chapter"],
        "topic": kp_doc["topic"],
        "source_ref": kp_doc["source_ref"],
        "problem_latex": chosen["problem_latex"],
        "hint": chosen["hint"],
        "answer_latex": chosen["answer_latex"],
        "created_at": ts,
    }
