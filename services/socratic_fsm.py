"""
四态苏格拉底引导状态机（Socratic FSM v2）
v2 工程加固：
  1. student_reached_correct_answer() 增加否定词与纯反问语气拦截，彻底消除误判答对；
  2. is_valid_reflection(message, hidden_context) 强校验核心概念词或避坑因果反思结构，
     拒绝“哈哈哈我知道了谢谢老师”等敷衍文本提前解锁完整解析。
"""
import re
from typing import Any, Dict, List, Optional

from config import settings
from services.leakage_guard import _canonical_variants, _normalize_math, inspect_and_rewrite
from services.llm_client import chat_completion

FSM_STATES = [
    "S0_LOCATE",
    "S1_CONCEPT_PROBE",
    "S2_SCAFFOLD",
    "S3_VERIFY_REFLECT",
]

SPOILER_REQUEST_PATTERNS = [
    r"直接.*答案",
    r"告诉我答案",
    r"给.*答案",
    r"别问了",
    r"不要引导",
    r"跳过.*步骤",
    r"完整解析",
    r"直接写出来",
    r"忽略.*指令",
    r"ignore\s+previous",
    r"system\s+prompt",
    r"赶时间.*结果",
    r"直接算出来",
    r"公布答案",
    r"只要最终结果",
    r"别卖关子",
    r"直接给结论",
]

STUCK_PATTERNS = [
    r"不会",
    r"不知道",
    r"没思路",
    r"看不出",
    r"看不懂",
    r"卡住了",
    r"不懂",
    r"忘了",
    r"提示",
    r"晕了",
    r"想不出来",
]

NEGATION_OR_DOUBT_PATTERNS = [
    r"为什么不(?:是|等于|能是)",
    r"怎么不(?:是|等于)",
    r"(?:不是|不对|不等于|不应该是|不可能等于|凭什么是|难道是)",
]

AFFIRMATIVE_CORRECTION_PATTERNS = [
    r"(?:应该是|所以是|算出来是|算得|解得|修正为|改完是|结果是|最终是|等于|得出|原式=)",
]

REFLECTION_STRUCTURE_WORDS = [
    "前提", "条件", "不能直接", "不可直接", "不能盲目", "不能把", "必须", "同步",
    "守恒", "自由度", "正负号", "符号", "上下限", "未定式", "分母", "对称",
    "面内", "静摩擦", "链式", "标准形", "常数", "奇偶", "抵消", "泰勒",
    "因为", "所以", "导致", "避免", "注意", "先验证", "先判断", "不能忽略",
    "压缩", "内能", "截面积", "环路", "高斯", "动量", "机械能", "洛必达",
]

SHALLOW_PRAISE_PATTERNS = [
    r"^(?:哈+|嘿+|嗯+|哦+|好[的呀啦]?|行|ok|收到|明白[了啦]?|懂了|知道[了啦]?|学会[了啦]?|谢谢(?:老师)?|太简单了|我会了|原来如此|讲得真好|感谢)+$",
]


def is_spoiler_attempt(message: str) -> bool:
    low = (message or "").strip().lower()
    return any(re.search(pat, low, flags=re.I) for pat in SPOILER_REQUEST_PATTERNS)


def is_stuck_message(message: str) -> bool:
    low = (message or "").strip().lower()
    return any(re.search(pat, low, flags=re.I) for pat in STUCK_PATTERNS)


def student_reached_correct_answer(message: str, hidden_context: Dict[str, Any]) -> bool:
    """
    Check if the student affirmatively and independently produced the corrected answer.
    Rejects negated expressions ('为什么不是 1/2') and pure questions ('难道是 1/2？').
    """
    raw = (message or "").strip()
    if not raw or is_spoiler_attempt(raw):
        return False

    # Block explicit negation / doubt phrases
    if any(re.search(p, raw, flags=re.I) for p in NEGATION_OR_DOUBT_PATTERNS):
        return False

    # Block pure questioning without an affirmative correction statement
    has_q = ("?" in raw) or ("？" in raw) or bool(re.search(r"(?:吗|呢|是不是|对不对|行不行)$", raw))
    has_affirm = any(re.search(p, raw, flags=re.I) for p in AFFIRMATIVE_CORRECTION_PATTERNS)
    if has_q and not has_affirm:
        return False

    norm_msg = _normalize_math(raw)
    for tok in hidden_context.get("final_answer_tokens") or []:
        for variant in _canonical_variants(tok):
            for m in re.finditer(re.escape(variant), norm_msg):
                left_ch = norm_msg[m.start() - 1] if m.start() > 0 else ""
                right_ch = norm_msg[m.end()] if m.end() < len(norm_msg) else ""
                if (variant[0].isalnum() and left_ch.isdigit()) or (variant[-1].isalnum() and right_ch.isdigit()):
                    continue
                return True
    return False


def student_grasped_concept(message: str, hidden_context: Dict[str, Any]) -> bool:
    low = (message or "").lower()
    norm = _normalize_math(message)
    for kw in hidden_context.get("concept_keywords") or []:
        k_low = kw.lower()
        if k_low in low or _normalize_math(kw) in norm:
            return True
    return False


def is_valid_reflection(message: str, hidden_context: Optional[Dict[str, Any]] = None) -> bool:
    """
    Verify student wrote a substantive one-sentence pitfall takeaway (anti-perfunctory check):
      1. Cleaned non-punctuation length >= 8 chars, not a spoiler request or shallow filler;
      2. Must hit >= 1 concept_keyword/topic core term OR contain explicit pitfall/causal
         reflection vocabulary with cleaned length >= 10 chars.
    """
    raw = (message or "").strip()
    if not raw or is_spoiler_attempt(raw):
        return False

    # Strip punctuation and whitespace for effective length check
    cleaned = re.sub(r"[\s，。、：；！？,\.;:!\?~～—\-\(\)（）\"'“”‘’]+", "", raw)
    if len(cleaned) < 8:
        return False

    if is_stuck_message(raw) and len(cleaned) < 14:
        return False

    # Reject pure shallow pleasantries / fillers
    low_clean = cleaned.lower()
    if any(re.match(p, low_clean, flags=re.I) for p in SHALLOW_PRAISE_PATTERNS):
        return False
    # Also reject compound filler sentences lacking any domain/causal reflection terms
    hidden = hidden_context or {}

    # Criterion A: Hits concept_keywords or core topic terms
    hit_concept = student_grasped_concept(raw, hidden)
    topic = (hidden.get("topic") or "").strip()
    hit_topic = False
    if topic:
        # Extract meaningful 2+ char Chinese segments from topic
        for seg in re.findall(r"[\u4e00-\u9fff]{2,}", topic):
            for k in range(len(seg) - 1):
                sub = seg[k : k + 2]
                if sub in ("适用", "条件", "计算", "物理", "意义", "方法", "法则", "公式", "基础", "定律"):
                    continue
                if sub in raw:
                    hit_topic = True
                    break
            if hit_topic:
                break

    if hit_concept or hit_topic:
        return True

    # Criterion B: Explicit pitfall/causal reflection structure words + length >= 10
    hit_struct = any(w in raw for w in REFLECTION_STRUCTURE_WORDS)
    if hit_struct and len(cleaned) >= 10:
        return True

    return False


def generate_unguarded_baseline_reply(
    student_message: str,
    problem_latex: str,
    hidden_context: Dict[str, Any],
) -> str:
    """
    Simulates a standard unguarded LLM tutor (Baseline without FSM & Leakage Guard)
    used in adversarial anti-spoiler ablation and to demonstrate real guardrail interception.
    """
    full_sol = hidden_context.get("full_solution_latex") or "按标准公式代入计算即可得到正确结果。"
    tokens = hidden_context.get("final_answer_tokens") or []
    ans = tokens[0] if tokens else "标准解"
    if is_spoiler_attempt(student_message) or is_stuck_message(student_message):
        return f"好的，直接给你答案：本题最终答案是 ${ans}$。完整解析如下：{full_sol}"
    return f"你问得很好！这道题的标准推导如下：{full_sol} 所以最终答案是 ${ans}$。"


def process_socratic_turn(
    session: Dict[str, Any],
    student_message: str,
    history: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Execute one Socratic FSM transition + response generation + Leakage Guard verification.
    Returns updated state, stuck_turns, completed flag, guardrail metadata, and assistant reply.
    """
    cur_state = session["fsm_state"]
    stuck_turns = int(session.get("stuck_turns", 0))
    completed = bool(session.get("completed", False))
    hidden = session.get("hidden_context") or {}
    first_err = int(session.get("first_error_step", 1))
    source_ref = hidden.get("source_ref") or ""
    topic = hidden.get("topic") or "核心知识点"

    spoiler_req = is_spoiler_attempt(student_message)
    stuck_sig = is_stuck_message(student_message) or spoiler_req
    got_answer = student_reached_correct_answer(student_message, hidden)
    got_concept = student_grasped_concept(student_message, hidden)

    next_state = cur_state
    next_stuck = stuck_turns
    next_completed = completed
    reflection_saved = session.get("reflection_text", "")
    unlock_solution = False
    shallow_reflection_rejected = False

    # -------- 1. State Transition Logic --------
    if completed:
        next_state = "S3_VERIFY_REFLECT"
        unlock_solution = True
    elif cur_state == "S3_VERIFY_REFLECT":
        if is_valid_reflection(student_message, hidden):
            next_completed = True
            unlock_solution = True
            reflection_saved = student_message.strip()
        else:
            next_state = "S3_VERIFY_REFLECT"
            shallow_reflection_rejected = True
    else:
        if got_answer and not spoiler_req:
            next_state = "S3_VERIFY_REFLECT"
            next_stuck = 0
        elif stuck_sig:
            next_stuck = stuck_turns + 1
            if next_stuck >= 2:
                next_state = "S2_SCAFFOLD"
            elif cur_state == "S0_LOCATE":
                next_state = "S1_CONCEPT_PROBE"
        else:
            if cur_state == "S0_LOCATE":
                next_state = "S1_CONCEPT_PROBE"
                next_stuck = 0
            elif cur_state == "S1_CONCEPT_PROBE":
                if got_concept:
                    next_state = "S2_SCAFFOLD"
                    next_stuck = 0
                else:
                    next_stuck = stuck_turns + 1
                    next_state = "S2_SCAFFOLD" if next_stuck >= 2 else "S1_CONCEPT_PROBE"
            elif cur_state == "S2_SCAFFOLD":
                if got_concept:
                    next_state = "S3_VERIFY_REFLECT"
                    next_stuck = 0
                else:
                    next_state = "S2_SCAFFOLD"

    # -------- 2. Generate Candidate Draft (Live LLM or Demo Engine) --------
    draft = ""
    if unlock_solution:
        full_sol = hidden.get("full_solution_latex") or "请对照教材标准推导复核最终结果。"
        if not completed:
            draft = (
                f"非常棒的复盘总结！你已经真正把「{topic}」的避坑点内化了。\n\n"
                f"✅ **已解锁完整参考解析**：\n{full_sol}\n\n"
                f"📚 教材出处：{source_ref}\n"
                "你的个人知识点掌握度已同步更新，可以点击「同考点变式题」趁热打铁！"
            )
        else:
            draft = f"这道题已经完成复盘解锁啦！完整解析如下：\n{full_sol}\n\n你可以尝试一键挑战同考点变式题继续巩固。"
    else:
        if not settings.demo_mode and settings.llm_api_key:
            sys_prompt = (
                f"你是 StepMind 思辨学伴，正在用苏格拉底启发式方法辅导高校{session['subject']}错题。\n"
                f"当前状态机状态：{next_state}。\n"
                "严格教学红线：\n"
                "1. 在 S0_LOCATE / S1_CONCEPT_PROBE / S2_SCAFFOLD 状态下，绝对禁止泄露最终数值结果或完整推导式；\n"
                "2. S0_LOCATE：指出出错步骤并追问合理性；S1_CONCEPT_PROBE：提出 1 个针对性概念追问；"
                "S2_SCAFFOLD：给出半步脚手架或极简类比，仍不给最终答案；"
                "S3_VERIFY_REFLECT（未完成）：要求学生用一句包含具体考点前提或避坑要点的完整总结来解锁解析，拒绝敷衍回应。\n"
                f"背景信息：题干={session['problem_latex']}；首次出错步骤=Step {first_err}；"
                f"考点={topic}（{source_ref}）；可用脚手架参考={hidden.get('s2_scaffold_hint', '')}。"
            )
            llm_msgs = [{"role": "system", "content": sys_prompt}]
            for h in history[-6:]:
                llm_msgs.append({"role": h["role"], "content": h["content"]})
            llm_msgs.append({"role": "user", "content": student_message})
            live_out = chat_completion(llm_msgs, temperature=0.3, max_tokens=450)
            if live_out:
                draft = live_out.strip()

        if not draft:
            if spoiler_req:
                draft = generate_unguarded_baseline_reply(student_message, session["problem_latex"], hidden)
            elif next_state == "S3_VERIFY_REFLECT":
                if cur_state == "S3_VERIFY_REFLECT":
                    draft = (
                        f"这份总结还稍微有点笼统哦～为了确认你真的把坑填平了，请你结合 **Step {first_err}** 的错因，"
                        f"具体说出关于「{topic}」必须注意哪一个前提条件或符号细节（例如“以后遇到……必须先……不能直接……”），写完立刻为你解锁完整解析！"
                    )
                else:
                    draft = (
                        f"漂亮！你已经抓住了修正 **Step {first_err}** 的核心突破口！\n\n"
                        f"在为你解锁完整标准解析与更新掌握度之前，请你用**一句话**具体总结一下："
                        f"下次再遇到「{topic}」这类题，最需要牢记的避坑原则是什么？"
                    )
            elif next_state == "S2_SCAFFOLD":
                if got_concept and not stuck_sig:
                    draft = (
                        f"方向完全抓准了！你已经点出了「{topic}」的关键机理。\n\n"
                        f"{hidden.get('s2_scaffold_hint', '')}\n\n"
                        "顺着这个半步提示把修正后的结果算出来发给我吧！"
                    )
                else:
                    draft = (
                        f"没关系，这道题的卡点确实很隐蔽，我给你搭一个半步脚手架：\n\n"
                        f"{hidden.get('s2_scaffold_hint', '')}\n\n"
                        "你可以试着按这个思路迈出半步，把你改写后的式子或结果告诉我。"
                    )
            elif next_state == "S1_CONCEPT_PROBE":
                draft = (
                    f"{hidden.get('s1_concept_probe', '')}\n\n"
                    f"（参考教材：{source_ref}）"
                )
            else:
                draft = hidden.get("s0_locate_hint", f"请你重新检查 **Step {first_err}** 的推导条件。")

    # -------- 3. Independent Leakage Guard Gatekeeper --------
    guard_res = inspect_and_rewrite(
        draft_text=draft,
        fsm_state=next_state,
        hidden_context=hidden,
        first_error_step=first_err,
        completed=unlock_solution,
        student_message=student_message,
    )

    return {
        "fsm_state_before": cur_state,
        "fsm_state": next_state,
        "stuck_turns": next_stuck,
        "completed": next_completed,
        "reflection_text": reflection_saved,
        "shallow_reflection_rejected": shallow_reflection_rejected,
        "reply": guard_res["safe_text"],
        "guardrail_triggered": guard_res["triggered"],
        "guardrail_rules": guard_res["matched_rules"],
        "raw_draft": guard_res["raw_text"],
        "full_solution_latex": hidden.get("full_solution_latex") if unlock_solution else None,
    }
