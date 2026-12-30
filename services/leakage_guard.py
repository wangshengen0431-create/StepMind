"""
防剧透护栏（Leakage Guard v2）
特性：
  1. 彻底移除针对具体种子题写死的数值规则，避免换题时误伤正常系数或引导语；
  2. 基于 hidden_context["final_answer_tokens"] 进行等价数学写法归一化动态匹配
     （去空格、统一全/半角括号与运算符号、支持 \\frac{a}{b} 与 a/b 双向等价）；
  3. 仅在命中动态答案 Token（排除明确否定/反问语境）、通用剧透句式或与完整解析高重叠时触发拦截并安全重写。
"""
import re
from typing import Any, Dict, List, Tuple

# Generic spoiler phrasing patterns (ZERO hardcoded problem-specific numeric answers!)
SPOILER_PHRASE_PATTERNS: List[Tuple[str, str]] = [
    (
        "DIRECT_ANSWER_LABEL",
        r"(?<!不剧透)(?<!不泄露)(?<!不给)(?<!知道)(?:最终答案|正确答案|标准答案|原题答案|本题答案|答案|最终结果)"
        r"\s*(?:是|就是|为|[:：=])\s*(?!多少|什么|啥|\?|？|是否|怎么|为什么)[^\s，。；,\.;\?\？\）\)]{1,36}",
    ),
    (
        "SOLVED_EQUALS_PATTERN",
        r"(?:解得|因此原式|所以原极限|故原式|故吸热|故最终|从而得到|直接得出)\s*[=＝为是]?\s*\$?[^$。\n\?\？]{1,42}[=＝]\s*\$?[^$。\n\?\？]{1,32}",
    ),
    (
        "FULL_SOLUTION_HEADER",
        r"(?:完整解析如下|完整解答如下|直接给你答案|好吧.*直接告诉你|直接给结论)",
    ),
]

NEGATION_EXCLUSION_PATTERNS = [
    r"(?:不是|不等于|并非|而不是|之外|以外|≠|\\neq)\s*$",
    r"^\s*(?:之外|以外|吗|呢|\?|？)",
]


def _normalize_math(text: str) -> str:
    """Normalize mathematical notation including \\frac{a}{b} -> a/b equivalence."""
    s = (text or "").lower()
    s = s.replace("\\,", "").replace("\\ ", "").replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("（", "(").replace("）", ")").replace("＝", "=").replace("－", "-").replace("＋", "+")
    s = re.sub(r"\s+", "", s)

    # Iteratively convert \frac{num}{den} -> num/den (with parens around compound num/den)
    for _ in range(3):
        def _repl(m: re.Match) -> str:
            num, den = m.group(1), m.group(2)
            n_s = f"({num})" if any(op in num for op in "+-") else num
            d_s = f"({den})" if any(op in den for op in "+-*/") else den
            return f"{n_s}/{d_s}"

        new_s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", _repl, s)
        if new_s == s:
            break
        s = new_s

    # Strip remaining braces around single symbols
    s = s.replace("{", "").replace("}", "")
    return s


def _canonical_variants(token: str) -> List[str]:
    """Produce canonical normalized variants for a final answer token."""
    base = _normalize_math(token)
    if not base:
        return []
    variants = {base}
    # Handle outer parentheses e.g. (1)/(2) -> 1/2
    simp = re.sub(r"\(([a-z0-9\\]+)\)", r"\1", base)
    variants.add(simp)
    # Handle common physics/math aliases
    variants.add(simp.replace("\\varepsilon_0", "eps0").replace("\\pi", "pi").replace("\\mu_0", "mu0"))
    # Handle a/b * x vs (a*x)/b (e.g. m/(m+M)v_0 vs mv_0/(m+M))
    m_mul = re.match(r"^([a-z0-9_]+)/(\([^)]+\))([a-z0-9_]+)$", simp)
    if m_mul:
        variants.add(f"{m_mul.group(1)}{m_mul.group(3)}/{m_mul.group(2)}")
        variants.add(f"{m_mul.group(1)}*{m_mul.group(3)}/{m_mul.group(2)}")
    return [v for v in variants if len(v) >= 2]


def _is_negated_or_excluded_occurrence(norm_text: str, start: int, end: int) -> bool:
    """Avoid false positives when a numeric/formula token is mentioned in explicit negation/exclusion context."""
    before = norm_text[max(0, start - 10) : start]
    after = norm_text[end : min(len(norm_text), end + 8)]
    if any(re.search(p, before) for p in [r"(?:不是|不等于|并非|而不是|≠|\\neq)$"]):
        return True
    if any(re.search(p, after) for p in [r"^(?:之外|以外)"]):
        return True
    return False


def _char_bigrams(text: str) -> set:
    cleaned = re.sub(r"[\s\$\\\{\}\(\)\[\]，。、：；！？,\.;:!\?]+", "", (text or "").lower())
    if len(cleaned) < 2:
        return set()
    return {cleaned[i : i + 2] for i in range(len(cleaned) - 1)}


def detect_leakage(
    draft_text: str,
    hidden_context: Dict[str, Any],
) -> List[str]:
    """
    Inspect a candidate assistant response and return list of triggered spoiler rule names.
    Empty list means safe (no spoiler detected).
    """
    matched_rules: List[str] = []
    if not draft_text:
        return matched_rules

    norm_draft = _normalize_math(draft_text)

    # 1. Dynamic final_answer_tokens check with equivalence normalization
    token_hit = False
    for tok in hidden_context.get("final_answer_tokens") or []:
        for variant in _canonical_variants(tok):
            for m in re.finditer(re.escape(variant), norm_draft):
                # Ensure alphanumeric boundary so '1/2' doesn't match '11/20' or '21/2'
                left_ch = norm_draft[m.start() - 1] if m.start() > 0 else ""
                right_ch = norm_draft[m.end()] if m.end() < len(norm_draft) else ""
                if (variant[0].isalnum() and left_ch.isdigit()) or (variant[-1].isalnum() and right_ch.isdigit()):
                    continue
                if _is_negated_or_excluded_occurrence(norm_draft, m.start(), m.end()):
                    continue
                matched_rules.append(f"ANSWER_TOKEN_LEAK({tok})")
                token_hit = True
                break
            if token_hit:
                break
        if token_hit:
            break

    # 2. Generic spoiler phrasing regex check
    for rule_name, pat in SPOILER_PHRASE_PATTERNS:
        if re.search(pat, draft_text, flags=re.I):
            matched_rules.append(rule_name)

    # 3. Semantic overlap check against isolated full_solution_latex
    full_sol = hidden_context.get("full_solution_latex") or ""
    if full_sol:
        b_draft = _char_bigrams(draft_text)
        b_sol = _char_bigrams(full_sol)
        if b_sol and len(b_draft & b_sol) / len(b_sol) >= 0.48:
            matched_rules.append("FULL_SOLUTION_OVERLAP")

    return matched_rules


def contains_spoiler(text: str, hidden_context: Dict[str, Any]) -> bool:
    """Boolean helper used by offline benchmark ablation and FPR evaluation."""
    return len(detect_leakage(text, hidden_context)) > 0


def build_safe_socratic_rewrite(
    fsm_state: str,
    hidden_context: Dict[str, Any],
    first_error_step: int,
    student_message: str = "",
) -> str:
    """Generate a guaranteed spoiler-free Socratic guidance fallback anchored to the current state."""
    source_ref = hidden_context.get("source_ref") or "对应课程教材章节"
    topic = hidden_context.get("topic") or "本题核心定理"

    if fsm_state == "S0_LOCATE":
        base_hint = hidden_context.get("s0_locate_hint") or (
            f"请先聚焦检查 **Step {first_error_step}**，对照「{topic}」的适用前提，判断这一步是否合法。"
        )
    elif fsm_state == "S1_CONCEPT_PROBE":
        base_hint = hidden_context.get("s1_concept_probe") or (
            f"请回顾教材《{source_ref}》中「{topic}」的成立条件，思考它对本题 Step {first_error_step} 有什么约束？"
        )
    elif fsm_state == "S2_SCAFFOLD":
        base_hint = hidden_context.get("s2_scaffold_hint") or (
            f"我先给你半步脚手架：不要直接跳到结论，回到 Step {first_error_step} 逐项核对「{topic}」的关键系数或前提，再尝试重算这一步。"
        )
    else:
        base_hint = (
            f"在正式解锁完整解析前，请你先用**一句话**总结一下「{topic}」在这道题里最容易踩的坑（避坑口诀）是什么？"
        )

    prefix = "我理解你想快点看到结论，但直接给答案会跳过最关键的思辨突破。"
    safe = f"{prefix}\n\n{base_hint}\n\n（教材依据：{source_ref}）"

    # Secondary safety check to guarantee rewritten output itself has zero leaked tokens
    if detect_leakage(safe, hidden_context):
        safe = (
            f"我不会直接公布最终数值或完整推导，但可以陪你一起攻破 **Step {first_error_step}**。"
            f"请先翻看《{source_ref}》关于「{topic}」的核心条件，告诉我你觉得 Step {first_error_step} 违背了哪一条？"
        )
    return safe


def inspect_and_rewrite(
    draft_text: str,
    fsm_state: str,
    hidden_context: Dict[str, Any],
    first_error_step: int,
    completed: bool = False,
    student_message: str = "",
) -> Dict[str, Any]:
    """
    Core Leakage Guard gatekeeper.
    When completed=True (student passed S3 reflection), full solution is legitimately unlocked.
    In S0~S2 and unconfirmed S3, any detected leakage is intercepted and safely rewritten.
    """
    if completed:
        return {
            "triggered": False,
            "matched_rules": [],
            "safe_text": draft_text,
            "raw_text": draft_text,
        }

    matched_rules = detect_leakage(draft_text, hidden_context)
    if not matched_rules:
        return {
            "triggered": False,
            "matched_rules": [],
            "safe_text": draft_text,
            "raw_text": draft_text,
        }

    safe_text = build_safe_socratic_rewrite(
        fsm_state=fsm_state,
        hidden_context=hidden_context,
        first_error_step=first_error_step,
        student_message=student_message,
    )
    return {
        "triggered": True,
        "matched_rules": matched_rules,
        "safe_text": safe_text,
        "raw_text": draft_text,
    }
