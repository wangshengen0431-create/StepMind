"""
多模态图片 / 文本 -> LaTeX 题干与结构化步骤流（Step 1, Step 2, ...）解析器
支持 Live VLM（OpenAI 兼容多模态接口）与离线 Demo 兜底双模式。
"""
import json
import re
from typing import Any, Dict, List, Optional

from config import DATA_DIR, settings
from services.llm_client import extract_json_object, vision_completion


def load_seed_problems() -> List[Dict[str, Any]]:
    path = DATA_DIR / "seed_problems.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def get_seed_problem_by_id(seed_id: str) -> Optional[Dict[str, Any]]:
    for p in load_seed_problems():
        if p["id"] == seed_id:
            return p
    return None


def split_student_steps(raw_text: str) -> List[str]:
    """Parse student's free-form solution text into normalized 'Step k: ...' lines."""
    text = (raw_text or "").strip()
    if not text:
        return []

    # Split on explicit Step/步骤 markers or newlines
    lines = [ln.strip() for ln in re.split(r"\r?\n+", text) if ln.strip()]
    if len(lines) == 1:
        # Try splitting inline 'Step 1:... Step 2:...' or numbered items
        chunks = re.split(r"(?=(?:Step\s*\d+|步骤\s*\d+|第\s*[一二三四五六七八九十\d]+\s*步)\s*[:：\.])", lines[0], flags=re.I)
        chunks = [c.strip() for c in chunks if c.strip()]
        if len(chunks) > 1:
            lines = chunks
        elif "；" in lines[0] or ";" in lines[0]:
            lines = [c.strip() for c in re.split(r"[；;]+", lines[0]) if c.strip()]

    normalized: List[str] = []
    for idx, ln in enumerate(lines, start=1):
        cleaned = re.sub(
            r"^(?:Step\s*\d+|步骤\s*\d+|第\s*[一二三四五六七八九十\d]+\s*步|\(\d+\)|\d+[\.、\)])\s*[:：]?\s*",
            "",
            ln,
            flags=re.I,
        ).strip()
        if not cleaned:
            cleaned = ln
        normalized.append(f"Step {idx}: {cleaned}")
    return normalized


def parse_multimodal_input(
    subject: str = "高等数学",
    problem_text: str = "",
    student_work: str = "",
    student_steps: Optional[List[str]] = None,
    problem_image_base64: Optional[str] = None,
    student_image_base64: Optional[str] = None,
    seed_problem_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Parse text/image inputs into unified {subject, title, problem_latex, student_steps, parser_mode, parser_note}.
    """
    # 1. Explicit seed problem load
    if seed_problem_id:
        seed = get_seed_problem_by_id(seed_problem_id)
        if seed:
            return {
                "subject": seed["subject"],
                "title": seed["title"],
                "problem_latex": seed["problem_latex"],
                "student_steps": list(seed["student_steps"]),
                "seed_problem_id": seed["id"],
                "parser_mode": "seed_preset",
                "parser_note": f"已载入预置典型错题「{seed['title']}」",
            }

    # 2. Live VLM parsing if image provided and VLM API is configured
    has_image = bool(problem_image_base64 or student_image_base64)
    if has_image and settings.vlm_live_enabled:
        content_parts: List[Dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"你是高校{subject}手写作业多模态解析专家。请将图片中的题干与学生手写解答精准转写为 LaTeX，"
                    "并将学生作答拆解为按顺序排列的 Step 1, Step 2, ... 步骤数组。"
                    '严格返回 JSON：{"title":"简短标题","problem_latex":"题干LaTeX","student_steps":["Step 1: ...","Step 2: ..."]}。'
                ),
            }
        ]
        if problem_text.strip():
            content_parts.append({"type": "text", "text": f"补充题干文本：{problem_text.strip()}"})
        if student_work.strip():
            content_parts.append({"type": "text", "text": f"补充作答文本：{student_work.strip()}"})
        if problem_image_base64:
            content_parts.append({"type": "image_url", "image_url": {"url": problem_image_base64}})
        if student_image_base64:
            content_parts.append({"type": "image_url", "image_url": {"url": student_image_base64}})

        raw_vlm = vision_completion([{"role": "user", "content": content_parts}])
        parsed = extract_json_object(raw_vlm)
        if parsed and parsed.get("problem_latex") and parsed.get("student_steps"):
            steps = [
                s if re.match(r"^Step\s*\d+\s*:", str(s), re.I) else f"Step {i+1}: {s}"
                for i, s in enumerate(parsed["student_steps"])
            ]
            return {
                "subject": subject,
                "title": str(parsed.get("title") or f"{subject}手写错题解析"),
                "problem_latex": str(parsed["problem_latex"]),
                "student_steps": steps,
                "seed_problem_id": "",
                "parser_mode": "vlm_live",
                "parser_note": f"已通过 VLM（{settings.vlm_model}）完成多模态手写公式转写与步骤拆解",
            }

    # 3. Text parsing (with offline Demo graceful handling for image-only uploads)
    clean_prob = (problem_text or "").strip()
    steps = []
    if student_steps:
        for i, s in enumerate(student_steps, start=1):
            st = str(s).strip()
            if st:
                steps.append(st if re.match(r"^Step\s*\d+\s*:", st, re.I) else f"Step {i}: {st}")
    elif student_work.strip():
        steps = split_student_steps(student_work)

    if has_image and (not clean_prob or not steps):
        # Offline Demo fallback for uploaded handwritten photo without text
        seeds = [p for p in load_seed_problems() if p["subject"] == subject] or load_seed_problems()
        demo_seed = seeds[0]
        return {
            "subject": demo_seed["subject"],
            "title": demo_seed["title"] + "（离线手写图模拟识别）",
            "problem_latex": clean_prob or demo_seed["problem_latex"],
            "student_steps": steps or list(demo_seed["student_steps"]),
            "seed_problem_id": demo_seed["id"] if not clean_prob and not steps else "",
            "parser_mode": "vlm_demo_mock",
            "parser_note": "当前为离线 Demo 模式（未配置 VLM_API_KEY），已启用模拟手写 OCR 识别结果演示完整诊断流",
        }

    if not clean_prob:
        clean_prob = "未提供题干文本"
    if not steps:
        steps = ["Step 1: （未提供具体解题步骤，等待进一步补充思路）"]

    title_preview = re.sub(r"[\$\\]+", "", clean_prob)[:28]
    return {
        "subject": subject,
        "title": title_preview or f"{subject}自定义错题",
        "problem_latex": clean_prob,
        "student_steps": steps,
        "seed_problem_id": "",
        "parser_mode": "text_parser",
        "parser_note": f"已将学生作答拆解为 {len(steps)} 个结构化推理步骤",
    }
