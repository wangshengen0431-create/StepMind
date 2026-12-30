"""
轻量级高数 / 大物课程知识点检索引擎（动态 RAG v2）
特性：
  1. 同时加载 data/seed_knowledge_base.json（系统预置）与 SQLite custom_knowledge_chunks（用户讲义/笔记）；
  2. 提供按标题或空行自动分段切片函数 chunk_lecture_text()（每段 80~400 字）；
  3. 纯 Python BM25 + 学科符号/同义词增强，零 C++ 编译依赖，强制返回 source_ref。
"""
import json
import math
import re
import uuid
from collections import Counter
from typing import Any, Dict, List, Optional

from config import DATA_DIR
from database import list_custom_knowledge_chunks

DOMAIN_HINTS: Dict[str, List[str]] = {
    "math_01": ["洛必达", "未定式", "0/0", "∞/∞", "求导", "e^x", "连续求导", "极限"],
    "math_02": ["等价无穷小", "替换", "tan", "sin", "cos", "泰勒", "加减", "主部", "抵消", "sim"],
    "math_03": ["定积分", "换元", "上下限", "int", "du", "dx", "牛顿", "莱布尼茨", "积分", "奇偶", "对称区间"],
    "math_04": ["微分方程", "一阶线性", "非齐次", "通解", "积分常数", "y'", "p(x)", "q(x)", "标准形"],
    "math_05": ["多元", "复合函数", "偏导", "链式", "全微分", "partial", "二阶偏导", "f_1"],
    "phys_01": ["动量守恒", "机械能守恒", "碰撞", "非弹性", "子弹", "木块", "共同速度", "光滑水平面"],
    "phys_02": ["刚体", "转动", "力矩", "转动惯量", "平行轴", "纯滚动", "角加速度", "静摩擦", "圆柱体"],
    "phys_03": ["高斯定理", "高斯面", "静电场", "带电球", "球体内部", "varepsilon", "电通量", "场强", "q_内", "r<r"],
    "phys_04": ["安培环路", "磁场", "右手螺旋", "载流", "电流", "mu_0", "圆柱导体", "截面积", "i_内"],
    "phys_05": ["热力学第一定律", "内能", "自由度", "双原子", "单原子", "等压", "压缩", "做功", "热量", "delta e", "吸热"],
}


def _tokenize(text: str) -> List[str]:
    low = (text or "").lower()
    tokens: List[str] = []
    tokens.extend(re.findall(r"\\[a-z]+|[a-z0-9]+(?:\^[a-z0-9{}]+)?", low))
    cn_seqs = re.findall(r"[\u4e00-\u9fff]+", low)
    for seq in cn_seqs:
        for ch in seq:
            tokens.append(ch)
        for i in range(len(seq) - 1):
            tokens.append(seq[i : i + 2])
    return tokens


def chunk_lecture_text(
    raw_text: str,
    subject: str,
    source_ref: str,
    default_topic: str = "自定义课程讲义",
    min_chars: int = 80,
    max_chars: int = 400,
) -> List[Dict[str, Any]]:
    """
    Split pasted lecture notes / Markdown text into RAG chunks of ~80-400 characters
    by headings (# / ## / ### / 第X章) or blank lines, preserving heading context.
    """
    text = (raw_text or "").replace("\r\n", "\n").strip()
    if not text:
        return []

    # First group lines into (heading, body_paragraph) sections
    sections: List[tuple] = []
    cur_heading = default_topic.strip() or "自定义课程讲义"
    buf: List[str] = []

    def _flush():
        nonlocal buf
        joined = "\n".join(buf).strip()
        if joined:
            sections.append((cur_heading, joined))
        buf = []

    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            _flush()
            continue
        hm = re.match(r"^(?:#{1,4}\s+|第[一二三四五六七八九十\d]+[章节讲节]\s*)(.+)$", stripped)
        if hm:
            _flush()
            cur_heading = hm.group(1).strip()[:48]
        else:
            buf.append(stripped)
    _flush()

    if not sections:
        sections = [(cur_heading, text)]

    # Merge short consecutive sections under same heading and split overly long sections
    merged: List[tuple] = []
    for hd, body in sections:
        if merged and merged[-1][0] == hd and len(merged[-1][1]) < min_chars and len(merged[-1][1]) + len(body) + 1 <= max_chars:
            merged[-1] = (hd, merged[-1][1] + "\n" + body)
        else:
            merged.append((hd, body))

    # Split chunks longer than max_chars on sentence boundaries
    chunks: List[Dict[str, Any]] = []
    for hd, body in merged:
        if len(body) <= max_chars:
            parts = [body]
        else:
            parts = []
            cur = ""
            sentences = re.split(r"(?<=[。！？；\.\!\?;])\s*", body)
            for sent in sentences:
                if not sent:
                    continue
                if cur and len(cur) + len(sent) > max_chars:
                    parts.append(cur.strip())
                    cur = sent
                else:
                    cur += sent
            if cur.strip():
                if parts and len(cur.strip()) < min_chars and len(parts[-1]) + len(cur.strip()) <= max_chars + 60:
                    parts[-1] += cur.strip()
                else:
                    parts.append(cur.strip())

        for p_idx, part in enumerate(parts):
            cid = f"custom_{uuid.uuid4().hex[:8]}"
            topic_name = hd if len(parts) == 1 else f"{hd}（节选 {p_idx + 1}）"
            chunks.append(
                {
                    "id": cid,
                    "subject": subject,
                    "chapter": "用户导入讲义",
                    "topic": topic_name,
                    "source_ref": source_ref.strip() or f"用户讲义《{hd}》",
                    "content": part,
                }
            )
    return chunks


class KnowledgeRetriever:
    def __init__(self) -> None:
        self.docs: List[Dict[str, Any]] = []
        self.doc_tfs: List[Counter] = []
        self.doc_lens: List[int] = []
        self.df: Counter = Counter()
        self.avg_dl: float = 1.0
        self.reload()

    def reload(self) -> None:
        self.docs = []
        kb_path = DATA_DIR / "seed_knowledge_base.json"
        if kb_path.exists():
            for d in json.loads(kb_path.read_text(encoding="utf-8")):
                item = dict(d)
                item["source_type"] = "system"
                self.docs.append(item)

        # Merge user-uploaded custom lecture chunks from SQLite
        try:
            for c in list_custom_knowledge_chunks():
                self.docs.append(
                    {
                        "id": c["id"],
                        "subject": c["subject"],
                        "chapter": c["chapter"],
                        "topic": c["topic"],
                        "source_ref": c["source_ref"],
                        "content": c["content"],
                        "common_pitfalls": [],
                        "source_type": "custom",
                        "created_at": c.get("created_at", ""),
                    }
                )
        except Exception:
            pass

        self.doc_tfs = []
        self.doc_lens = []
        self.df = Counter()

        for doc in self.docs:
            hints = " ".join(DOMAIN_HINTS.get(doc["id"], []))
            pitfalls = " ".join(doc.get("common_pitfalls", []))
            full_text = f"{doc['subject']} {doc['chapter']} {doc['topic']} {doc['source_ref']} {doc['content']} {pitfalls} {hints}"
            toks = _tokenize(full_text)
            tf = Counter(toks)
            self.doc_tfs.append(tf)
            self.doc_lens.append(max(1, len(toks)))
            for tok in tf.keys():
                self.df[tok] += 1

        self.avg_dl = sum(self.doc_lens) / max(1, len(self.doc_lens))

    def get_by_id(self, kp_id: str) -> Optional[Dict[str, Any]]:
        for d in self.docs:
            if d["id"] == kp_id:
                return dict(d)
        return None

    def list_all(self) -> Dict[str, Any]:
        sys_cnt = sum(1 for d in self.docs if d.get("source_type") == "system")
        cus_cnt = sum(1 for d in self.docs if d.get("source_type") == "custom")
        return {
            "total_count": len(self.docs),
            "system_count": sys_cnt,
            "custom_count": cus_cnt,
            "items": [dict(d) for d in self.docs],
        }

    def retrieve(
        self,
        query: str,
        subject: Optional[str] = None,
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:
        if not self.docs:
            return []
        q_toks = _tokenize(query)
        q_low = (query or "").lower()
        n_docs = len(self.docs)
        k1, b = 1.5, 0.75

        scored = []
        for idx, doc in enumerate(self.docs):
            if subject and doc["subject"] != subject:
                continue
            tf = self.doc_tfs[idx]
            dl = self.doc_lens[idx]
            score = 0.0
            for qt in q_toks:
                f = tf.get(qt, 0)
                if f == 0:
                    continue
                idf = math.log(1.0 + (n_docs - self.df[qt] + 0.5) / (self.df[qt] + 0.5))
                score += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / self.avg_dl))

            for kw in DOMAIN_HINTS.get(doc["id"], []):
                if kw.lower() in q_low:
                    score += 3.2

            # Slight freshness boost for user-uploaded custom chunks when genuinely relevant
            if doc.get("source_type") == "custom" and score >= 1.5:
                score *= 1.15

            scored.append((score, doc))

        scored.sort(key=lambda x: -x[0])
        results: List[Dict[str, Any]] = []
        for sc, doc in scored[:top_k]:
            item = dict(doc)
            item["score"] = round(float(sc), 3)
            results.append(item)
        return results


retriever = KnowledgeRetriever()
