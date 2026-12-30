"""
StepMind（思辨学伴）Pydantic 请求与响应数据模型
"""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class DiagnoseRequest(BaseModel):
    subject: str = Field("高等数学", description="学科：高等数学 / 大学物理")
    problem_text: str = Field("", description="题干文本或 LaTeX")
    student_work: str = Field("", description="学生作答文本（支持按 Step 1/2/3 分行）")
    student_steps: Optional[List[str]] = Field(None, description="可选：已拆分的步骤数组")
    problem_image_base64: Optional[str] = Field(None, description="可选：题目图片 Base64 DataURL")
    student_image_base64: Optional[str] = Field(None, description="可选：手写作答图片 Base64 DataURL")
    seed_problem_id: Optional[str] = Field(None, description="可选：直接载入预置示例错题 ID")


class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=64)
    message: str = Field(..., min_length=1, max_length=2000)


class VariantRequest(BaseModel):
    kp_id: Optional[str] = Field(None, description="指定薄弱知识点 ID，如 math_02 / phys_01")
    session_id: Optional[str] = Field(None, description="或基于某次诊断会话生成同考点变式题")
    subject: Optional[str] = Field(None, description="可选学科过滤")


class KBUploadRequest(BaseModel):
    subject: str = Field("高等数学", description="学科：高等数学 / 大学物理")
    source_ref: str = Field("", max_length=160, description="讲义/笔记出处，如《高数期中复习笔记》")
    title: str = Field("自定义课程讲义", max_length=120, description="默认标题")
    content: str = Field(..., min_length=10, max_length=50000, description="粘贴的文本或 .txt/.md 讲义内容")
    filename: Optional[str] = Field(None, max_length=120, description="可选原始文件名")


class KnowledgePointHit(BaseModel):
    id: str
    subject: str
    chapter: str
    topic: str
    source_ref: str
    content: str
    common_pitfalls: List[str] = Field(default_factory=list)
    score: float = 0.0
