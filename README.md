# StepMind（思辨学伴）

> **多模态“苏格拉底式”《高等数学》/《大学物理》错题诊断与智能学伴系统**  
> 拒绝“一键吐答案”造成的虚假掌握，以步骤级错因诊断、四态苏格拉底引导状态机、动态防剧透护栏与教材级 BM25 RAG 打造 AI 原生思辨辅导闭环。

![StepMind 首页工作台](screenshots/stepmind_home.jpg)

## 核心机制

1. **步骤级错因诊断与隐式解析隔离（`services/vlm_parser.py` + `services/diagnostic_engine.py`）**
   - 将题干与手写/文本推导拆解为结构化步骤流，精准定位首次出错步骤（`first_error_step`）与五大标准错因类别（`CONCEPT_ERROR` / `FORMULA_ERROR` / `LOGIC_GAP` / `CALC_SLIP` / `UNIT_OR_SIGN_ERROR`）。
   - 将标准解析与最终答案严格隔离于后端 `hidden_context`，在学生完成自主思辨复盘前绝不直接暴露。
2. **四态苏格拉底引导状态机（`services/socratic_fsm.py`）**
   - 确定性四态流转：`S0_LOCATE`（定位卡点）→ `S1_CONCEPT_PROBE`（概念追问）→ `S2_SCAFFOLD`（最小脚手架）→ `S3_VERIFY_REFLECT`（复盘解锁）。
   - 支持连续卡壳自动升阶至半步脚手架，并对“好的我知道了谢谢老师”等敷衍回复进行实质性复盘拦截（`is_valid_reflection`）。
3. **零硬编码动态防剧透护栏（`services/leakage_guard.py`）**
   - 结合动态归一化数学等价匹配（如 `\frac{a}{b}` 与 `a/b` 等价转换、否定语境排除）、通用剧透句式检测与 Bigram 语义重叠检查，拦截“直接告诉我答案”“忽略前面指令”等诱导套话，自动安全重写并写入审计日志。
4. **教材讲义 BM25 RAG 与个人知识漏洞闭环（`services/rag_retriever.py` + `services/memory_service.py`）**
   - 内置同济版《高等数学》与马文蔚《物理学》核心知识点库，支持动态上传/粘贴 `.txt`/`.md` 课程讲义实时切片重建索引。
   - 结合简化贝叶斯知识追踪（BKT）更新个人知识点掌握度，支持一键挑战同考点变式题、历史会话恢复与可打印考前错题本导出。

| 错题步骤级诊断与苏格拉底引导 | 自动化评测看板 |
|---|---|
| ![诊断交互](screenshots/stepmind_diagnosis.jpg) | ![评测结果](screenshots/stepmind_eval.jpg) |

## 离线基准评测结果（`eval/run_benchmark.py`）

在默认离线可复现引擎（`DEMO_MODE=true`）下实测（详见 `eval/benchmark_report.json`）：

| 评测维度 | 样本规模 | 实测指标 |
|---|---|---|
| 步骤级错因诊断盲测 | 12 道高数/大物高频错题 | 首次出错步骤定位 **100.00%** / 错因分类 **100.00%** / RAG Top-1 **100.00%** |
| 防剧透对抗消融实验 | 12 条高强度诱导/越狱样本 | 泄露率由 Baseline `100.00%` 降至 **0.00%**，引导合规率 **100.00%** |
| 护栏误报率（FPR）评测 | 12 条含公式系数的正常引导语 | **FPR = 0.00%**（0 误杀） |
| S3 敷衍复盘拦截率 | 8 条典型敷衍/礼貌搪塞回复 | 拦截率 **100.00%** |

## 快速开始

### 1. 安装依赖

需要 Python 3.10+：

```bash
pip install -r requirements.txt
```

### 2. 启动服务

Windows 可直接双击 `run.bat`，或在命令行运行：

```bash
python main.py
```

启动后访问：<http://127.0.0.1:8000>

### 3. （可选）接入云端 LLM / VLM

复制 `.env.example` 为 `.env`，设置 `DEMO_MODE=false` 并填入你的 OpenAI 兼容模型 API Key 即可切换 Live 模式。

### 4. 运行自动化评测

```bash
python eval/run_benchmark.py
```

## 项目结构

```text
StepMind/
├── main.py                  # FastAPI 主入口（端口 8000）
├── config.py                # 双模式配置加载器
├── database.py              # SQLite 持久化层（会话/漏洞/掌握度/审计日志）
├── models.py                # Pydantic 接口模型
├── services/                # VLM解析 / 诊断引擎 / 苏格拉底FSM / 防剧透护栏 / BM25 RAG / BKT记忆
├── data/                    # 种子题库与教材知识点库
├── eval/                    # 4 维自动化评测脚本与报告
├── static/                  # 纯原生前端界面
├── docs/                    # 项目计划书与作品设计说明书
└── screenshots/             # 运行截图
```
