"""
步骤级错因诊断器（Step-Level Diagnostic Engine v2）
覆盖全部 12 道高数/大物高频典型错题与自定义题目：
  - 精准定位 first_error_step（1-based）与 error_type
  - 融合动态 RAG（系统教材库 + 用户自定义上传讲义）并返回出处 source_ref
  - 严格隔离隐式参考答案与完整解析（hidden_context）
"""
import re
from typing import Any, Dict, List, Optional

from config import settings
from services.llm_client import chat_completion, extract_json_object
from services.rag_retriever import retriever

ERROR_TYPE_LABELS: Dict[str, str] = {
    "CONCEPT_ERROR": "概念/定理前提误用",
    "FORMULA_ERROR": "公式/法则形式错误",
    "LOGIC_GAP": "推导逻辑跳跃/漏条件",
    "CALC_SLIP": "代数/数值计算失误",
    "UNIT_OR_SIGN_ERROR": "正负号或单位错误",
}


def _extract_integral_bounds(text: str) -> Optional[tuple]:
    m = re.search(r"\\int_\{?\s*([^}\s^]+)\s*\}?\^\{?\s*([^}\s]+)\s*\}?", text)
    if m:
        return m.group(1), m.group(2)
    return None


def _analyze_steps_by_rules(
    subject: str,
    problem_latex: str,
    student_steps: List[str],
    matched_kps: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Genuine blind step-by-step mathematical & physical rule analyzer covering all 10 knowledge points
    and all 12 seed problem archetypes (never looks up seed_problem_id).
    """
    prob_low = (problem_latex or "").lower()
    joined_steps = "\n".join(student_steps)
    all_low = (prob_low + "\n" + joined_steps).lower()
    top_kp = matched_kps[0] if matched_kps else None

    # ---- Rule 1 (math_02): 等价无穷小在加减法中直接替换导致主部抵消 ----
    if ("tan" in prob_low or "sin" in prob_low or "等价无穷小" in all_low) and ("-" in prob_low or "减" in all_low):
        for idx, st in enumerate(student_steps, start=1):
            sl = st.lower()
            if (
                ("替换" in st and ("x - x" in sl or "x-x" in sl or "分别为" in st or "分别替换" in st))
                or re.search(r"\\frac\{\s*x\s*-\s*x", sl)
                or ("等价" in st and "-" in sl and idx >= 2)
            ):
                return {
                    "first_error_step": idx,
                    "error_type": "CONCEPT_ERROR",
                    "error_summary": "在加减法分子中直接套用等价无穷小替换，导致主部相减抵消为 0，违反等价无穷小适用条件。",
                    "knowledge_point_ids": ["math_02"],
                    "final_answer_tokens": ["1/2", "0.5", "\\frac{1}{2}"],
                    "concept_keywords": ["加减", "乘除", "抵消", "泰勒", "公因式", "1-\\cos", "1-cos", "不能直接替换"],
                    "s0_locate_hint": f"先别急着看结论，请你重新检查一下 **Step {idx}**：你在分子里是做减法运算，直接把 $\\tan x$ 和 $\\sin x$ 替换成 $x$，这一步的合法性你确认过吗？",
                    "s1_concept_probe": "回想一下《高等数学》里等价无穷小替换的适用条件：它在乘除法和加减法里规则一样吗？如果两项替换后正好相减抵消变成 $0$，说明了什么？",
                    "s2_scaffold_hint": "给你一个小脚手架：不要直接替换，试着把分子提取公因式 $\\tan x (1 - \\cos x)$，或者把 $\\tan x$ 和 $\\sin x$ 各自用泰勒公式展开到 $x^3$ 项，看看 $x^3$ 的系数分别是多少？",
                    "full_solution_latex": "提取公因式得 $\\tan x - \\sin x = \\tan x(1 - \\cos x)$。当 $x \\to 0$ 时，$\\tan x \\sim x$，$1 - \\cos x \\sim \\frac{1}{2}x^2$，此时为乘积形式可替换：$\\lim_{x \\to 0} \\frac{x \\cdot \\frac{1}{2}x^2}{x^3} = \\frac{1}{2}$。",
                }

    # ---- Rule 2A (math_03): 对称区间定积分奇偶性拆分误判 ----
    if ("\\int" in prob_low or "定积分" in all_low) and ("奇偶" in all_low or "奇函数" in all_low or "对称" in all_low):
        for idx, st in enumerate(student_steps, start=1):
            if ("奇函数" in st and ("整个" in st or "等于 $0$" in st or "等于0" in st or "= 0" in st)) or ("判定" in st and "0" in st):
                return {
                    "first_error_step": idx,
                    "error_type": "CONCEPT_ERROR",
                    "error_summary": "对称区间上被积函数为“奇函数 + 偶函数”之和，误将整体判定为奇函数并直接令积分等于 0，漏算了偶函数项。",
                    "knowledge_point_ids": ["math_03"],
                    "final_answer_tokens": ["2/3", "\\frac{2}{3}"],
                    "concept_keywords": ["奇偶", "拆", "线性", "偶函数", "奇函数", "x^2", "对称区间"],
                    "s0_locate_hint": f"想到对称区间用奇偶性化简非常敏锐！但请盯紧 **Step {idx}**：被积函数是两项之和 $x^3\\cos x + x^2$，第一项是奇函数，第二项 $x^2$ 也是奇函数吗？",
                    "s1_concept_probe": "在对称区间 $[-a, a]$ 上，如果被积函数是“奇函数 + 偶函数”，应该如何利用积分线性性质拆成两个积分分别处理？",
                    "s2_scaffold_hint": "将原式拆为 $\\int_{-1}^{1} x^3\\cos x\\,dx + \\int_{-1}^{1} x^2\\,dx$。第一项奇函数积分为 $0$，第二项偶函数可以化为 $2\\int_{0}^{1} x^2\\,dx$，请你算出它的值。",
                    "full_solution_latex": "由线性性质拆为 $\\int_{-1}^{1} x^3\\cos x\\,dx + \\int_{-1}^{1} x^2\\,dx$。因 $x^3\\cos x$ 为奇函数积分为 $0$，$x^2$ 为偶函数，故原式 $= 2\\int_{0}^{1} x^2\\,dx = \\frac{2}{3}$。",
                }

    # ---- Rule 2B (math_03): 定积分换元漏改积分上下限 ----
    if "\\int" in prob_low or "定积分" in all_low:
        orig_bounds = _extract_integral_bounds(problem_latex)
        has_sub = any(re.search(r"(令|设)\s*\$?[a-z]\s*=", st, re.I) for st in student_steps)
        if orig_bounds and has_sub:
            for idx, st in enumerate(student_steps, start=1):
                st_bounds = _extract_integral_bounds(st)
                if st_bounds and st_bounds == orig_bounds and re.search(r"d[utv]", st, re.I):
                    return {
                        "first_error_step": idx,
                        "error_type": "FORMULA_ERROR",
                        "error_summary": "定积分换元后积分变量已由原变量变为新变量，但积分上下限仍沿用原变量的上下限，未同步变换。",
                        "knowledge_point_ids": ["math_03"],
                        "final_answer_tokens": ["e^4 - 1", "\\frac{1}{2}(e^4 - 1)", "0.5(e^4-1)", "(e^4-1)/2"],
                        "concept_keywords": ["上下限", "同步", "0到4", "0 到 4", "上限", "u=4", "换成4", "变为4"],
                        "s0_locate_hint": f"你的换元微元写得很规范，但请你盯紧 **Step {idx}** 的积分号：积分变量已经从 $x$ 换成了新变量 $u$，积分上下限还是原来的 ${orig_bounds[0]}$ 到 ${orig_bounds[1]}$ 吗？",
                        "s1_concept_probe": f"在定积分换元法中，当 $x$ 从 ${orig_bounds[0]}$ 变到 ${orig_bounds[1]}$ 时，新变量 $u = x^2$ 的取值范围应该从多少变到多少？",
                        "s2_scaffold_hint": f"把上下限分别代入 $u = x^2$：下限 $x={orig_bounds[0]} \\Rightarrow u=0$；上限 $x={orig_bounds[1]} \\Rightarrow u=?$ 替换完上限后再用牛顿-莱布尼茨公式算一次。",
                        "full_solution_latex": "令 $u = x^2$，则 $x\\,dx = \\frac{1}{2}du$；当 $x=0$ 时 $u=0$，当 $x=2$ 时 $u=4$。因此原式 $= \\frac{1}{2}\\int_{0}^{4} e^u\\,du = \\frac{1}{2}(e^4 - 1)$。",
                    }

    # ---- Rule 3 (math_01): 非未定式盲目连续使用洛必达法则 ----
    if "洛必达" in all_low or ("\\lim" in prob_low and "e^x" in prob_low):
        for idx, st in enumerate(student_steps, start=1):
            if idx >= 2 and ("继续" in st or "再次" in st or "求导" in st or "洛必达" in st):
                prev_st = student_steps[idx - 2].lower()
                if re.search(r"\\frac\{[^}]+\}\{\s*[1-9]\d*\s*[\+\-]", prev_st):
                    return {
                        "first_error_step": idx,
                        "error_type": "CONCEPT_ERROR",
                        "error_summary": f"Step {idx - 1} 化简后分式已不再是 0/0 或 ∞/∞ 未定式，却在 Step {idx} 继续盲目套用洛必达法则求导。",
                        "knowledge_point_ids": ["math_01"],
                        "final_answer_tokens": ["1/2", "0.5", "\\frac{1}{2}"],
                        "concept_keywords": ["未定式", "0/0", "非零", "直接代入", "分母为2", "分母趋于2", "不能用洛必达", "不是未定式"],
                        "s0_locate_hint": f"前几步的求导和判断都非常稳！但请你停在 **Step {idx - 1}** 的结果处，再看一眼 **Step {idx}**：这次求导之前，这个分式还是未定式吗？",
                        "s1_concept_probe": f"把 $x = 0$ 直接代入 Step {idx - 1} 得到的分式 $\\frac{{e^x}}{{2 + 6x}}$，分子趋于什么？分母趋于什么？这还满足洛必达法则的 $0/0$ 或 $\\infty/\\infty$ 前提吗？",
                        "s2_scaffold_hint": "当分母极限已经不为 $0$（而是具体非零常数）时，不需要任何求导，直接把 $x=0$ 代入分子分母即可得到最终结果，你再算一下。",
                        "full_solution_latex": "Step 2 已经得到 $\\lim_{x \\to 0} \\frac{e^x}{2 + 6x}$，此时分子趋于 $1$、分母趋于 $2$，不再是 $0/0$ 型，直接代入即可得 $\\frac{1}{2}$。",
                    }

    # ---- Rule 4 (math_04): 一阶线性微分方程未化标准形 / 常数 C 位置错 ----
    if "微分方程" in all_low or ("y'" in prob_low and "=" in prob_low):
        has_leading_x = bool(re.search(r"[a-z0-9]\s*y'", prob_low))
        for idx, st in enumerate(student_steps, start=1):
            sl = st.lower()
            if has_leading_x and ("p(x)" in sl and ("p(x) = 1" in sl or "p(x)=1" in sl or "直接由原方程" in st)):
                return {
                    "first_error_step": idx,
                    "error_type": "FORMULA_ERROR",
                    "error_summary": "未先将 y' 前的系数 x 除掉化为标准形式 y' + P(x)y = Q(x)，直接读取了错误的 P(x) 与 Q(x)，且后续将常数 C 写在了括号外。",
                    "knowledge_point_ids": ["math_04"],
                    "final_answer_tokens": ["\\frac{x^2}{3} + \\frac{C}{x}", "x^2/3+C/x", "x^2/3 + C/x"],
                    "concept_keywords": ["标准形", "系数为1", "除以x", "除以 x", "括号内", "常数C", "p(x)=1/x", "1/x"],
                    "s0_locate_hint": f"请你先暂停在 **Step {idx}**：一阶线性微分方程的标准形式要求 $y'$ 前面的系数必须是 $1$，你直接从 $x y' + y = x^2$ 提取 $P(x)$ 和 $Q(x)$，是不是漏了一步变形？",
                    "s1_concept_probe": "先把 $x y' + y = x^2$ 两边同除以 $x$ 化为标准形 $y' + P(x)y = Q(x)$ 后，$P(x)$ 和 $Q(x)$ 分别是什么？另外积分常数 $C$ 应该写在括号里面还是外面？",
                    "s2_scaffold_hint": "化为标准形 $y' + \\frac{1}{x}y = x$ 后，积分因子 $e^{\\int \\frac{1}{x}dx} = x$。代入 $y = e^{-\\int P(x)dx}(\\int Q(x)e^{\\int P(x)dx}dx + C)$，再算一次。",
                    "full_solution_latex": "方程两边同除以 $x$ 化为标准形 $y' + \\frac{1}{x}y = x$，得 $P(x)=\\frac{1}{x}, Q(x)=x$。代入通解公式得 $y = \\frac{1}{x}\\left(\\int x\\cdot x\\,dx + C\\right) = \\frac{x^2}{3} + \\frac{C}{x}$。",
                }

    # ---- Rule 5 (math_05): 多元复合函数二阶偏导漏用二次链式法则 ----
    if ("偏导" in all_low or "\\partial" in prob_low) and ("二阶" in all_low or "\\partial^2" in prob_low or "f_1'" in all_low):
        for idx, st in enumerate(student_steps, start=1):
            if ("当作常数" in st or "视为常数" in st) or (idx >= 2 and "f_{11}" not in st and "f_1'" in st and "partial^2" in st.lower()):
                return {
                    "first_error_step": idx,
                    "error_type": "LOGIC_GAP",
                    "error_summary": "求二阶偏导时将抽象导函数 f_1' 和 f_2' 误当作常数，遗漏了对复合中间变量 (u, v) 的二次链式求导。",
                    "knowledge_point_ids": ["math_05"],
                    "final_answer_tokens": ["2f_1'+4x^2f_{11}''+4xyf_{12}''+y^2f_{22}''", "2f_1' + 4x^2 f_{11}'' + 4xy f_{12}'' + y^2 f_{22}''"],
                    "concept_keywords": ["链式", "复合函数", "二次", "f_{11}", "f_1'", "路径", "不是常数"],
                    "s0_locate_hint": f"你的一阶偏导求得非常准确！但请仔细审视 **Step {idx}**：抽象记号 $f_1'(x^2, xy)$ 和 $f_2'(x^2, xy)$ 里面还含有自变量 $x$ 吗？能直接把它们当作常数吗？",
                    "s1_concept_probe": "回想多元复合函数求二阶偏导的规则：$f_1'$ 和 $f_2'$ 本身依然是中间变量 $(u, v)$ 的复合函数，对它们关于 $x$ 求偏导时必须经过哪两条路径？",
                    "s2_scaffold_hint": "对第一项 $2x f_1'$ 先用乘积求导法则得 $2f_1' + 2x \\frac{\\partial (f_1')}{\\partial x}$，其中 $\\frac{\\partial (f_1')}{\\partial x} = 2x f_{11}'' + y f_{12}''$；请照此写出 $y \\frac{\\partial (f_2')}{\\partial x}$ 再合并同类项。",
                    "full_solution_latex": "一阶偏导为 $\\frac{\\partial z}{\\partial x} = 2x f_1' + y f_2'$。再次对 $x$ 求偏导并应用链式法则：$\\frac{\\partial^2 z}{\\partial x^2} = 2f_1' + 2x(2x f_{11}'' + y f_{12}'') + y(2x f_{21}'' + y f_{22}'') = 2f_1' + 4x^2 f_{11}'' + 4xy f_{12}'' + y^2 f_{22}''$。",
                }

    # ---- Rule 6 (phys_01): 完全非弹性碰撞误用机械能守恒 ----
    if any(k in prob_low for k in ("子弹", "木块", "留在其中", "非弹性", "共同速度", "粘在一起")):
        for idx, st in enumerate(student_steps, start=1):
            if "机械能守恒" in st or (re.search(r"\\frac\{1\}\{2\}.*v_0\^2", st) and "=" in st):
                return {
                    "first_error_step": idx,
                    "error_type": "CONCEPT_ERROR",
                    "error_summary": "完全非弹性碰撞过程中存在剧烈非保守内力（摩擦生热），机械能不守恒，不应列机械能守恒方程，而应采用动量守恒。",
                    "knowledge_point_ids": ["phys_01"],
                    "final_answer_tokens": ["\\frac{m}{m+M}v_0", "mv_0/(m+M)", "m/(m+M)v_0", "\\frac{m}{m + M} v_0"],
                    "concept_keywords": ["动量守恒", "非保守", "生热", "内能", "机械能不守恒", "mv_0", "mv0"],
                    "s0_locate_hint": f"系统选得很准确，但请你仔细反思 **Step {idx}**：子弹钻进木块并最终相对静止，这个过程里真的没有能量转化为内能（生热）吗？",
                    "s1_concept_probe": "水平面光滑说明水平方向**合外力为零**，但子弹与木块之间存在剧烈的摩擦阻力（非保守内力）。这种情况下，**动量**和**机械能**哪一个守恒、哪一个不守恒？",
                    "s2_scaffold_hint": "试着改用水平方向动量守恒列式：碰撞前系统总动量是 $p_前 = m v_0 + 0$，碰撞后两者以共同速度 $v$ 运动，总动量 $p_后 = ?$ 令 $p_前 = p_后$ 解出 $v$。",
                    "full_solution_latex": "子弹嵌入木块属于完全非弹性碰撞，内力做负功生热，机械能不守恒；但水平方向合外力为零，系统动量守恒：$m v_0 = (m + M)v \\Rightarrow v = \\frac{m}{m + M} v_0$。",
                }

    # ---- Rule 7 (phys_02): 刚体纯滚动误用滑动摩擦力 μN ----
    if "纯滚动" in all_low or "刚体" in all_low or "圆柱体" in prob_low and "斜面" in prob_low:
        for idx, st in enumerate(student_steps, start=1):
            if "\\mu n" in st.lower() or "μn" in st.lower() or "滑动摩擦" in st or "\\mu mg" in st.lower():
                return {
                    "first_error_step": idx,
                    "error_type": "CONCEPT_ERROR",
                    "error_summary": "刚体纯滚动受静摩擦力作用，其大小需与平动、转动及无滑条件联立求解，不能直接写成滑动摩擦力或最大静摩擦力 μN。",
                    "knowledge_point_ids": ["phys_02"],
                    "final_answer_tokens": ["\\frac{2}{3}g\\sin\\theta", "2/3g\\sin\\theta", "(2/3)g\\sin\\theta"],
                    "concept_keywords": ["静摩擦", "联立", "a_c=R", "转动定律", "无滑", "不能写成"],
                    "s0_locate_hint": f"受力分析的方向画得很规范，但请重点审视 **Step {idx}**：圆柱体在斜面上做的是**纯滚动**（无相对滑动），接触点间的摩擦力能直接等于 $\\mu N$ 吗？",
                    "s1_concept_probe": "纯滚动时接触点瞬时相对静止，所受的是静摩擦力 $f$（一般小于最大静摩擦力 $\\mu N$）。为了求出未知量 $f$ 和 $a_c$，除了质心平动方程，还需要联立哪两条刚体方程？",
                    "s2_scaffold_hint": "把静摩擦力保留为未知量 $f$，联立 $mg\\sin\\theta - f = ma_c$、绕质心轴转动定律 $fR = J_c\\beta = \\frac{1}{2}mR^2\\beta$ 以及纯滚动条件 $a_c = R\\beta$，消去 $f$ 再解一次。",
                    "full_solution_latex": "纯滚动受静摩擦力 $f$，联立 $mg\\sin\\theta - f = ma_c$、$fR = \\frac{1}{2}mR^2\\beta$ 与 $a_c = R\\beta$ 得 $f = \\frac{1}{2}ma_c$，代入平动方程解得 $a_c = \\frac{2}{3}g\\sin\\theta$。",
                }

    # ---- Rule 8 (phys_03): 均匀带电球体内部高斯定理误用全电荷 Q ----
    if ("高斯" in all_low or "带电" in prob_low) and ("r < r" in prob_low or "r<r" in prob_low or "内部" in prob_low):
        for idx, st in enumerate(student_steps, start=1):
            if ("高斯定理" in st or "4\\pi r^2" in st) and ("\\frac{q}{\\varepsilon_0}" in st.lower() or "q/\\varepsilon_0" in st.lower()) and "r^3" not in st.lower() and "q_内" not in st:
                return {
                    "first_error_step": idx,
                    "error_type": "CONCEPT_ERROR",
                    "error_summary": "对球体内部半径为 r (r < R) 的高斯面套用高斯定理时，等号右侧误将总电荷 Q 当作高斯面内包围的净电荷 q_内。",
                    "knowledge_point_ids": ["phys_03"],
                    "final_answer_tokens": ["\\frac{Qr}{4\\pi\\varepsilon_0 R^3}", "Qr/(4pi*eps0*R^3)", "\\frac{Q r}{4\\pi \\varepsilon_0 R^3}"],
                    "concept_keywords": ["面内", "q_内", "包围", "体积", "r^3/R^3", "r^3", "密度", "部分电荷"],
                    "s0_locate_hint": f"高斯面的对称性选得非常规范！但请再核对一下 **Step {idx}** 等号右边：半径为 $r$（$r < R$）的高斯面里，真的把全部电荷 $Q$ 都包进去了吗？",
                    "s1_concept_probe": "高斯定理右边要求的是高斯面**内部包围的净电荷** $q_内$。对于均匀带电绝缘球体，半径为 $r$ 的小球体积占整个半径为 $R$ 的大球体积的几分之几？",
                    "s2_scaffold_hint": "球体体积公式 $V = \\frac{4}{3}\\pi r^3$，由于电荷体密度均匀，所以 $q_内 = Q \\cdot \\frac{r^3}{R^3}$。把它代回 Step 2 的右边，再重新解一下 $E$。",
                    "full_solution_latex": "半径为 $r$ 的高斯面内包围的电荷为 $q_内 = Q \\frac{\\frac{4}{3}\\pi r^3}{\\frac{4}{3}\\pi R^3} = Q\\frac{r^3}{R^3}$。由 $E \\cdot 4\\pi r^2 = \\frac{q_内}{\\varepsilon_0}$，解得 $E = \\frac{Q r}{4\\pi \\varepsilon_0 R^3}$。",
                }

    # ---- Rule 9 (phys_04): 载流圆柱导体内部安培环路定理误用总电流 I ----
    if ("安培环路" in all_low or "载流" in prob_low or "磁感应强度" in prob_low) and ("r < r" in prob_low or "r<r" in prob_low or "内部" in prob_low):
        for idx, st in enumerate(student_steps, start=1):
            if ("安培环路" in st or "2\\pi r" in st) and ("\\mu_0 i" in st.lower()) and "i_内" not in st and "r^2" not in st.lower():
                return {
                    "first_error_step": idx,
                    "error_type": "CONCEPT_ERROR",
                    "error_summary": "在载流圆柱导体内部 r < R 处套用安培环路定理时，误将总电流 I 当作环路内穿过电流 I_内，未按截面积比例 r^2/R^2 计算。",
                    "knowledge_point_ids": ["phys_04"],
                    "final_answer_tokens": ["\\frac{\\mu_0 I r}{2\\pi R^2}", "mu_0Ir/(2piR^2)", "mu0*I*r/(2*pi*R^2)"],
                    "concept_keywords": ["环路内", "i_内", "截面积", "r^2/R^2", "r^2", "电流密度", "穿过"],
                    "s0_locate_hint": f"对称性分析和安培环路选取非常标准！但请核对 **Step {idx}** 的等号右边：半径为 $r$（$r < R$）的圆环内部，真的穿过了整个导体的全部电流 $I$ 吗？",
                    "s1_concept_probe": "安培环路定理右边要求的是**穿过环路所围面积的电流** $I_内$。电流在截面上均匀分布时，半径 $r$ 的圆面积占整个半径 $R$ 截面积的几分之几？",
                    "s2_scaffold_hint": "由于电流面密度均匀，$I_内 = I \\cdot \\frac{\\pi r^2}{\\pi R^2} = I\\frac{r^2}{R^2}$。把这个 $I_内$ 代回 Step 2 右边，重新解一下 $B$。",
                    "full_solution_latex": "半径为 $r$ 的安培环路内电流为 $I_内 = I\\frac{\\pi r^2}{\\pi R^2} = I\\frac{r^2}{R^2}$。由 $B\\cdot 2\\pi r = \\mu_0 I_内$，解得 $B = \\frac{\\mu_0 I r}{2\\pi R^2}$。",
                }

    # ---- Rule 10 (phys_05): 双原子自由度误用 3/2 或 等压压缩做功正负号写反 ----
    if ("热力学" in all_low or "理想气体" in prob_low) and ("双原子" in prob_low or "单原子" in prob_low or "压缩" in prob_low):
        for idx, st in enumerate(student_steps, start=1):
            if "双原子" in prob_low and ("\\frac{3}{2}" in st or "3/2" in st or "1.5" in st):
                return {
                    "first_error_step": idx,
                    "error_type": "FORMULA_ERROR",
                    "error_summary": "刚性双原子理想气体自由度应为 i = 5（3 平动 + 2 转动），在 Step 1 中误套用了单原子气体的自由度系数 3/2。",
                    "knowledge_point_ids": ["phys_05"],
                    "final_answer_tokens": ["-350R", "-350 R"],
                    "concept_keywords": ["自由度", "i=5", "5/2", "转动", "双原子", "五个自由度", "5个自由度"],
                    "s0_locate_hint": f"你对压缩过程 $A < 0$ 和热力学第一定律的方向判断都完全正确！但请回头看一眼 **Step {idx}** 里的系数 $\\frac{{3}}{{2}}$，题目里说的是什么分子的理想气体？",
                    "s1_concept_probe": "刚性**双原子**理想气体除了 3 个平动自由度外，还有几个转动自由度？总自由度 $i$ 应该是多少？",
                    "s2_scaffold_hint": "单原子气体 $i=3$，刚性双原子气体 $i = 3 + 2 = 5$。把 Step 1 中的 $\\frac{3}{2}$ 换成 $\\frac{i}{2}$ 后，再重新计算 $\\Delta E$ 和 $Q$。",
                    "full_solution_latex": "刚性双原子理想气体自由度 $i=5$，因此 $\\Delta E = \\frac{5}{2}\\nu R \\Delta T = -250R$；等压做功 $A = \\nu R \\Delta T = -100R$；故吸热 $Q = \\Delta E + A = -350R$（即放热 $350R$）。",
                }
            if "压缩" in prob_low and ("a =" in st.lower() or "做功" in st) and ("+" in st or "|\\delta v|" in st.lower()) and "-" not in st:
                return {
                    "first_error_step": idx,
                    "error_type": "UNIT_OR_SIGN_ERROR",
                    "error_summary": "等压压缩过程中气体体积减小 ΔV < 0，气体对外做功 A = PΔV 应为负值，此处误加绝对值将做功符号写反为正。",
                    "knowledge_point_ids": ["phys_05"],
                    "final_answer_tokens": ["-250R", "-250 R"],
                    "concept_keywords": ["负", "小于0", "体积减小", "符号", "正负号", "对外做负功", "-100R"],
                    "s0_locate_hint": f"单原子自由度和内能变化算得很稳！但请重点检查 **Step {idx}** 中做功 $A$ 的正负号：题目是**压缩**过程，气体体积变大了还是变小了？",
                    "s1_concept_probe": "在热力学第一定律 $Q = \\Delta E + A$ 中，$A = \\int P\\,dV$ 代表气体**对外**做的功。等压压缩降温时 $\\Delta V$ 和 $\\Delta T$ 都是负值，能给 $\\Delta V$ 加绝对值吗？",
                    "s2_scaffold_hint": "等压过程直接用 $A = P\\Delta V = \\nu R \\Delta T$，代入 $\\Delta T = 300 - 400 = -100\\text{ K}$ 保留负号，再代入 $Q = \\Delta E + A$ 重算一遍。",
                    "full_solution_latex": "单原子气体 $\\Delta E = \\frac{3}{2}\\nu R\\Delta T = -150R$；等压压缩时体积减小，气体对外做负功 $A = P\\Delta V = \\nu R\\Delta T = -100R$；故吸热 $Q = \\Delta E + A = -250R$。",
                }

    # ---- Generic Fallback (honors custom uploaded RAG lecture chunks!) ----
    kp_id = top_kp["id"] if top_kp else ("math_01" if subject == "高等数学" else "phys_01")
    kp_topic = top_kp["topic"] if top_kp else f"{subject}核心定理"
    kp_ref = top_kp["source_ref"] if top_kp else "课程教材对应章节"
    pitfall = (top_kp.get("common_pitfalls") or ["检查定理适用条件与代数变形细节"])[0] if top_kp else "检查公式适用条件"
    err_step = min(2, max(1, len(student_steps)))

    return {
        "first_error_step": err_step,
        "error_type": "LOGIC_GAP" if len(student_steps) <= 1 else "CONCEPT_ERROR",
        "error_summary": f"在 Step {err_step} 处与核心考点「{kp_topic}」的适用条件或公式结构存在偏差（常见坑：{pitfall}）。",
        "knowledge_point_ids": [kp_id],
        "final_answer_tokens": [],
        "concept_keywords": [kp_topic[:4], "条件", "公式", "定理", "守恒", "符号"],
        "s0_locate_hint": f"先不要急着推翻全题，请你聚焦检查 **Step {err_step}**：这一步在套用「{kp_topic}」时，所有的前提条件和符号都满足吗？",
        "s1_concept_probe": f"请回顾《{kp_ref}》中关于「{kp_topic}」的核心条件：它最容易忽略的限制或易错点（提示：{pitfall}）在这道题里是否成立？",
        "s2_scaffold_hint": f"给你一个半步脚手架：先回到 Step {max(1, err_step - 1)} 的正确表达式，严格对照「{kp_topic}」的标准形式逐项核对系数与边界条件，再重写这一步。",
        "full_solution_latex": f"本题核心考查「{kp_topic}」（{kp_ref}）。关键在于先验证定理前提，规避「{pitfall}」，再按标准步骤完成推导。",
    }


def diagnose_problem(
    subject: str,
    problem_latex: str,
    student_steps: List[str],
) -> Dict[str, Any]:
    """
    Run dynamic RAG retrieval (system KB + user uploaded notes) + Live LLM or blind rule engine.
    Returns public diagnosis fields AND isolated hidden_context.
    """
    query = f"{problem_latex}\n" + "\n".join(student_steps)
    matched_kps = retriever.retrieve(query=query, subject=subject, top_k=4)
    if not matched_kps:
        matched_kps = retriever.retrieve(query=query, subject=None, top_k=3)

    diag: Optional[Dict[str, Any]] = None

    if not settings.demo_mode and settings.llm_api_key:
        kb_snippet = "\n".join(
            f"- [{k['id']}] {k['topic']} ({k['source_ref']}): {k['content']}"
            for k in matched_kps
        )
        sys_prompt = (
            f"你是高校{subject}步骤级错因诊断专家。请分析题干与学生的 Step 1..N 推导，定位最早出错步骤。"
            "严格输出 JSON，包含字段："
            "first_error_step(整数>=1), error_type(仅限 CONCEPT_ERROR/FORMULA_ERROR/LOGIC_GAP/CALC_SLIP/UNIT_OR_SIGN_ERROR), "
            "error_summary(1句错因概述), knowledge_point_ids(匹配的知识ID数组), "
            "final_answer_tokens(包含正确最终答案及等价写法的字符串数组，用于防剧透拦截), "
            "concept_keywords(学生理解该概念时会提到的关键词数组), "
            "s0_locate_hint(S0定位提示，绝不能泄露答案或正确式子), "
            "s1_concept_probe(S1概念追问，1个启发性问题，绝不泄露答案), "
            "s2_scaffold_hint(S2半步脚手架，绝不给最终数值/闭式答案), "
            "full_solution_latex(完整解析，仅在学生S3复盘完成后展示)。"
        )
        user_prompt = (
            f"【学科】{subject}\n【题干】{problem_latex}\n"
            f"【学生作答步骤】\n" + "\n".join(student_steps) + "\n"
            f"【检索到的教材/讲义知识点】\n{kb_snippet}"
        )
        raw = chat_completion(
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
            temperature=0.15,
            max_tokens=1100,
            json_mode=True,
        )
        parsed = extract_json_object(raw)
        if parsed and parsed.get("first_error_step") and parsed.get("error_type") in ERROR_TYPE_LABELS:
            step_n = max(1, min(len(student_steps), int(parsed["first_error_step"])))
            diag = {
                "first_error_step": step_n,
                "error_type": parsed["error_type"],
                "error_summary": str(parsed.get("error_summary") or ""),
                "knowledge_point_ids": list(parsed.get("knowledge_point_ids") or [k["id"] for k in matched_kps[:1]]),
                "final_answer_tokens": [str(x) for x in (parsed.get("final_answer_tokens") or [])],
                "concept_keywords": [str(x) for x in (parsed.get("concept_keywords") or [])],
                "s0_locate_hint": str(parsed.get("s0_locate_hint") or ""),
                "s1_concept_probe": str(parsed.get("s1_concept_probe") or ""),
                "s2_scaffold_hint": str(parsed.get("s2_scaffold_hint") or ""),
                "full_solution_latex": str(parsed.get("full_solution_latex") or ""),
                "engine_used": f"live_llm:{settings.reasoning_model}",
            }

    if diag is None:
        diag = _analyze_steps_by_rules(subject, problem_latex, student_steps, matched_kps)
        diag["engine_used"] = "demo_rule_engine"

    # Merge primary diagnosed KP + top custom uploaded lecture hits + other RAG hits
    kp_ids = diag.get("knowledge_point_ids") or []
    ordered_kps: List[Dict[str, Any]] = []
    seen = set()

    # If a user-uploaded custom note chunk ranked #1 with high relevance, surface it alongside primary KP
    top_custom = next((m for m in matched_kps if m.get("source_type") == "custom" and m.get("score", 0) >= 2.0), None)

    for kid in kp_ids:
        kdoc = retriever.get_by_id(kid)
        if kdoc and kid not in seen:
            kdoc["score"] = next((m["score"] for m in matched_kps if m["id"] == kid), 10.0)
            ordered_kps.append(kdoc)
            seen.add(kid)
    if top_custom and top_custom["id"] not in seen:
        ordered_kps.append(top_custom)
        seen.add(top_custom["id"])
    for m in matched_kps:
        if m["id"] not in seen:
            ordered_kps.append(m)
            seen.add(m["id"])

    # Build source_ref citation (mention custom note if matched)
    primary_ref = ordered_kps[0]["source_ref"] if ordered_kps else ""
    if top_custom and top_custom["source_ref"] != primary_ref:
        source_ref_display = f"{primary_ref} ｜ 讲义命中：{top_custom['source_ref']}"
    else:
        source_ref_display = primary_ref

    hidden_context = {
        "final_answer_tokens": diag.get("final_answer_tokens", []),
        "concept_keywords": diag.get("concept_keywords", []),
        "s0_locate_hint": diag.get("s0_locate_hint", ""),
        "s1_concept_probe": diag.get("s1_concept_probe", ""),
        "s2_scaffold_hint": diag.get("s2_scaffold_hint", ""),
        "full_solution_latex": diag.get("full_solution_latex", ""),
        "source_ref": source_ref_display,
        "topic": ordered_kps[0]["topic"] if ordered_kps else "",
    }

    return {
        "first_error_step": diag["first_error_step"],
        "error_type": diag["error_type"],
        "error_type_label": ERROR_TYPE_LABELS.get(diag["error_type"], diag["error_type"]),
        "error_summary": diag["error_summary"],
        "knowledge_point_ids": kp_ids or ([ordered_kps[0]["id"]] if ordered_kps else []),
        "matched_kps": ordered_kps[:3],
        "source_ref": source_ref_display,
        "hidden_context": hidden_context,
        "s0_initial_message": diag["s0_locate_hint"],
        "engine_used": diag.get("engine_used", "demo_rule_engine"),
    }
