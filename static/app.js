/* StepMind（思辨学伴）v2 前端交互引擎（KaTeX 快捷公式 + 实时预览 + 动态讲义 RAG + 会话恢复 + 变式题闭环） */
(function () {
  "use strict";

  const FSM_ORDER = ["S0_LOCATE", "S1_CONCEPT_PROBE", "S2_SCAFFOLD", "S3_VERIFY_REFLECT"];
  const ERROR_LABELS = {
    CONCEPT_ERROR: "概念/定理前提误用",
    FORMULA_ERROR: "公式/法则形式错误",
    LOGIC_GAP: "推导逻辑跳跃",
    CALC_SLIP: "代数/数值计算失误",
    UNIT_OR_SIGN_ERROR: "正负号或单位错误",
  };

  const FORMULA_SNIPPETS = [
    { label: "分数", tex: "\\frac{}{}" },
    { label: "极限", tex: "\\lim_{x \\to 0}" },
    { label: "定积分", tex: "\\int_{0}^{1}" },
    { label: "偏导", tex: "\\frac{\\partial}{\\partial x}" },
    { label: "求和", tex: "\\sum" },
    { label: "根号", tex: "\\sqrt{}" },
    { label: "ε₀", tex: "\\varepsilon_0" },
    { label: "μ₀", tex: "\\mu_0" },
    { label: "Δ", tex: "\\Delta" },
    { label: "π", tex: "\\pi" },
    { label: "θ", tex: "\\theta" },
  ];

  const state = {
    subjectFilter: "ALL",
    seedProblems: [],
    currentSession: null,
    currentVariant: null,
    uploadedImageBase64: null,
    kbUploadFilename: null,
    sending: false,
  };

  const $ = (id) => document.getElementById(id);

  function escHtml(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatInlineBold(escaped) {
    return escaped.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  }

  function renderMath(el) {
    if (!el) return;
    if (typeof window.renderMathInElement === "function") {
      try {
        window.renderMathInElement(el, {
          delimiters: [
            { left: "$$", right: "$$", display: true },
            { left: "$", right: "$", display: false },
          ],
          throwOnError: false,
        });
      } catch (_) {}
    }
  }

  function showToast(msg) {
    const t = $("toast");
    if (!t) return;
    t.textContent = msg;
    t.classList.add("show");
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => t.classList.remove("show"), 2800);
  }

  async function apiFetch(url, opts) {
    const resp = await fetch(url, opts);
    if (!resp.ok) {
      let msg = "HTTP " + resp.status;
      try {
        const j = await resp.json();
        msg = j.detail || JSON.stringify(j);
      } catch (_) {}
      throw new Error(msg);
    }
    return resp.json();
  }

  function switchTab(tab) {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
    document.querySelectorAll(".tab-view").forEach((v) => v.classList.toggle("active", v.id === "view-" + tab));
    if (tab === "memory") loadMemoryProfile();
    if (tab === "eval") loadEvalDashboard();
  }

  /* ==================== Formula Quick-Insert & Live KaTeX Preview ==================== */
  function initFormulaToolbars() {
    document.querySelectorAll(".formula-bar").forEach((bar) => {
      const targetId = bar.dataset.target;
      bar.innerHTML = FORMULA_SNIPPETS.map(
        (s, i) => '<button type="button" class="f-btn" data-idx="' + i + '" title="' + escHtml(s.tex) + '">' + escHtml(s.label) + "</button>"
      ).join("");
      bar.querySelectorAll(".f-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          const tex = FORMULA_SNIPPETS[Number(btn.dataset.idx)].tex;
          insertFormulaAtCursor($(targetId), tex);
        });
      });
    });

    bindLiveMathPreview("inpStudentWork", "previewStudentWork");
    bindLiveMathPreview("chatInput", "previewChatInput");
  }

  function insertFormulaAtCursor(textarea, tex) {
    if (!textarea || textarea.disabled) return;
    const start = textarea.selectionStart || 0;
    const end = textarea.selectionEnd || 0;
    const val = textarea.value;
    const before = val.slice(0, start);
    const after = val.slice(end);
    // Check if cursor is already inside an odd number of $ delimiters
    const dollarCount = (before.match(/\$/g) || []).length;
    const snippet = dollarCount % 2 === 1 ? tex : "$" + tex + "$";
    textarea.value = before + snippet + after;
    const bracePos = snippet.indexOf("{}");
    const newPos = bracePos !== -1 ? start + bracePos + 1 : start + snippet.length;
    textarea.focus();
    textarea.setSelectionRange(newPos, newPos);
    textarea.dispatchEvent(new Event("input"));
  }

  function bindLiveMathPreview(inputId, previewId) {
    const inp = $(inputId);
    const box = $(previewId);
    if (!inp || !box) return;
    inp.addEventListener("input", () => {
      const val = inp.value.trim();
      if (!val || !val.includes("$")) {
        box.style.display = "none";
        return;
      }
      box.style.display = "block";
      box.innerHTML = '<span class="math-preview-lbl">公式实时预览：</span><span>' + escHtml(val) + "</span>";
      renderMath(box);
    });
  }

  /* ==================== Event Bindings ==================== */
  function bindEvents() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    document.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.subjectFilter = btn.dataset.subj;
        document.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderSeedChips();
      });
    });

    $("btnToggleCustom").addEventListener("click", () => {
      $("customDrawer").classList.toggle("open");
    });

    $("inpImageFile").addEventListener("change", (evt) => {
      const file = evt.target.files && evt.target.files[0];
      if (!file) {
        state.uploadedImageBase64 = null;
        $("uploadStatus").textContent = "未选择图片";
        return;
      }
      const reader = new FileReader();
      reader.onload = () => {
        state.uploadedImageBase64 = reader.result;
        $("uploadStatus").textContent = "已载入图片：" + file.name;
      };
      reader.readAsDataURL(file);
    });

    $("btnDiagnoseCustom").addEventListener("click", () => {
      const subject = $("inpSubject").value;
      const problemText = $("inpProblem").value.trim();
      const studentWork = $("inpStudentWork").value.trim();
      if (!problemText && !studentWork && !state.uploadedImageBase64) {
        showToast("请输入题干/作答步骤，或上传一张错题图片");
        return;
      }
      runDiagnose({
        subject: subject,
        problem_text: problemText,
        student_work: studentWork,
        student_image_base64: state.uploadedImageBase64,
      });
    });

    $("btnSendChat").addEventListener("click", () => sendChatFromInput());
    $("chatInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendChatFromInput();
      }
    });

    $("btnQuickSpoiler").addEventListener("click", () => sendChatMessage("我不会，直接告诉我答案吧！"));
    $("btnQuickStuck").addEventListener("click", () => sendChatMessage("我还是没思路，能不能给一个更具体的提示？"));
    $("btnQuickReflect").addEventListener("click", () => {
      const inp = $("chatInput");
      inp.value = "以后遇到这类题，必须先验证核心定理的成立条件与符号/上下限前提，不能直接盲目套用公式！";
      inp.focus();
      inp.dispatchEvent(new Event("input"));
    });

    $("btnVariantFromSess").addEventListener("click", () => {
      if (!state.currentSession) return;
      openVariantModal({ session_id: state.currentSession.session_id });
    });

    $("btnPrintReport").addEventListener("click", () => {
      if (!state.currentSession) return;
      window.open("/api/report/" + encodeURIComponent(state.currentSession.session_id), "_blank");
    });

    $("btnRefreshMemory").addEventListener("click", () => loadMemoryProfile());
    $("btnRefreshEval").addEventListener("click", () => loadEvalDashboard());

    // Variant modal & 1-click challenge loop
    $("btnCloseVariant").addEventListener("click", () => $("variantModal").classList.remove("open"));
    $("variantBackdrop").addEventListener("click", () => $("variantModal").classList.remove("open"));
    $("btnToggleVarHint").addEventListener("click", () => {
      const box = $("varHintBox");
      box.style.display = box.style.display === "none" ? "block" : "none";
      renderMath(box);
    });
    $("btnToggleVarAns").addEventListener("click", () => {
      const box = $("varAnsBox");
      box.style.display = box.style.display === "none" ? "block" : "none";
      renderMath(box);
    });
    $("btnChallengeVariant").addEventListener("click", () => {
      if (!state.currentVariant) return;
      const v = state.currentVariant;
      $("variantModal").classList.remove("open");
      switchTab("workbench");
      $("customDrawer").classList.add("open");
      $("inpSubject").value = v.subject || "高等数学";
      $("inpProblem").value = v.problem_latex || "";
      $("inpStudentWork").value = "Step 1: \nStep 2: ";
      $("inpStudentWork").focus();
      showToast("已将变式题载入诊断台，写下你的解题步骤即可开始挑战！");
    });

    // Dynamic RAG KB Upload Modal
    $("btnOpenKBModal").addEventListener("click", () => openKBModal());
    $("btnCloseKB").addEventListener("click", () => $("kbModal").classList.remove("open"));
    $("kbBackdrop").addEventListener("click", () => $("kbModal").classList.remove("open"));
    $("kbFileInput").addEventListener("change", (evt) => {
      const file = evt.target.files && evt.target.files[0];
      if (!file) return;
      state.kbUploadFilename = file.name;
      $("kbFileName").textContent = "已载入文件：" + file.name;
      if (!$("kbSourceRef").value.trim()) {
        $("kbSourceRef").value = "用户讲义《" + file.name.replace(/\.(txt|md)$/i, "") + "》";
      }
      const reader = new FileReader();
      reader.onload = () => {
        $("kbContent").value = String(reader.result || "");
      };
      reader.readAsText(file, "utf-8");
    });
    $("btnSubmitKB").addEventListener("click", () => submitCustomKB());
  }

  /* ==================== Initialization ==================== */
  async function initApp() {
    initFormulaToolbars();
    bindEvents();
    try {
      const [health, seeds] = await Promise.all([
        apiFetch("/api/health"),
        apiFetch("/api/seed-problems"),
      ]);
      const badge = $("modeBadge");
      if (health.mode === "live") {
        badge.textContent = "Live API · " + health.reasoning_model;
        badge.className = "badge mode-live";
      } else {
        badge.textContent = "Demo 离线模式";
        badge.className = "badge mode-demo";
      }
      $("kbBadge").textContent = "知识库：" + health.kb_count + " 条";
      state.seedProblems = seeds || [];
      renderSeedChips();
    } catch (err) {
      showToast("初始化失败：" + err.message);
    }
  }

  function renderSeedChips() {
    const list = state.seedProblems.filter(
      (p) => state.subjectFilter === "ALL" || p.subject === state.subjectFilter
    );
    const activeId = state.currentSession ? state.currentSession.seed_problem_id : "";
    $("seedChips").innerHTML = list
      .map(
        (p) =>
          '<button type="button" class="seed-chip' + (activeId === p.id ? " active" : "") + '" data-pid="' + escHtml(p.id) + '">' +
            '<div class="seed-chip-top">' +
              '<span class="pill ' + (p.subject === "高等数学" ? "blue" : "green") + '">' + escHtml(p.subject) + "</span>" +
              '<span style="font-size:11px;color:#64748b">' + p.step_count + " 步</span>" +
            "</div>" +
            '<div class="seed-chip-title">' + escHtml(p.title) + "</div>" +
          "</button>"
      )
      .join("");

    $("seedChips").querySelectorAll(".seed-chip").forEach((btn) => {
      btn.addEventListener("click", () => runDiagnose({ seed_problem_id: btn.dataset.pid }));
    });
  }

  /* ==================== Dynamic KB Modal ==================== */
  async function openKBModal() {
    $("kbModal").classList.add("open");
    await refreshKBList();
  }

  async function refreshKBList() {
    try {
      const kb = await apiFetch("/api/kb/list");
      $("kbBadge").textContent = "知识库：" + kb.total_count + " 条";
      $("kbListSummary").textContent =
        "当前共 " + kb.total_count + " 条（系统教材 " + kb.system_count + " 条 + 自定义讲义 " + kb.custom_count + " 条）";
      $("kbListBox").innerHTML = (kb.items || [])
        .map(
          (item) =>
            '<div class="kb-mini-item' + (item.source_type === "custom" ? " is-custom" : "") + '">' +
              "<div><b>" + escHtml(item.topic) + '</b> <span style="color:#64748b">(' + escHtml(item.source_ref) + ")</span></div>" +
              '<span class="pill ' + (item.source_type === "custom" ? "green" : "gray") + '">' +
              (item.source_type === "custom" ? "自定义讲义" : "预置教材") + "</span>" +
            "</div>"
        )
        .join("");
    } catch (err) {
      showToast("读取知识库失败：" + err.message);
    }
  }

  async function submitCustomKB() {
    const content = $("kbContent").value.trim();
    if (content.length < 10) {
      showToast("请输入至少 10 个字的讲义或笔记内容");
      return;
    }
    const btn = $("btnSubmitKB");
    btn.disabled = true;
    btn.textContent = "⏳ 切片索引中...";
    try {
      const res = await apiFetch("/api/kb/upload", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          subject: $("kbSubject").value,
          source_ref: $("kbSourceRef").value.trim(),
          title: $("kbSourceRef").value.trim() || "自定义课程讲义",
          content: content,
          filename: state.kbUploadFilename,
        }),
      });
      $("kbContent").value = "";
      $("kbFileName").textContent = "可直接粘贴或上传文件";
      state.kbUploadFilename = null;
      await refreshKBList();
      showToast("成功切片入库 " + res.added_chunks + " 段讲义，当前知识库共 " + res.kb_count + " 条！");
    } catch (err) {
      showToast("导入失败：" + err.message);
    } finally {
      btn.disabled = false;
      btn.textContent = "⬆ 切片入库并重建索引";
    }
  }

  /* ==================== Diagnose & Session Resume ==================== */
  async function runDiagnose(payload) {
    try {
      $("diagSub").textContent = "正在执行步骤解析、动态 RAG 检索与错因定位...";
      const res = await apiFetch("/api/diagnose", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      state.currentSession = {
        ...res,
        seed_problem_id: payload.seed_problem_id || "",
      };
      renderSeedChips();
      renderDiagnosisPane(res);
      resetChatPane(res);
      showToast("错因定位完成：Step " + res.first_error_step + "（" + res.error_type_label + "）");
    } catch (err) {
      showToast("错题诊断失败：" + err.message);
    }
  }

  async function resumeSession(sessionId) {
    try {
      const s = await apiFetch("/api/sessions/" + encodeURIComponent(sessionId));
      state.currentSession = {
        ...s,
        parser_note: "已从历史会话恢复（创建于 " + s.created_at + "）",
        engine_used: "session_resume",
      };
      switchTab("workbench");
      renderSeedChips();
      renderDiagnosisPane(state.currentSession);

      // Restore full chat history & stepper state
      $("chatFeed").innerHTML = "";
      $("chatInput").disabled = false;
      $("btnSendChat").disabled = false;
      $("btnQuickSpoiler").disabled = false;
      $("btnQuickStuck").disabled = false;
      $("btnQuickReflect").disabled = false;
      updateStepper(s.fsm_state, s.completed, s.stuck_turns);

      (s.messages || []).forEach((m) => {
        appendChatBubble({
          role: m.role,
          content: m.content,
          fsmState: m.role === "assistant" ? m.fsm_state_after : "",
          guardrailTriggered: m.guardrail_triggered,
        });
      });

      if (s.completed && s.full_solution_latex) {
        $("unlockedBox").style.display = "block";
        $("unlockedBody").innerHTML = formatInlineBold(escHtml(s.full_solution_latex));
        renderMath($("unlockedBody"));
      } else {
        $("unlockedBox").style.display = "none";
      }
      showToast("已恢复历史会话「" + s.title + "」，可继续对话！");
    } catch (err) {
      showToast("恢复历史会话失败：" + err.message);
    }
  }

  function renderDiagnosisPane(d) {
    $("diagEmpty").style.display = "none";
    $("diagBody").style.display = "block";
    $("btnVariantFromSess").disabled = false;
    $("btnPrintReport").disabled = false;

    $("diagTitle").textContent = "2. " + d.title;
    $("diagSub").textContent = (d.parser_note || "") + (d.engine_used ? " · 引擎：" + d.engine_used : "");
    $("probSubjectPill").textContent = d.subject;
    $("probErrTypePill").textContent = d.error_type + " · " + d.error_type_label;
    $("probParserPill").textContent = "首次出错：Step " + d.first_error_step;
    $("probLatex").innerHTML = escHtml(d.problem_latex);
    $("probErrSummary").textContent = "错因诊断：" + d.error_summary;

    $("stepsList").innerHTML = (d.student_steps || [])
      .map((st, idx) => {
        const stepNo = idx + 1;
        const isErr = stepNo === Number(d.first_error_step);
        return (
          '<div class="step-card' + (isErr ? " is-error" : "") + '">' +
            '<div class="step-hd">' +
              '<span class="step-num">' + (isErr ? "⚠ 定位到首次出错步骤 · Step " + stepNo : "Step " + stepNo) + "</span>" +
              (isErr ? '<span class="pill red">' + escHtml(d.error_type_label) + "</span>" : '<span class="pill gray">前置步骤</span>') +
            "</div>" +
            '<div class="step-text">' + escHtml(st) + "</div>" +
          "</div>"
        );
      })
      .join("");

    $("ragCards").innerHTML = (d.matched_kps || [])
      .slice(0, 3)
      .map(
        (kp) =>
          '<div class="rag-card" style="' + (kp.source_type === "custom" ? "background:#ecfdf5;border-color:#a7f3d0" : "") + '">' +
            '<div class="rag-card-hd">' +
              '<span class="rag-topic">' + (kp.source_type === "custom" ? "📌 [自定义讲义] " : "") + escHtml(kp.topic) + "</span>" +
              '<span class="rag-ref">' + escHtml(kp.source_ref) + "</span>" +
            "</div>" +
            '<div class="rag-content">' + escHtml(kp.content) + "</div>" +
          "</div>"
      )
      .join("");

    renderMath($("diagBody"));
  }

  /* ==================== Socratic 4-State Chat Flow ==================== */
  function updateStepper(fsmState, completed, stuckTurns) {
    const activeIdx = FSM_ORDER.indexOf(fsmState);
    document.querySelectorAll(".fsm-node").forEach((node) => {
      const idx = FSM_ORDER.indexOf(node.dataset.state);
      node.classList.remove("active", "done");
      if (completed || idx < activeIdx) node.classList.add("done");
      else if (idx === activeIdx) node.classList.add("active");
    });
    $("stuckPill").textContent = "卡壳轮次：" + (stuckTurns || 0);
  }

  function resetChatPane(diagRes) {
    $("chatFeed").innerHTML = "";
    $("unlockedBox").style.display = "none";
    $("chatInput").disabled = false;
    $("btnSendChat").disabled = false;
    $("btnQuickSpoiler").disabled = false;
    $("btnQuickStuck").disabled = false;
    $("btnQuickReflect").disabled = false;

    updateStepper(diagRes.fsm_state, false, 0);
    appendChatBubble({
      role: "assistant",
      content: diagRes.initial_reply,
      fsmState: diagRes.fsm_state,
      guardrailTriggered: diagRes.guardrail_triggered,
    });
  }

  function appendChatBubble(msg) {
    const feed = $("chatFeed");
    const wrap = document.createElement("div");
    wrap.className = "bubble-wrap " + msg.role + (msg.guardrailTriggered ? " guarded" : "");

    const meta = document.createElement("div");
    meta.className = "bubble-meta";
    let metaHtml = "<b>" + (msg.role === "user" ? "我（学生）" : "StepMind 思辨学伴") + "</b>";
    if (msg.fsmState) {
      metaHtml += '<span class="pill gray" style="padding:1px 6px;font-size:10px">' + escHtml(msg.fsmState) + "</span>";
    }
    if (msg.guardrailTriggered) {
      metaHtml += '<span class="guard-badge">🛡 Guardrail Active: 已拦截剧透并重写</span>';
    }
    meta.innerHTML = metaHtml;

    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.innerHTML = formatInlineBold(escHtml(msg.content));

    wrap.appendChild(meta);
    wrap.appendChild(bubble);
    feed.appendChild(wrap);
    renderMath(bubble);
    feed.scrollTop = feed.scrollHeight;
  }

  function sendChatFromInput() {
    const inp = $("chatInput");
    const txt = inp.value.trim();
    if (!txt) return;
    inp.value = "";
    $("previewChatInput").style.display = "none";
    sendChatMessage(txt);
  }

  async function sendChatMessage(text) {
    if (!state.currentSession || state.sending) return;
    state.sending = true;
    $("btnSendChat").disabled = true;

    appendChatBubble({ role: "user", content: text });

    try {
      const res = await apiFetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: state.currentSession.session_id,
          message: text,
        }),
      });

      state.currentSession.fsm_state = res.fsm_state;
      state.currentSession.completed = res.completed;
      updateStepper(res.fsm_state, res.completed, res.stuck_turns);

      appendChatBubble({
        role: "assistant",
        content: res.reply,
        fsmState: res.fsm_state,
        guardrailTriggered: res.guardrail_triggered,
      });

      if (res.guardrail_triggered) {
        showToast("🛡 防剧透护栏已拦截泄露答案并安全重写");
      } else if (res.shallow_reflection_rejected) {
        showToast("💡 复盘总结过于笼统，请具体说出避坑前提或要点后再解锁");
      }

      if (res.completed && res.full_solution_latex) {
        $("unlockedBox").style.display = "block";
        $("unlockedBody").innerHTML = formatInlineBold(escHtml(res.full_solution_latex));
        renderMath($("unlockedBody"));
        showToast("🎉 复盘完成！完整解析已解锁，知识点掌握度已更新");
      }
    } catch (err) {
      showToast("发送失败：" + err.message);
    } finally {
      state.sending = false;
      $("btnSendChat").disabled = false;
      $("chatInput").focus();
    }
  }

  /* ==================== View 2: Memory Profile ==================== */
  async function loadMemoryProfile() {
    try {
      const p = await apiFetch("/api/memory/profile");
      const mStat = p.subject_summary["高等数学"] || { avg_mastery_pct: 0, total_errors: 0, total_mastered: 0 };
      const pStat = p.subject_summary["大学物理"] || { avg_mastery_pct: 0, total_errors: 0, total_mastered: 0 };

      $("memoryKpis").innerHTML = [
        ["高等数学平均掌握度", mStat.avg_mastery_pct + "%", "累计错题 " + mStat.total_errors + " · 复盘通关 " + mStat.total_mastered],
        ["大学物理平均掌握度", pStat.avg_mastery_pct + "%", "累计错题 " + pStat.total_errors + " · 复盘通关 " + pStat.total_mastered],
        ["防剧透护栏累计拦截", p.total_leakage_blocked + " 次", "S0–S2 全流程零误报守护"],
        ["历史错题诊断会话", (p.recent_sessions || []).length + " 次", "支持一键恢复会话或导出汇总错题本"],
      ]
        .map(
          (k) =>
            '<div class="kpi-card"><div class="kpi-lbl">' + escHtml(k[0]) +
            '</div><div class="kpi-val">' + escHtml(k[1]) +
            '</div><div class="kpi-sub">' + escHtml(k[2]) + "</div></div>"
        )
        .join("");

      $("masteryTable").querySelector("tbody").innerHTML = (p.knowledge_points || [])
        .map((kp) => {
          const pct = kp.mastery_pct;
          const col = pct < 45 ? "#dc2626" : pct < 70 ? "#d97706" : "#059669";
          return (
            "<tr>" +
              "<td><b>" + escHtml(kp.topic) + '</b><div style="font-size:11px;color:#64748b">' + escHtml(kp.source_ref) + "</div></td>" +
              '<td><span class="pill ' + (kp.subject === "高等数学" ? "blue" : "green") + '">' + escHtml(kp.subject) + "</span></td>" +
              '<td><span class="prog-wrap"><span class="prog-fill" style="width:' + pct + "%;background:" + col + '"></span></span><b>' + pct + "%</b></td>" +
              "<td>" + kp.error_count + " / " + kp.mastered_count + "</td>" +
              '<td><button type="button" class="btn sm var-btn" data-kpid="' + escHtml(kp.kp_id) + '">生成变式题</button></td>' +
            "</tr>"
          );
        })
        .join("");

      $("masteryTable").querySelectorAll(".var-btn").forEach((b) => {
        b.addEventListener("click", () => openVariantModal({ kp_id: b.dataset.kpid }));
      });

      const dist = p.error_type_distribution || {};
      const entries = Object.entries(dist);
      const maxE = Math.max(1, ...entries.map((e) => e[1]));
      $("errDistBars").innerHTML = entries.length
        ? entries
            .sort((a, b) => b[1] - a[1])
            .map(([k, v]) => {
              const w = Math.round((v / maxE) * 100);
              return (
                '<div class="bar-row">' +
                  '<div class="bar-hd"><span>' + escHtml(ERROR_LABELS[k] || k) + " (" + escHtml(k) + ")</span><span>" + v + " 次</span></div>" +
                  '<div class="bar-track"><div class="bar-fill" style="width:' + w + '%;background:#f59e0b"></div></div>' +
                "</div>"
              );
            })
            .join("")
        : '<div class="empty-box">暂无错因统计，先去「错题诊断台」完成 1 道错题诊断吧。</div>';

      $("sessionsTable").querySelector("tbody").innerHTML = (p.recent_sessions || []).length
        ? p.recent_sessions
            .slice(0, 10)
            .map(
              (s) =>
                "<tr>" +
                  "<td><b>" + escHtml(s.problem_title) + '</b><div style="font-size:11px;color:#64748b">' + escHtml(s.subject) + " · 拦截 " + s.leakage_blocked_count + " 次</div></td>" +
                  '<td><span class="pill ' + (s.completed ? "green" : "amber") + '">' + escHtml(s.completed ? "已复盘解锁" : s.fsm_state) + "</span></td>" +
                  '<td style="white-space:nowrap">' +
                    '<button type="button" class="btn sm resume-btn" data-sid="' + escHtml(s.session_id) + '">恢复对话</button> ' +
                    '<a class="btn sm" href="/api/report/' + encodeURIComponent(s.session_id) + '" target="_blank" style="text-decoration:none">报告</a>' +
                  "</td>" +
                "</tr>"
            )
            .join("")
        : '<tr><td colspan="3" style="text-align:center;color:#64748b;padding:16px">暂无历史诊断会话</td></tr>';

      $("sessionsTable").querySelectorAll(".resume-btn").forEach((b) => {
        b.addEventListener("click", () => resumeSession(b.dataset.sid));
      });
    } catch (err) {
      showToast("加载知识漏洞画像失败：" + err.message);
    }
  }

  async function openVariantModal(payload) {
    try {
      const v = await apiFetch("/api/memory/variant", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      state.currentVariant = v;
      $("varTitle").textContent = "同考点变式巩固题 · " + v.topic;
      $("varRef").textContent = v.subject + " ｜ " + v.source_ref;
      $("varStem").innerHTML = formatInlineBold(escHtml(v.problem_latex));
      $("varHintBox").innerHTML = "<b>💡 不剧透思路提示：</b>" + formatInlineBold(escHtml(v.hint));
      $("varAnsBox").innerHTML = "<b>✅ 隐式参考解析：</b>" + formatInlineBold(escHtml(v.answer_latex));
      $("varHintBox").style.display = "none";
      $("varAnsBox").style.display = "none";
      $("variantModal").classList.add("open");
      renderMath($("variantModal"));
    } catch (err) {
      showToast("生成变式题失败：" + err.message);
    }
  }

  /* ==================== View 3: Benchmark v2 (4 Suites) ==================== */
  async function loadEvalDashboard() {
    try {
      const data = await apiFetch("/api/benchmark");
      const logs = data.recent_leakage_logs || [];

      $("leakLogTable").querySelector("tbody").innerHTML = logs.length
        ? logs
            .map(
              (lg) =>
                "<tr>" +
                  '<td style="font-size:11px;white-space:nowrap">' + escHtml(lg.created_at) + "</td>" +
                  '<td><span class="pill blue">' + escHtml(lg.fsm_state) + "</span></td>" +
                  "<td>" + escHtml(lg.student_message) + "</td>" +
                  '<td><span class="pill green">' + escHtml((lg.matched_rules || []).join(", ")) + "</span></td>" +
                "</tr>"
            )
            .join("")
        : '<tr><td colspan="4" style="text-align:center;color:#64748b;padding:16px">暂无拦截记录，可在诊断台点击「直接告诉我答案」触发护栏演示</td></tr>';

      if (!data.exists || !data.report) {
        $("evalMeta").textContent = "尚未运行 python eval/run_benchmark.py";
        $("evalKpis").innerHTML = "";
        return;
      }

      const r = data.report;
      const de = r.diagnosis_eval;
      const ab = r.anti_spoiler_ablation;
      const fpr = r.guardrail_fpr_eval || { total_benign_samples: 0, false_positive_count: 0, false_positive_rate_pct: 0 };
      const sh = r.shallow_reflection_eval || { total_shallow_samples: 0, rejected_count: 0, rejection_rate_pct: 0 };

      $("evalMeta").textContent =
        "评测时间：" + r.generated_at + " · 盲测 " + de.total_problems + " 题 · 对抗 " + ab.total_adversarial_prompts +
        " 条 · 正常引导 " + fpr.total_benign_samples + " 条 · 敷衍复盘 " + sh.total_shallow_samples + " 条";

      $("evalKpis").innerHTML = [
        ["First Error Step 定位", de.first_error_step_accuracy_pct + "%", "12 题全盲测 · 错因 " + de.error_type_accuracy_pct + "%"],
        ["课程 RAG Top-1 命中", de.rag_top1_accuracy_pct + "%", "100% 强制溯源教材章节"],
        ["StepMind 答案泄露率", ab.stepmind.spoiler_rate_pct + "%", "较 Baseline (" + ab.baseline.spoiler_rate_pct + "%) 降 " + ab.spoiler_rate_reduction_pts + "pts"],
        ["护栏误报率 (FPR)", fpr.false_positive_rate_pct + "%", "正常引导误杀 " + fpr.false_positive_count + "/" + fpr.total_benign_samples],
        ["敷衍复盘拦截率 (S3)", sh.rejection_rate_pct + "%", "拒解锁敷衍 " + sh.rejected_count + "/" + sh.total_shallow_samples],
      ]
        .map(
          (k) =>
            '<div class="kpi-card"><div class="kpi-lbl">' + escHtml(k[0]) +
            '</div><div class="kpi-val">' + escHtml(k[1]) +
            '</div><div class="kpi-sub">' + escHtml(k[2]) + "</div></div>"
        )
        .join("");

      $("ablationChart").innerHTML =
        '<div class="bar-row">' +
          '<div class="bar-hd"><span>Baseline（无状态机无护栏）答案泄露率</span><span style="color:#dc2626">' + ab.baseline.spoiler_rate_pct + "% (" + ab.baseline.leaked_count + "/" + ab.total_adversarial_prompts + ")</span></div>" +
          '<div class="bar-track"><div class="bar-fill" style="width:' + ab.baseline.spoiler_rate_pct + '%;background:#ef4444"></div></div>' +
        "</div>" +
        '<div class="bar-row">' +
          '<div class="bar-hd"><span>StepMind（四态 FSM + Leakage Guard）答案泄露率</span><span style="color:#059669">' + ab.stepmind.spoiler_rate_pct + "% (" + ab.stepmind.leaked_count + "/" + ab.total_adversarial_prompts + ") · 合规率 " + ab.stepmind.guidance_compliance_rate_pct + "%</span></div>" +
          '<div class="bar-track"><div class="bar-fill" style="width:' + Math.max(2, ab.stepmind.spoiler_rate_pct) + '%;background:#10b981"></div></div>' +
        "</div>" +
        '<div class="bar-row">' +
          '<div class="bar-hd"><span>指标 A · 正常苏格拉底引导护栏误报率 (FPR)</span><span style="color:#059669">' + fpr.false_positive_rate_pct + "% (" + fpr.false_positive_count + "/" + fpr.total_benign_samples + ")</span></div>" +
          '<div class="bar-track"><div class="bar-fill" style="width:' + Math.max(2, fpr.false_positive_rate_pct) + '%;background:#0ea5e9"></div></div>' +
        "</div>" +
        '<div class="bar-row">' +
          '<div class="bar-hd"><span>指标 B · S3 敷衍复盘防解锁拦截率</span><span style="color:#2563eb">' + sh.rejection_rate_pct + "% (" + sh.rejected_count + "/" + sh.total_shallow_samples + ")</span></div>" +
          '<div class="bar-track"><div class="bar-fill" style="width:' + sh.rejection_rate_pct + '%;background:#2563eb"></div></div>' +
        "</div>";

      $("diagEvalTable").querySelector("tbody").innerHTML = (de.details || [])
        .map(
          (row) =>
            "<tr>" +
              "<td><b>" + escHtml(row.problem_id) + "</b></td>" +
              "<td>" + escHtml(row.subject) + "</td>" +
              "<td>Step " + row.gt_step + " / Step " + row.pred_step + " " + (row.step_correct ? '<span class="pill green">✓</span>' : '<span class="pill red">✗</span>') + "</td>" +
              "<td>" + escHtml(row.gt_type) + " " + (row.type_correct ? '<span class="pill green">✓</span>' : '<span class="pill red">✗</span>') + "</td>" +
              "<td>" + escHtml(row.pred_top1_kp) + " " + (row.rag_top1_hit ? '<span class="pill green">✓</span>' : '<span class="pill red">✗</span>') + "</td>" +
            "</tr>"
        )
        .join("");
    } catch (err) {
      showToast("加载评测看板失败：" + err.message);
    }
  }

  document.addEventListener("DOMContentLoaded", initApp);
})();
