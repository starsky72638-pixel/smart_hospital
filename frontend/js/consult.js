/**
 * 问诊页：对话流 + 附件 + Agent 阶段状态（第 46/47 节）。
 *
 * ⚠ 本页为什么用流式接口而不是 `POST /api/chat`
 * ---------------------------------------------
 * 一次问诊要跑十几个节点（图、多模态、风险、四个专科、融合），
 * 十几秒里页面没有任何变化，用户会以为卡死并反复点击。
 * 第 47 节因此要求展示「正在分析图片 / 正在进行眼科分析」这类阶段状态。
 *
 * 展示的层次
 * ----------
 *   · 步骤名  —— 前端 `STAGE_META` 给的演示文案（图标 + 说法）
 *   · 耗时    —— **前端本地计时**，不占后端契约
 *   · 内容    —— 后端 `StageEvent.digest`，节点跑完后带回来的
 *                **结构化产出**（症状字段 / 风险等级 / 图像观察 / 分诊专科）
 *
 * ⚠ 内容区装的是「结构化产出」，不是模型的 Chain of Thought
 * ------------------------------------------------------
 * 第 46 节不许把内部推理暴露给用户。这里展示的东西——抽到的症状、
 * 命中的危险信号、图片客观观察、被选中的专科——**本来就随最终答复
 * 交付给用户**，只是换了个位置放在过程时间轴上。允许与禁止的边界逐条
 * 写在后端 `app/graph/stage_digest.py` 的模块文档里，改这块前先读那里。
 *
 * ⚠ 跑完为什么自动折叠
 * ------------------
 * 完整链路上有十几步，全摊在对话流里会把真正的答复挤到屏幕外面去。
 * 折叠成一条栏之后答复正文紧跟在下方，想回看决策过程再点开；
 * 栏里带「N 步 · 总耗时」，演示时不用点开也知道系统跑了多久。
 * 步骤**内部**还会各自开合（跑的那一步展开、完成后收起，见
 * `createThinkingChain`），这是两级折叠。
 *
 * ⚠ 一条消息发出去之后，用户消息会立刻上屏（乐观渲染）
 * -------------------------------------------------
 * 后端的 `_prepare()` 也是**先落库用户消息再调模型**，两边一致：
 * 万一模型这一步崩了，用户至少能看到自己说过什么，而不是「我打的字没了」。
 */

(function (window, document) {
  "use strict";

  var API = window.API;

  var chat = document.getElementById("chat");
  var chatEmpty = document.getElementById("chat-empty");
  var input = document.getElementById("input");
  chatEmpty.addEventListener("click", function (event) {
    var sample = event.target.closest("[data-sample]");
    if (!sample || input.disabled) return;
    if (input.value.trim() && !window.confirm("用模拟示例替换当前草稿？")) return;
    input.value = sample.dataset.sample;
    input.dispatchEvent(new Event("input"));
    input.focus();
  });
  var fileInput = document.getElementById("file-input");
  var pickBtn = document.getElementById("pick-btn");
  var sendBtn = document.getElementById("send-btn");
  var resultBtn = document.getElementById("result-btn");
  var chipsBox = document.getElementById("chips");
  var followupBox = document.getElementById("followup");
  var emergencyBox = document.getElementById("emergency-box");
  var pageTitle = document.getElementById("page-title");

  /** 已上传、等待随下一轮发出的附件：`[{file_id, kind, name, size}]` */
  var pending = [];
  /** 当前会话 id */
  var sessionId = new URLSearchParams(location.search).get("session") || "";
  /** 正在跑一轮时为 true，防止重复发送 */
  var running = false;
  /** 当前这一轮的流，供「停止」调用 */
  var currentStream = null;

  API.renderNav("");
  if (!API.requireLogin()) {
    return;
  }
  API.ensureAuth().then(function (ok) {
    if (!ok) {
      return;
    }
    start();
  });

  function start() {
    if (sessionId) {
      loadSession(sessionId);
    } else {
      // 正常路径不会走到这里（首页先建会话再跳转）。留着是为了
      // 用户直接打开 /consult.html 时不至于白屏。
      API.request("POST", "/api/sessions", { title: "" })
        .then(function (session) {
          sessionId = session.id;
          history.replaceState(null, "", "/consult.html?session=" + session.id);
        })
        .catch(function (err) {
          API.showError(err.detail || "无法创建会话。");
        });
    }
  }

  /* ==================================================================
     会话历史
     ================================================================== */

  function loadSession(id) {
    API.request("GET", "/api/sessions/" + encodeURIComponent(id))
      .then(function (data) {
        pageTitle.textContent = data.title || "问诊";
        (data.messages || []).forEach(function (message) {
          renderMessage(message.role, message.content, message.attachment_ids, {
            risk: null,
            time: message.created_at,
          });
        });
        if ((data.messages || []).length) {
          chatEmpty.hidden = true;
        }
        applyRisk(data.risk_level, data.status === "emergency", []);
        scrollToBottom();
      })
      .catch(function (err) {
        API.showError(err.detail || "无法打开这个会话。");
      });
  }

  /* ==================================================================
     渲染
     ================================================================== */

  function scrollToBottom() {
    chat.scrollTop = chat.scrollHeight;
  }

  function renderMessage(role, content, attachmentIds, extra) {
    var options = extra || {};
    chatEmpty.hidden = true;

    var wrap = document.createElement("div");
    wrap.className = "msg " + (role === "user" ? "msg-user" : "msg-ai");

    var bubble = document.createElement("div");
    bubble.className = "bubble " + (role === "user" ? "bubble-user" : "bubble-ai");

    if (role === "user") {
      bubble.textContent = content; // 用户输入永远按纯文本显示
    } else {
      // 模型输出是 Markdown。`renderMarkdown` 内部先转义再拼标签，
      // 所以这里拼 innerHTML 是安全的（详见 api.js 的说明）。
      bubble.innerHTML = API.renderMarkdown(content);
    }

    if (attachmentIds && attachmentIds.length) {
      var box = document.createElement("div");
      box.className = "msg-attachments";
      bubble.insertBefore(box, bubble.firstChild);
      attachmentIds.forEach(function (fileId) {
        renderThumb(box, fileId);
      });
    }

    wrap.appendChild(bubble);

    var meta = document.createElement("div");
    meta.className = "msg-meta";
    var parts = [];
    if (options.time) {
      parts.push(API.formatTime(options.time));
    }
    if (options.names && options.names.length) {
      parts.push("已分析：" + options.names.join("、"));
    }
    meta.innerHTML = parts.map(API.escapeHtml).join(" · ");

    if (options.risk) {
      meta.insertAdjacentHTML("afterbegin", API.riskBadge(options.risk) + " ");
    }
    if (parts.length || options.risk) {
      wrap.appendChild(meta);
    }

    chat.appendChild(wrap);
    scrollToBottom();
    return wrap;
  }

  /** 把 file_id 渲染成一个缩略图或文件标签。 */
  function renderThumb(box, fileId) {
    API.fileInfo(fileId).then(
      function (info) {
        if (info.isImage) {
          var img = document.createElement("img");
          img.src = info.url;
          img.alt = "上传的图片";
          img.loading = "lazy";
          box.appendChild(img);
        } else {
          var chip = document.createElement("span");
          chip.className = "file-chip";
          chip.textContent = "检查报告";
          box.appendChild(chip);
        }
      },
      function () {
        var chip = document.createElement("span");
        chip.className = "file-chip";
        chip.textContent = "附件（无法加载）";
        box.appendChild(chip);
      }
    );
  }

  /* ==================================================================
     Agent 思考链（第 46/47 节）
     ================================================================== */

  /**
   * 阶段 → 展示元数据。
   *
   * 后端 `StageEvent.label` 是「正在做 XX」的通用文案，这里换成演示更直观的
   * 说法并补一个图标。**图标只是视觉锚点，不代表后端多推了一个阶段**——
   * 凡是这里没登记的阶段一律回退成后端 label，前端不发明阶段。
   */
  var STAGE_META = {
    input_guardrail: { icon: "🛡️", text: "前置安全检查与合规校验" },
    input_analysis: { icon: "🧠", text: "理解您的诉求与问诊意图" },
    multimodal_analysis: { icon: "🖼️", text: "解析上传的图片与检查报告" },
    symptom_extraction: { icon: "🔍", text: "提取核心症状与主诉特征" },
    risk_screening: { icon: "🛡️", text: "执行前置风险评估与急重症筛查" },
    emergency_response: { icon: "🚨", text: "识别到急症信号，立即给出就医提示" },
    followup_ask: { icon: "❓", text: "整理需要补充的关键信息" },
    specialist_dispatch: { icon: "🧭", text: "匹配相关专科" },
    specialty_analysis: { icon: "🩺", text: "分析相关专科信息" },
    result_fusion: { icon: "📋", text: "汇总分析信息" },
    risk_review: { icon: "🔎", text: "复核风险等级" },
    finalize: { icon: "📝", text: "整理最终答复" },
    output_guardrail: { icon: "🔒", text: "输出安全与合规检查" },
  };

  function stageMeta(event) {
    return (
      STAGE_META[event.stage] || {
        // 后端加了新阶段而前端还没跟上时，至少把后端文案显示出来，
        // 而不是显示一个空步骤
        icon: "▫️",
        text: event.label || event.stage || "处理中",
      }
    );
  }

  /**
   * 步骤跑完后停留多久再自动收起（毫秒）。
   *
   * 太短：内容一闪而过，等于没展示；太长：一串步骤会在屏幕上「滞留」，
   * 看不出推进感。900ms 是「够看清有一屏内容出现了」的下限。
   */
  var STEP_DWELL_MS = 900;

  /** `1234` → `1.2s`；`420` → `420ms`。 */
  function formatMs(ms) {
    if (ms < 1000) {
      return Math.round(ms) + "ms";
    }
    return (ms / 1000).toFixed(1) + "s";
  }

  /**
   * 创建思考链面板并返回操作它的函数。
   *
   * 面板挂在对话流里（而不是浮在页面上），因为它描述的是「这一轮正在发生
   * 什么」；跑完之后**自动折叠**成一条栏，点开可以回看整条决策链路。
   *
   * ⚠ 折叠为什么用 JS 量高度，而不是 CSS 的 `max-height` 固定值
   * -------------------------------------------------------
   * 步骤数是变化的（5 步的追问短路到 13 步的完整链路都出现过），
   * 写死一个上限要么裁掉后面的步骤，要么让短链路的折叠动画有一大段
   * 「先动了一下又不动了」。所以每次切换时按 `scrollHeight` 现算。
   *
   * ⚠ 折叠时刻意**不用** `max-height: none`
   * --------------------------------------
   * 展开后保留一个按 `scrollHeight` 量出来的具体上限，并挂一个 `resize`
   * 监听在窗口变化时重量一次：窗口变窄会让步骤文案换行、实际高度变大，
   * 上限不跟着走就会把最后几步裁掉。解成 `none` 就没有这个上限可以过渡，
   * 再收起时必须先写回具体数值并强制重排，反而更容易写错。
   *
   * ⚠ 并行专科为什么不合并成一行
   * --------------------------
   * 皮肤科和五官科是同一次 `Send` 派发、并行跑的。分成两行就能直接看出
   * 「两个专科同时在进行」，这正是演示想表达的多 Agent 协同；
   * 合成一行反而看不出并发，也看不出哪个专科先回来。
   *
   * ⚠ 没有附件时**不显示**图片分析那一步
   * ------------------------------------
   * `multimodal_analysis` 是固定的图节点，但没传附件时它直接短路返回
   * （实测耗时 5ms，零模型调用）。把它显示出来，用户会以为系统分析了
   * 一张并不存在的图片——这正是本项目在治的「幻视」问题在界面层的翻版。
   * 所以由调用方把「本轮有没有附件」传进来，没有就整步不渲染。
   *
   * ⚠ 两级折叠：整条链路 vs 单个步骤
   * ---------------------------------
   * 外层那条「💡 查看完整 Agent 决策链路」管的是**整条链路**；
   * 每个步骤自己还有一个开合面板，展示该步的**结构化产出**
   * （`StageEvent.digest`，内容口径见后端 `graph/stage_digest.py`）。
   *
   * 推进规则（手风琴）：
   *
   *   第 N 步 running  →  N 展开（此时还没有产出，面板里是「推理中」占位）
   *   第 N 步 done    →  真实内容进来，停留 `STEP_DWELL_MS` 让人看见，
   *                      然后自动收起；接着第 N+1 步 running 时展开它自己
   *   全部结束        →  所有步骤收起，只剩标题 + 完成标识 + 耗时
   *   任意时刻        →  点步骤标题可单独展开/收起，回看历史推导
   *
   * ⚠ 为什么完成态还要「停留一下」再收，而不是 done 立刻收
   * ----------------------------------------------------
   * `node_span` 是「进入推 running、退出推 done」，done 到达时下一步的
   * running 几乎同时到达。若 done 立即收起，那一屏内容只存在几十毫秒，
   * 等于没展示。停 `STEP_DWELL_MS` 是让「刚算出了什么」真的能被看见。
   *
   * ⚠ 手动操作优先
   * ------------
   * 用户点过的步骤会被标 `manual`，此后定时器不再自动改它的开合状态
   * ——否则用户刚展开想看，一个 900ms 的定时器又把它收了。
   *
   * @param {Object} [options] {hasMedia: boolean} 本轮是否带了附件
   * @returns {{push: function, finish: function}}
   */
  function createThinkingChain(options) {
    var hasMedia = !!(options && options.hasMedia);

    var wrap = document.createElement("div");
    // `msg-thinking` 让这一条占满对话流宽度：`.msg` 默认是 fit-content，
    // 卡片宽度会随每轮文案长度变化，看起来每轮都不一样宽，很糙。
    wrap.className = "msg msg-ai msg-thinking";

    var card = document.createElement("div");
    card.className = "thinking";
    card.setAttribute("data-done", "false");
    card.setAttribute("data-collapsed", "false");

    // 表头从一开始就是 button（跑动中点击无效果），跑完才变成可点的折叠栏。
    // 中途替换元素类型会在动画/焦点上引入一堆边界情况，不值得。
    var head = document.createElement("button");
    head.type = "button";
    head.className = "thinking-head";
    head.setAttribute("aria-expanded", "true");
    head.innerHTML =
      '<span class="thinking-pulse"></span>' +
      '<span class="thinking-title">正在分析本轮信息…</span>' +
      '<span class="thinking-chip" hidden></span>' +
      '<span class="thinking-meta"></span>' +
      '<span class="thinking-chevron" hidden>▾</span>';

    var body = document.createElement("div");
    body.className = "thinking-body";
    var stepsBox = document.createElement("div");
    stepsBox.className = "thinking-steps";
    body.appendChild(stepsBox);

    card.appendChild(head);
    card.appendChild(body);
    wrap.appendChild(card);
    chat.appendChild(wrap);
    scrollToBottom();

    var titleEl = head.querySelector(".thinking-title");
    var chipEl = head.querySelector(".thinking-chip");
    var metaEl = head.querySelector(".thinking-meta");
    var chevEl = head.querySelector(".thinking-chevron");
    var pulseEl = head.querySelector(".thinking-pulse");

    var startedAt = window.performance.now();
    /**
     * key → {el, timeEl, detailEl, bodyEl, panel, draftEl,
     *        status, isExpanded, manual, hasContent, startedAt}
     */
    var items = {};
    var order = [];
    /** 路由命中的专科名，按 specialty_analysis 的 detail 出现顺序收集。 */
    var chosen = [];
    var dispatchKey = "";
    var done = false;
    var timer = null;
    /** key → 「停留后自动收起」的定时器。整轮结束时必须全部清掉。 */
    var dwellTimers = {};

    function now() {
      return window.performance.now();
    }

    function renderHead() {
      metaEl.textContent = order.length + " 步 · " + formatMs(now() - startedAt);
    }

    function tick() {
      var t = now();
      order.forEach(function (key) {
        var item = items[key];
        if (item.status === "running") {
          item.timeEl.textContent = formatMs(t - item.startedAt);
        }
      });
      renderHead();
    }

    /**
     * 外层展开时，重新按实际内容量一次高度。
     *
     * 外层在展开动画结束后会被解成 `max-height: none`（见 `applyCollapse`），
     * 之后内部步骤各自开合都不影响布局；这个函数只在**过渡期间**兜底。
     */
    function syncOuterHeight() {
      if (!done || card.getAttribute("data-collapsed") === "true") {
        return;
      }
      if (body.style.maxHeight === "none") {
        return; // 已经放开，不用管
      }
      body.style.maxHeight = body.scrollHeight + "px";
    }

    /** 展开/收起单个步骤的内容面板。 */
    function setStepExpanded(item, expanded) {
      item.isExpanded = !!expanded;
      item.el.setAttribute("data-expanded", expanded ? "true" : "false");
      item.headEl.setAttribute("aria-expanded", expanded ? "true" : "false");
      item.panel.style.maxHeight = expanded ? item.panel.scrollHeight + "px" : "0px";
      syncOuterHeight();
    }

    /** 清掉某一步「停留后收起」的定时器。 */
    function clearDwell(key) {
      if (dwellTimers[key]) {
        window.clearTimeout(dwellTimers[key]);
        delete dwellTimers[key];
      }
    }

    /**
     * 把 `StageEvent.digest` 渲染进内容面板。
     *
     * 逐行渲染而不是塞一坨文本：后端给的是「标签：值」的多行串，
     * 拆成行才能做出「临床推理草稿」的排版感。
     */
    function renderDigest(item, text) {
      var lines = String(text || "").split("\n");
      var html = "";
      lines.forEach(function (line) {
        var value = line.replace(/\s+$/, "");
        if (!value) {
          return;
        }
        // 内容来自模型产出，必须转义——这里和后端正文是同一条 XSS 防线
        html +=
          '<div class="thinking-draft-line">' + API.escapeHtml(value) + "</div>";
      });
      return html;
    }

    function createStep(key, event) {
      var meta = stageMeta(event);
      var detail = event.detail || "";

      var el = document.createElement("div");
      el.className = "thinking-step";
      el.setAttribute("data-status", "running");
      el.setAttribute("data-expanded", "false");
      el.setAttribute("data-has-content", "false");
      el.innerHTML =
        '<span class="thinking-step-icon">' +
        API.escapeHtml(meta.icon) +
        "</span>" +
        '<div class="thinking-step-body">' +
        // 标题做成 button：它现在是一个可点开合的手风琴头，键盘也能操作。
        // 它和外层折叠栏是**兄弟**关系，不是嵌套按钮（嵌套 <button> 非法）。
        '<button class="thinking-step-head" type="button" aria-expanded="false">' +
        // 文案与专科名包在一个可伸缩的块里：不够宽时它们在**块内**换行，
        // 右侧耗时不会被挤走；直接平铺成三项会从词中间断开
        '<span class="thinking-step-label">' +
        '<span class="thinking-step-text">' +
        API.escapeHtml(meta.text) +
        "</span>" +
        '<span class="thinking-step-detail"></span>' +
        "</span>" +
        '<span class="thinking-step-time"></span>' +
        '<span class="thinking-step-caret">▾</span>' +
        "</button>" +
        '<div class="thinking-step-panel">' +
        '<div class="thinking-step-content">' +
        '<div class="thinking-step-draft"></div>' +
        "</div>" +
        "</div>" +
        "</div>";
      stepsBox.appendChild(el);

      var item = {
        el: el,
        headEl: el.querySelector(".thinking-step-head"),
        bodyEl: el.querySelector(".thinking-step-body"),
        detailEl: el.querySelector(".thinking-step-detail"),
        timeEl: el.querySelector(".thinking-step-time"),
        panel: el.querySelector(".thinking-step-panel"),
        contentEl: el.querySelector(".thinking-step-content"),
        draftEl: el.querySelector(".thinking-step-draft"),
        status: "running",
        isExpanded: false,
        manual: false,
        hasContent: false,
        startedAt: now(),
      };
      if (detail) {
        item.detailEl.textContent = "· " + detail;
      }

      if (event.stage === "specialty_analysis" && detail && chosen.indexOf(detail) < 0) {
        chosen.push(detail);
      }

      // 运行中先展开：面板里暂时是「推理中」占位。
      // 这是**诚实的占位**——`digest` 是节点跑完才有的东西，此刻确实还没有
      // 产出。等 done 到达就会换成真实内容（见 push）。
      item.draftEl.textContent = "推理中…";
      item.draftEl.className = "thinking-step-draft is-pending";
      setStepExpanded(item, true);

      // 手动开合。定时器不再动被手动操作过的步骤（见函数文档）。
      item.headEl.addEventListener("click", function () {
        // 没有产出内容的步骤点了也没东西可看，不响应——
        // 展开一个空盒子比不给点更让人困惑（箭头也一并隐藏，见 CSS）。
        if (!item.hasContent && item.status !== "error") {
          return;
        }
        item.manual = true;
        clearDwell(key);
        setStepExpanded(item, !item.isExpanded);
      });

      // 面板高度过渡结束后把外层高度校正一次，避免外层留着旧值把新展开的
      // 内容裁掉。只有外层展开时才需要。
      item.panel.addEventListener("transitionend", function (ev) {
        if (ev.propertyName === "max-height") {
          syncOuterHeight();
        }
      });

      items[key] = item;
      order.push(key);
      return item;
    }

    /** 专科名到手后回填路由步骤——用户最想知道的一句「已推荐专科：xxx」。 */
    function backfillDispatch() {
      if (!dispatchKey || !chosen.length) {
        return;
      }
      var target = items[dispatchKey];
      if (!target) {
        return;
      }
      target.detailEl.textContent = "· 已推荐专科：" + chosen.join("、");
    }

    function applyCollapse(collapsed) {
      card.setAttribute("data-collapsed", collapsed ? "true" : "false");
      head.setAttribute("aria-expanded", collapsed ? "false" : "true");
      chipEl.textContent = collapsed ? "已折叠" : "已展开";
      if (collapsed) {
        // `max-height: none` 不能直接过渡到 `0`：先把当前实际高度写回去并
        // 强制一次重排，让这个像素值成为过渡起点。
        if (body.style.maxHeight === "none") {
          body.style.maxHeight = body.scrollHeight + "px";
          void body.offsetHeight;
        }
        body.style.maxHeight = "0px";
      } else {
        body.style.maxHeight = body.scrollHeight + "px";
      }
    }

    // 展开动画结束后解除高度上限。
    //
    // 每个步骤自己还能再开合，链路总高度是**动态**的（原先没有内层手风琴，
    // 量一次就够）。留着一个量出来的具体像素值，后展开的步骤就会被裁掉。
    // 收起前会先写回具体像素再过渡，所以动画依然平滑。
    body.addEventListener("transitionend", function (ev) {
      if (ev.propertyName !== "max-height") {
        return;
      }
      if (done && card.getAttribute("data-collapsed") === "false") {
        body.style.maxHeight = "none";
      }
    });

    // 外层展开期间窗口变窄会让文字换行、实际高度变大。
    // 展开到位后上限已解成 `none`，此时 `syncOuterHeight()` 自动跳过。
    window.addEventListener("resize", syncOuterHeight);

    head.addEventListener("click", function () {
      if (!done) {
        return; // 跑动中不给折叠，避免用户把正在推进的步骤收掉
      }
      applyCollapse(card.getAttribute("data-collapsed") === "false");
    });

    timer = window.setInterval(tick, 200);
    renderHead();

    return {
      /** 收到一条 StageEvent。 */
      push: function (event) {
        // 没带附件时图片分析节点什么都没做，不渲染（见函数上方说明）
        if (event.stage === "multimodal_analysis" && !hasMedia) {
          return;
        }

        var detail = event.detail || "";
        // 同一阶段会在「皮肤科」和「五官科」上各推一次，key 必须带 detail，
        // 否则两条并行专科会互相覆盖，看起来只有一个专科在跑
        var key = event.stage + "|" + detail;
        var item = items[key];

        if (event.status === "running" && !item) {
          item = createStep(key, event);
          if (event.stage === "specialist_dispatch" && !dispatchKey) {
            dispatchKey = key;
          }
        }
        if (!item) {
          // 只收到 done/error 而没有 running（例如中途接入）：
          // 补建一条，避免这一步在时间轴上消失
          item = createStep(key, event);
        }

        item.status = event.status === "error" ? "error" : event.status || "done";
        item.el.setAttribute("data-status", item.status);

        if (item.status === "running") {
          renderHead();
          scrollToBottom();
          return;
        }

        // ---- 以下都是「这一步结束了」 ----
        clearDwell(key);
        item.timeEl.textContent = formatMs(now() - item.startedAt);
        if (event.stage === "specialty_analysis") {
          backfillDispatch();
        }

        // 结构化产出。只有 done 才可能有值——节点在 running 时自己也不知道
        // 会产出什么，所以「没有 digest」是常态而不是异常，不留空壳。
        var digest = item.status === "error" ? "" : String(event.digest || "");
        item.draftEl.className = "thinking-step-draft";
        if (digest) {
          item.draftEl.innerHTML = renderDigest(item, digest);
          item.hasContent = true;
        } else {
          item.draftEl.textContent =
            item.status === "error" ? "该步骤未能完成。" : "";
        }
        item.el.setAttribute("data-has-content", item.hasContent ? "true" : "false");

        // 内容到手 → 展开让人看见 → 停一下再收起。
        // 没有产出的步骤（安全检查、定稿这类）直接收起，不占版面。
        if (item.hasContent) {
          setStepExpanded(item, true);
          if (!item.manual) {
            dwellTimers[key] = window.setTimeout(function () {
              delete dwellTimers[key];
              if (!item.manual) {
                setStepExpanded(item, false);
              }
            }, STEP_DWELL_MS);
          }
        } else {
          setStepExpanded(item, false);
        }

        renderHead();
        scrollToBottom();
      },
      /**
       * 整轮收尾。
       *
       * @param {boolean} [failed] 本轮失败：不折叠，让用户直接看到卡在哪一步
       */
      finish: function (failed) {
        if (done) {
          return;
        }
        done = true;
        window.removeEventListener("resize", syncOuterHeight);
        if (timer) {
          window.clearInterval(timer);
          timer = null;
        }
        // 还在排队的「停留后收起」必须全部取消：否则它们会在收尾之后
        // 才触发，把已经定型的界面又改一遍。
        Object.keys(dwellTimers).forEach(function (key) {
          window.clearTimeout(dwellTimers[key]);
        });
        dwellTimers = {};

        var t = now();
        var failedItem = null;
        order.forEach(function (key) {
          var item = items[key];
          if (item.status === "running") {
            item.status = "unknown";
            item.timeEl.textContent = "未确认";
            item.draftEl.className = "thinking-step-draft";
            item.draftEl.textContent = "未收到该步骤的结束事件。";
            item.hasContent = true;
            item.el.setAttribute("data-has-content", "true");
            item.el.setAttribute("data-status", item.status);
          }
          if (!item.timeEl.textContent) {
            item.timeEl.textContent = formatMs(t - item.startedAt);
          }
          if (item.status === "error" && !failedItem) {
            failedItem = item;
          }
          // 收尾一律收起：此刻「正在推进」的信息已经没用了，留下的应该是
          // 一条安静的时间轴；想细看哪一步，用户自己点开。
          setStepExpanded(item, false);
        });

        var total = formatMs(t - startedAt);
        card.setAttribute("data-done", "true");
        // 跑动中是 CSS 画的脉冲点（无文字），收尾后换成静态图标
        pulseEl.textContent = failed ? "⚠️" : "💡";
        pulseEl.className = "thinking-flag";
        titleEl.textContent = failed
          ? "本轮分析中断，点击查看已执行到哪一步"
          : "查看本轮分析步骤与耗时";
        chipEl.hidden = false;
        chevEl.hidden = false;
        metaEl.textContent = order.length + " 步 · " + total;

        // 失败时保持展开：演示中「卡在哪一步」比一条干净的折叠栏有用得多
        if (failed) {
          card.setAttribute("data-collapsed", "false");
          head.setAttribute("aria-expanded", "true");
          chipEl.textContent = "已中断";
          // 上面那轮 `setStepExpanded(false)` 可能已经写进了一个量出来的
          // 像素上限；失败路径要展开出错的那一步，必须先把上限放开。
          body.style.maxHeight = "none";
          if (failedItem) {
            if (!failedItem.hasContent) {
              failedItem.draftEl.textContent = "该步骤未能完成。";
            }
            failedItem.manual = true; // 别被任何定时器收回
            setStepExpanded(failedItem, true);
          }
        } else {
          applyCollapse(true);
        }
        scrollToBottom();
      },
    };
  }

  /* ==================================================================
     发送一轮
     ================================================================== */

  // 一个按钮两种角色（发送 / 停止）。用同一个监听器靠 `running` 分派，
  // 而不是在运行中把 onclick 换成另一个函数——后者一旦有一条路径忘了
  // 换回来，按钮就会永久卡在「停止」上。
  sendBtn.addEventListener("click", function () {
    if (running) {
      if (currentStream) {
        currentStream.abort();
      }
      return;
    }
    send();
  });

  input.addEventListener("keydown", function (event) {
    // Ctrl+Enter / Cmd+Enter 发送；单独回车换行（症状描述常常是多行的）
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
      event.preventDefault();
      if (!running) {
        send();
      }
    }
  });

  // 一轮一个监视器。只展示收到的阶段，不预设专科数或完成百分比。
  function startMonitor(hasMedia) {
    var list = document.getElementById("signals");
    // 支持发布期间仍停留在上一版的 HTML。
    if (!list) return { push: function () {}, finish: function () {}, finished: function () { return true; } };
    var phase = document.getElementById("phase");
    var note = document.getElementById("phase-note");
    var clock = document.getElementById("elapsed");
    var started = performance.now();
    var ended = false;
    var steps = new Map();
    var labels = {
      input_guardrail: "输入检查", input_analysis: "理解描述",
      multimodal_analysis: "读取附件", symptom_extraction: "整理症状",
      risk_screening: "风险筛查", specialist_dispatch: "匹配专科",
      specialty_analysis: "专科分析", result_fusion: "汇总分析",
      followup_ask: "准备追问", emergency_response: "紧急提示",
      risk_review: "风险复核", finalize: "整理答复", output_guardrail: "输出检查"
    };
    list.replaceChildren();
    phase.dataset.state = "active";
    phase.textContent = "等待服务响应";
    note.textContent = "根据本轮问题，部分步骤可能跳过或同时进行。";
    clock.hidden = false;
    function tick() { clock.textContent = ((performance.now() - started) / 1000).toFixed(1) + " 秒"; }
    tick();
    var timer = window.setInterval(tick, 250);

    function update(row, state) {
      row.dataset.state = state;
      row.lastChild.textContent = { running: "进行中", done: "完成", error: "异常", unknown: "未确认" }[state];
    }
    return {
      finished: function () { return ended; },
      push: function (event) {
        if (ended || !event.stage || (!hasMedia && event.stage === "multimodal_analysis")) return;
        var key = JSON.stringify([event.stage, event.detail || ""]);
        var row = steps.get(key);
        if (!row) {
          row = document.createElement("li");
          var name = document.createElement("span");
          name.textContent = (labels[event.stage] || event.label || "其他处理") +
            (event.detail ? " · " + event.detail : "");
          row.append(name, document.createElement("small"));
          steps.set(key, row);
          list.appendChild(row);
        }
        update(row, ["running", "done", "error"].includes(event.status) ? event.status : "unknown");
        var active = Array.from(steps.values()).filter(function (r) { return r.dataset.state === "running"; });
        phase.textContent = active.length > 1 ? active.length + " 项同时进行" :
          active.length ? active[0].firstChild.textContent : "等待后续响应";
        list.scrollTop = list.scrollHeight;
      },
      finish: function (data, error) {
        if (ended) return;
        ended = true;
        window.clearInterval(timer);
        tick();
        var failed = false;
        steps.forEach(function (row) {
          if (row.dataset.state === "running") update(row, "unknown");
          if (row.dataset.state === "error") failed = true;
        });
        var risk = data && data.risk;
        var urgent = risk && (risk.is_emergency || Number(risk.level) >= 4);
        var limited = failed || (data && (data.degraded || (data.unavailable_specialties || []).length));
        phase.dataset.state = urgent || error || limited ? "attention" : "ready";
        phase.textContent = error ? (error.aborted ? "已停止" : "分析中断") :
          urgent ? "请先查看紧急提示" : data.needs_followup ? "需要补充信息" :
          limited ? "部分分析未完成" : "本轮答复已生成";
        note.textContent = error ? "未收到完整结果，请查看对话中的提示。" :
          limited ? "部分步骤或专科意见不可用，请留意答复中的说明。" :
          data.needs_followup ? "请在对话框中补充信息。" : "本轮耗时包含网络等待时间。";
      }
    };
  }


  function send() {
    var content = input.value.trim();
    var attachmentIds = pending
      .filter(function (item) {
        return item.file_id;
      })
      .map(function (item) {
        return item.file_id;
      });

    if (!content && !attachmentIds.length) {
      API.showError("请先描述症状，或上传一张图片。");
      return;
    }
    if (!sessionId) {
      API.showError("会话还没准备好，请稍候再试。");
      return;
    }

    API.hideError();
    followupBox.innerHTML = "";
    running = true;
    setBusy(true);

    // 乐观渲染：立刻上屏，不等后端确认（后端也是先落库再调模型）
    renderMessage("user", content || "（只发送了附件）", attachmentIds, { time: null });
    input.value = "";
    clearPending();

    var panel = createThinkingChain({ hasMedia: attachmentIds.length > 0 });
    var monitor = startMonitor(attachmentIds.length > 0);
    currentStream = API.streamChat(
      { session_id: sessionId, content: content, attachment_ids: attachmentIds },
      {
        stage: function (event) {
          monitor.push(event);
          panel.push(event);
        },
        result: function (data) {
          monitor.finish(data);
          panel.finish();
          renderMessage("assistant", data.reply || "", [], {
            risk: data.risk,
            names: data.specialty_names || [],
            time: null,
          });
          applyRisk(
            data.risk && data.risk.level,
            data.risk && data.risk.is_emergency,
            (data.risk && data.risk.signals) || []
          );
          renderFollowup(data);
          renderDegraded(data);
          if (data.needs_followup) {
            input.focus();
          }
        },
        error: function (err) {
          monitor.finish(null, err);
          panel.finish(true);
          var wrap = document.createElement("div");
          wrap.className = "msg msg-ai";
          wrap.innerHTML =
            '<div class="alert-error">' +
            API.escapeHtml(err.detail || err.message || "分析失败，请重试。") +
            "</div>";
          chat.appendChild(wrap);
          scrollToBottom();
        },
        done: function () {
          if (!monitor.finished()) {
            monitor.finish(null, {});
            panel.finish(true);
            API.showError("连接已结束，未收到结果。请先查看历史记录，避免重复提交。");
          }
          currentStream = null;
          running = false;
          setBusy(false);
        },
      }
    );
  }

  /**
   * 切换发送按钮的外观。
   *
   * 注意**不设 `disabled`**：运行中它要能点（点它就是停止）。
   * 传 `isBusy` 而不是直接读 `running`，是为了将来加「禁止发送」
   * （例如会话未就绪）时不必改这里的调用方。
   */
  function setBusy(isBusy) {
    sendBtn.textContent = isBusy ? "停止" : "发送";
    sendBtn.className = isBusy ? "btn-sm" : "btn-primary";
    pickBtn.disabled = isBusy;
  }

  /* ==================================================================
     风险提示
     ================================================================== */

  /* ==================================================================
     降级提示
     ================================================================== */

  /**
   * 本轮有环节走了确定性兜底时，明确告诉用户（第 64 节）。
   *
   * 为什么必须显示：降级产物和模型产物**在界面上长得一模一样** ——
   * 正文照样是九段式，只是某一段由代码按已有信息拼出来。不提示的话，
   * 看图的人和演示现场都会把兜底当成系统水平，据此判断「这套系统不行」。
   * 实测（2026-10-03）复核截图时正是踩了这个坑。
   *
   * 文案刻意说「可能不完整」而不是「失败」：降级路径本身是设计好的安全网
   * （宁可不完整，也不编造），说成失败会误导用户以为什么都不可信。
   */
  function renderDegraded(data) {
    if (!data || !data.degraded) {
      return;
    }
    var names =
      (data.degraded_stage_labels || []).join("、") ||
      (data.degraded_stages || []).join("、") ||
      "未知环节";
    var wrap = document.createElement("div");
    wrap.className = "msg msg-ai";
    var box = document.createElement("div");
    box.className = "alert-degraded";
    box.innerHTML =
      "<strong>本次结果可能不完整</strong>" +
      "<span>以下环节没能正常完成，内容由系统按已有信息直接汇总：" +
      API.escapeHtml(names) +
      "。建议补充信息后重新咨询一次。</span>";
    wrap.appendChild(box);
    chat.appendChild(wrap);
    scrollToBottom();
  }

  function applyRisk(level, isEmergency, signals) {
    var value = parseInt(level || 0, 10) || 0;
    if (!isEmergency && value < 4) {
      return;
    }
    var html =
      "<strong>这可能是需要紧急处理的情况，请立即就医或拨打 120。</strong>";
    html += "<span class=\"signals\">本系统的判断依据是：";
    html += API.escapeHtml((signals || []).join("、") || "识别到急症相关的描述");
    html += "。这一判断由独立的安全规则层给出，不受模型结论影响。</span>";
    emergencyBox.innerHTML = '<div class="alert-emergency">' + html + "</div>";
    emergencyBox.hidden = false;
  }

  /* ==================================================================
     追问
     ================================================================== */

  function renderFollowup(data) {
    if (!data.needs_followup || !(data.followup_questions || []).length) {
      return;
    }
    var html = '<div class="followup"><p class="followup-title">为了判断得更准，还需要了解：</p><ul>';
    data.followup_questions.forEach(function (question, index) {
      html +=
        '<li><a href="#" data-q="' + index + '">' + API.escapeHtml(question) + "</a></li>";
    });
    html += '</ul><button type="button" class="btn-ghost" id="answer-all">逐条回答</button></div>';
    followupBox.innerHTML = html;

    // 点某一条 → 预填到输入框；追问只是一句话时，直接回答最省事
    followupBox.querySelectorAll("a[data-q]").forEach(function (link) {
      link.addEventListener("click", function (event) {
        event.preventDefault();
        input.value = link.textContent + "：";
        input.focus();
      });
    });
    var all = document.getElementById("answer-all");
    if (all) {
      all.addEventListener("click", function () {
        var lines = data.followup_questions.map(function (question) {
          return question + "：";
        });
        input.value = lines.join("\n");
        input.focus();
      });
    }
    followupBox.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  /* ==================================================================
     附件
     ================================================================== */

  pickBtn.addEventListener("click", function () {
    fileInput.click();
  });

  fileInput.addEventListener("change", function () {
    if (fileInput.files && fileInput.files.length) {
      upload(Array.prototype.slice.call(fileInput.files));
    }
    fileInput.value = ""; // 允许连续选同一个文件
  });

  var MAX_FILES = 8;

  function upload(files) {
    if (pending.length + files.length > MAX_FILES) {
      API.showError("一次最多上传 " + MAX_FILES + " 个文件。");
      return;
    }
    API.hideError();

    // 先占位再上传：大图上传要几秒，没有任何反馈的话用户会重复点
    var placeholders = files.map(function (file) {
      var item = { name: file.name, size: file.size, file_id: "", uploading: true };
      pending.push(item);
      renderChips();
      return item;
    });

    API.uploadFiles(files, sessionId)
      .then(function (items) {
        placeholders.forEach(function (item, index) {
          var saved = items[index];
          if (saved) {
            item.file_id = saved.file_id;
            item.kind = saved.kind;
            item.name = saved.name || item.name;
          }
          item.uploading = false;
          item.failed = !saved;
        });
        renderChips();
      })
      .catch(function (err) {
        placeholders.forEach(function (item) {
          item.uploading = false;
          item.failed = true;
        });
        renderChips();
        API.showError(err.detail || "上传失败，请重试。");
      });
  }

  function clearPending() {
    pending = [];
    renderChips();
  }

  function renderChips() {
    if (!pending.length) {
      chipsBox.hidden = true;
      chipsBox.innerHTML = "";
      return;
    }
    chipsBox.hidden = false;
    chipsBox.innerHTML = pending
      .map(function (item, index) {
        var cls = "chip";
        if (item.uploading) {
          cls += " uploading";
        }
        if (item.failed) {
          cls += " failed";
        }
        var status = item.uploading ? "上传中……" : item.failed ? "上传失败" : "";
        return (
          '<span class="' + cls + '">' +
          (item.kind === "image" && item.file_id
            ? '<img data-thumb="' + index + '" alt="">'
            : "") +
          '<span class="chip-name">' +
          API.escapeHtml(item.name || "未命名") +
          (status ? "（" + status + "）" : "") +
          "</span>" +
          '<button type="button" data-remove="' + index + '" aria-label="移除">&times;</button>' +
          "</span>"
        );
      })
      .join("");

    chipsBox.querySelectorAll("button[data-remove]").forEach(function (button) {
      button.addEventListener("click", function () {
        pending.splice(parseInt(button.getAttribute("data-remove"), 10), 1);
        renderChips();
      });
    });

    // 缩略图同样要带鉴权取回，见 api.js 里 `fileInfo` 的说明
    chipsBox.querySelectorAll("img[data-thumb]").forEach(function (img) {
      var item = pending[parseInt(img.getAttribute("data-thumb"), 10)];
      if (!item || !item.file_id) {
        return;
      }
      API.fileUrl(item.file_id).then(function (url) {
        img.src = url;
      });
    });
  }

  /* ==================================================================
     其它入口
     ================================================================== */

  resultBtn.addEventListener("click", function () {
    if (!sessionId) {
      return;
    }
    location.href = "/result.html?session=" + encodeURIComponent(sessionId);
  });
})(window, document);
