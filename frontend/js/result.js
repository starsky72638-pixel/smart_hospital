/**
 * 结果页：第 39 节的九段式回答 + 各专科的原始意见。
 *
 * ⚠ 为什么同时请求两个接口
 * ------------------------
 * `GET /api/results/{id}` 给的是九段式结果（给用户看），
 * `GET /api/results/{id}/specialties` 给的是每个专科的结构化输出原文
 * （第 57 节的评估体系、人工复核要用）。
 *
 * 两者不合并成一个响应，是因为后者体积大一个数量级而绝大多数用户不看；
 * 本页把它们分在两个区块里，也是同一个理由——用户看第三节，
 * 想深究的人往下翻。
 *
 * ⚠ 未能提供的专科必须显眼
 * ------------------------
 * 第 64 节要求：专科失败了要**如实告知**，而不是让它消失在页面里。
 * 所以「本次未能提供」的专科单独列一块红框，而不是混在意见列表里。
 */

(function (window, document) {
  "use strict";

  var API = window.API;

  var sessionId = new URLSearchParams(location.search).get("session") || "";
  var content = document.getElementById("content");
  var loading = document.getElementById("loading");
  var subtitle = document.getElementById("subtitle");
  var riskBadge = document.getElementById("risk-badge");
  var riskAdvice = document.getElementById("risk-advice");
  var emergencyBox = document.getElementById("emergency-box");
  var sectionsBox = document.getElementById("sections");
  var specialtiesBox = document.getElementById("specialties");
  var specialtyCount = document.getElementById("specialty-count");
  var metaBox = document.getElementById("meta");

  API.renderNav("");
  if (!API.requireLogin()) {
    return;
  }
  if (!sessionId) {
    showFatal("地址里没有会话 id。请从历史咨询或问诊页进入。");
    return;
  }

  API.ensureAuth().then(function (ok) {
    if (ok) {
      load();
    }
  });

  function showFatal(message) {
    loading.hidden = true;
    API.showError(message);
  }

  /* ==================================================================
     加载
     ================================================================== */

  function load() {
    // 两个请求并行：专科意见体积大，串行会让页面多等一个往返
    Promise.all([
      API.request("GET", "/api/results/" + encodeURIComponent(sessionId)),
      API.request(
        "GET",
        "/api/results/" + encodeURIComponent(sessionId) + "/specialties"
      ).catch(function (err) {
        // 专科意见拿不到不该让整页失败——用户最需要的是九段式结论
        return { total: 0, items: [], error: err.detail || "加载失败" };
      }),
    ])
      .then(function (results) {
        render(results[0], results[1]);
      })
      .catch(function (err) {
        if (err.status === 404) {
          showFatal("这个会话还没有生成分析结果。先回问诊页聊一轮吧。");
          return;
        }
        showFatal(err.detail || "加载结果失败。");
      });
  }

  /* ==================================================================
     渲染
     ================================================================== */

  function render(result, specialty) {
    loading.hidden = true;
    content.hidden = false;

    var risk = result.risk || {};
    riskBadge.innerHTML = API.riskBadge(risk);
    riskAdvice.textContent = risk.advice || "";
    var sections = result.sections || {};
    var emergency = risk.is_emergency || Number(risk.level) >= 4;
    var care = emergency ? "" : sections.care_advice;
    document.getElementById("brief-symptoms").textContent = sections.symptom_summary || "";
    document.getElementById("brief-care").textContent = care ? "就医建议：" + care : "";
    document.getElementById("brief").hidden = !sections.symptom_summary && !care;
    document.getElementById("print").onclick = function () { window.print(); };

    if (risk.is_emergency || parseInt(risk.level || 0, 10) >= 4) {
      var signals = (risk.signals || []).length
        ? API.escapeHtml(risk.signals.join("、"))
        : "识别到急症相关的描述";
      emergencyBox.innerHTML =
        '<div class="alert-emergency">' +
        "<strong>这可能是需要紧急处理的情况，请立即就医或拨打 120。</strong>" +
        '<span class="signals">本系统的判断依据是：' + signals +
        "。这一判断由独立的安全规则层给出，不受模型结论影响。" +
        "（急症信号是会话级累积的，可能来自更早的轮次）</span></div>";
      emergencyBox.hidden = false;
    }

    subtitle.textContent = "会话 " + sessionId.slice(0, 8);
    metaBox.textContent =
      "结果生成于 " + API.formatTime(result.created_at) +
      " · trace " + (result.trace_id || "").slice(0, 12);

    renderSections(result);
    renderSpecialties(specialty, result.unavailable_specialties || []);
  }

  /**
   * 第 39 节的九段。空段直接跳过，不输出「（无）」。
   *
   * ⚠ 小节编号**不再由本页决定**
   * -------------------------
   * 原先这里把「一、四、五…」写死在标题里，但空段会被跳过，
   * 于是编号断链（「三、」之后直接跳「五、」），用户以为系统漏了内容。
   *
   * 编号的唯一来源是后端 `answer.section_headings()`：它按「有内容的节才占号」
   * 依次分配，并随 `sections` 一起下发（`result.sections.section_headings`）。
   * 问诊页渲染的是同一个函数产出的 markdown ⇒ 两层同源，编号必然一致。
   *
   * `headings` 缺失时（老数据 / 接口异常）退回纯节名，**不自己编号**——
   * 自己编号就会再次跑偏成两套。
   */
  function renderSections(result) {
    var s = result.sections || {};
    var headings = s.section_headings || {};
    var blocks = [];

    blocks.push(textBlock(headings.symptom_summary || "症状总结", s.symptom_summary));
    blocks.push(
      textBlock(headings.analysis_direction || "初步分析方向", s.analysis_direction)
    );
    blocks.push(
      specialtyBlock(
        s.specialty_analysis || [],
        headings.specialty_analysis || "相关专科分析"
      )
    );
    blocks.push(
      listBlock(
        headings.concerns || "可能需要进一步关注的问题",
        s.concerns
      )
    );
    blocks.push(listBlock(headings.missing_info || "建议补充的信息", s.missing_info));
    blocks.push(listBlock(headings.suggested_exams || "建议检查", s.suggested_exams));
    blocks.push(textBlock(headings.care_advice || "就医建议", s.care_advice));
    blocks.push(textBlock(headings.risk_notice || "风险提示", s.risk_notice));

    // 免责声明由安全层附加（第 41 节），措辞不由模型决定。
    // 它是「九、免责声明」这一节，编号同样来自后端下发的 headings。
    var disclaimer = s.disclaimer || result.disclaimer || "";
    if (disclaimer) {
      blocks.push(
        '<div class="section"><h3>' +
          API.escapeHtml(headings.disclaimer || "免责声明") +
          "</h3>" +
          '<div class="disclaimer" style="margin-top:0">' +
          API.escapeHtml(disclaimer) +
          "</div></div>"
      );
    }

    // 未能提供的专科单列（第 64 节），排在最后但最显眼
    var unavailable = result.unavailable_specialties || [];
    if (unavailable.length) {
      blocks.push(
        '<div class="section"><h3>本次未能提供的专科意见</h3>' +
          '<div class="specialty-card failed">' +
          "<p>以下方向的专科分析本次没有成功完成，这部分参考意见是缺失的，" +
          "<strong>系统没有为它们编造结论</strong>。请以医生面诊为准：</p><ul>" +
          unavailable.map(function (name) {
            return "<li>" + API.escapeHtml(name) + "</li>";
          }).join("") +
          "</ul></div></div>"
      );
    }

    sectionsBox.innerHTML = blocks.filter(Boolean).join("");
  }

  function textBlock(heading, value) {
    if (!value) {
      return "";
    }
    return (
      '<div class="section"><h3>' + API.escapeHtml(heading) + "</h3>" +
      '<div class="section-body">' + API.renderMarkdown(value) + "</div></div>"
    );
  }

  function listBlock(heading, values) {
    if (!values || !values.length) {
      return "";
    }
    return (
      '<div class="section"><h3>' + API.escapeHtml(heading) + "</h3>" +
      '<div class="section-body"><ul>' +
      values.map(function (item) {
        return "<li>" + API.escapeHtml(item) + "</li>";
      }).join("") +
      "</ul></div></div>"
    );
  }

  /** 第三节：各专科的结论原样搬运（见 `graph/answer.py` 的说明）。 */
  function specialtyBlock(items, heading) {
    if (!items || !items.length) {
      return "";
    }
    var html =
      '<div class="section"><h3>' +
      API.escapeHtml(heading || "相关专科分析") +
      "</h3>";
    items.forEach(function (item) {
      html +=
        '<div class="specialty-card">' +
        '<div class="specialty-head"><h4>' +
        API.escapeHtml(item.specialty_name || item.specialty || "专科") +
        "</h4></div>";
      if (item.summary) {
        html += "<p>" + API.escapeHtml(item.summary) + "</p>";
      }
      if ((item.directions || []).length) {
        html += '<p class="specialty-label">可能方向</p><ul>' +
          item.directions.map(function (d) {
            return "<li>" + API.escapeHtml(d) + "</li>";
          }).join("") + "</ul>";
      }
      if ((item.exams || []).length) {
        html += '<p class="specialty-label">建议检查</p><ul>' +
          item.exams.map(function (d) {
            return "<li>" + API.escapeHtml(d) + "</li>";
          }).join("") + "</ul>";
      }
      html += "</div>";
    });
    return html + "</div>";
  }

  /* ==================================================================
     专科原始意见
     ================================================================== */

  function renderSpecialties(data, unavailable) {
    var items = (data && data.items) || [];

    // 同一次问诊的多轮会有多条记录，按专科取最新的一条
    var latest = {};
    items.forEach(function (item) {
      latest[item.specialty] = item; // 后端按时间正序返回，后写覆盖先写
    });
    var list = Object.keys(latest).map(function (key) {
      return latest[key];
    });

    if (!list.length) {
      specialtyCount.textContent = "";
      specialtiesBox.innerHTML =
        '<div class="empty">本次问诊没有调用专科分析。' +
        (unavailable.length ? "" : "（急症短路或信息不足时会跳过专科。）") +
        "</div>";
      return;
    }

    specialtyCount.textContent = list.length + " 个专科";
    specialtiesBox.innerHTML = list.map(specialtyCard).join("");
  }

  function specialtyCard(item) {
    var payload = item.result || {};
    var failed = item.status && item.status !== "ok";
    var name = payload.specialty_name || item.specialty || "专科";

    var html = '<div class="specialty-card' + (failed ? " failed" : "") + '">';
    html += '<div class="specialty-head"><h4>' + API.escapeHtml(name) + "</h4>";
    if (failed) {
      html += '<span class="tag tag-emergency">未成功</span>';
    }
    if (item.risk_level) {
      html +=
        '<span class="tag">' +
        (payload.urgency ? "紧急度 " + item.risk_level : "风险 " + item.risk_level) +
        "</span>";
    }
    html += "</div>";

    if (failed) {
      // 失败原因照实说。写「暂不可用」而不写具体错误，是因为错误里
      // 可能带内部地址、超时详情，对用户没有意义
      html +=
        "<p>这个方向的分析本次没有完成" +
        (item.error ? "（" + API.escapeHtml(item.error) + "）" : "") +
        "。<strong>系统没有为它编造结论</strong>。</p>";
      return html + "</div>";
    }

    if (payload.symptoms_summary) {
      html += "<p>" + API.escapeHtml(payload.symptoms_summary) + "</p>";
    }
    html += subList("可能方向", payload.possible_directions);
    html += subList("支持这些方向的依据", payload.supporting_symptoms);
    html += subList("不确定的地方", payload.uncertainties);
    html += subList("建议补充的信息", payload.suggested_info);
    html += subList("建议检查", payload.suggested_exams);

    if (payload.disclaimer) {
      html += '<p class="specialty-label">' + API.escapeHtml(payload.disclaimer) + "</p>";
    }
    if (item.prompt_id) {
      html +=
        '<p class="specialty-label">' +
        API.escapeHtml(item.prompt_id + "@" + (item.prompt_version || "")) +
        " · " + (item.latency_ms || 0) + "ms</p>";
    }
    return html + "</div>";
  }

  function subList(heading, values) {
    if (!values || !values.length) {
      return "";
    }
    return (
      '<p class="specialty-label">' + heading + "</p><ul>" +
      values.map(function (item) {
        return "<li>" + API.escapeHtml(item) + "</li>";
      }).join("") +
      "</ul>"
    );
  }

  /* ==================================================================
     入口
     ================================================================== */

  document.getElementById("continue-btn").addEventListener("click", function () {
    location.href = "/consult.html?session=" + encodeURIComponent(sessionId);
  });
  document.getElementById("back-history").addEventListener("click", function () {
    location.href = "/history.html";
  });
})(window, document);
