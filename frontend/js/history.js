/**
 * 历史咨询列表。
 *
 * 每条记录给三个动作：继续问（进问诊页）、看结果（进结果页）、删除。
 *
 * ⚠ 删除是真的删（`DELETE /api/sessions/{id}` 连同消息、症状、结果、
 * Trace 一起级联删掉），不是标记隐藏。所以这里必须二次确认——
 * 误删一条咨询记录是找不回来的。
 */

(function (window, document) {
  "use strict";

  var API = window.API;

  var PAGE_SIZE = 20; // 与后端 `list_sessions` 的 limit 上限 100 无关，是列表节奏

  var list = document.getElementById("list");
  var countBox = document.getElementById("count");
  var moreRow = document.getElementById("more-row");
  var moreBtn = document.getElementById("more-btn");

  var offset = 0;
  var total = 0;

  API.renderNav("history");
  if (!API.requireLogin()) {
    return;
  }

  API.ensureAuth().then(function (ok) {
    if (ok) {
      load(true);
    }
  });

  var search = document.getElementById("filter");
  var matches = document.getElementById("matches");
  function filterRows() {
    var query = search.value.trim().toLowerCase();
    var found = 0;
    list.querySelectorAll(".session-item").forEach(function (row) {
      row.hidden = !row.querySelector(".session-title").textContent.toLowerCase().includes(query);
      if (!row.hidden) found++;
    });
    matches.hidden = !query;
    matches.textContent = "匹配 " + found + " 条" + (offset < total ? "，加载更多可扩大搜索范围" : "");
  }
  search.addEventListener("input", filterRows);

  function load(reset) {
    if (reset) {
      offset = 0;
    }
    moreBtn.disabled = true;
    moreBtn.textContent = "加载中……";

    API.request(
      "GET",
      "/api/sessions?limit=" + PAGE_SIZE + "&offset=" + offset
    )
      .then(function (data) {
        total = data.total || 0;
        var items = data.items || [];

        if (reset) {
          list.innerHTML = "";
        }
        if (!items.length && !offset) {
          list.innerHTML =
            '<div class="empty">还没有咨询记录。' +
            '<br><button type="button" class="btn-primary" id="empty-new">开始第一次问诊</button></div>';
          var emptyNew = document.getElementById("empty-new");
          if (emptyNew) {
            emptyNew.addEventListener("click", newSession);
          }
        } else {
          list.insertAdjacentHTML("beforeend", items.map(rowHtml).join(""));
          bindRows(items);
        }

        offset += items.length;
        filterRows();
        countBox.textContent = total ? "共 " + total + " 条" : "";
        moreRow.hidden = offset >= total;
        moreBtn.disabled = false;
        moreBtn.textContent = "加载更多";
      })
      .catch(function (err) {
        if (err.status === 404) {
          API.clearLogin();
          location.replace("/index.html?need=relogin");
          return;
        }
        list.innerHTML =
          '<div class="empty">加载失败：' + API.escapeHtml(err.detail) + "</div>";
        moreRow.hidden = true;
      });
  }

  function rowHtml(item) {
    var id = encodeURIComponent(item.id);
    var risk =
      item.risk_level == null
        ? ""
        : API.riskBadge({ level: item.risk_level, label: riskLabel(item.risk_level) });

    return (
      '<div class="session-item" data-id="' + id + '">' +
      '<div class="session-main">' +
      '<a class="session-title" href="/consult.html?session=' + id + '">' +
      API.escapeHtml(item.title || "新的问诊") +
      "</a>" +
      '<div class="session-meta">' +
      "<span>" + API.formatTime(item.updated_at) + "</span>" +
      "<span>" + item.message_count + " 条消息</span>" +
      (item.specialty_keys && item.specialty_keys.length
        ? "<span>" + item.specialty_keys.length + " 个专科</span>"
        : "") +
      "</div>" +
      "</div>" +
      '<div class="session-tags">' +
      (item.status === "emergency" ? '<span class="tag tag-emergency">急症</span>' : "") +
      risk +
      "</div>" +
      '<div class="session-tags">' +
      '<button type="button" class="btn-sm" data-result="' + id + '">结果</button>' +
      '<button type="button" class="btn-danger-ghost" data-delete="' + id + '">删除</button>' +
      "</div>" +
      "</div>"
    );
  }

  /** 列表里的等级名。与 `config/risk_rules.json` 的 0-4 级标签一致。 */
  function riskLabel(level) {
    return ["一般咨询", "建议关注", "建议近期就医", "需要尽快就医", "紧急风险"][level] || "";
  }

  function bindRows(items) {
    list.querySelectorAll("button[data-result]").forEach(function (button) {
      button.addEventListener("click", function () {
        location.href =
          "/result.html?session=" + encodeURIComponent(button.getAttribute("data-result"));
      });
    });

    list.querySelectorAll("button[data-delete]").forEach(function (button) {
      button.addEventListener("click", function () {
        var id = button.getAttribute("data-delete");
        confirmDelete(id, button);
      });
    });
  }

  function confirmDelete(id, button) {
    var row = button.closest(".session-item");
    var title = row
      ? (row.querySelector(".session-title") || {}).textContent || "这条咨询"
      : "这条咨询";

    if (!window.confirm("删除「" + title + "」？\n\n聊天记录、分析结果都会一并删除，无法恢复。")) {
      return;
    }

    button.disabled = true;
    button.textContent = "删除中……";

    API.request("DELETE", "/api/sessions/" + encodeURIComponent(id))
      .then(function () {
        if (row && row.parentNode) {
          row.parentNode.removeChild(row);
        }
        total = Math.max(0, total - 1);
        offset = Math.max(0, offset - 1);
        countBox.textContent = total ? "共 " + total + " 条" : "";
        if (!list.querySelector(".session-item")) {
          load(true);
        }
      })
      .catch(function (err) {
        button.disabled = false;
        button.textContent = "删除";
        API.showError(err.detail || "删除失败，请稍后重试。");
      });
  }

  /* ---------------- 入口 ---------------- */

  moreBtn.addEventListener("click", function () {
    load(false);
  });

  document.getElementById("new-btn").addEventListener("click", newSession);

  function newSession() {
    API.hideError();
    var button = document.getElementById("new-btn");
    button.disabled = true;

    API.request("POST", "/api/sessions", { title: "" })
      .then(function (session) {
        location.href = "/consult.html?session=" + encodeURIComponent(session.id);
      })
      .catch(function (err) {
        API.showError(err.detail || "创建会话失败，请稍后重试。");
        button.disabled = false;
      });
  }
})(window, document);
