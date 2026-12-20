/**
 * 首页：轻量登录 + 新建问诊入口 + 最近咨询。
 *
 * 登录没有密码（第 66 节）：输一个昵称，后端签发 token 存 localStorage。
 * 所以这里没有「注册 / 登录」两个流程，只有一个「进入」。
 */

(function (window, document) {
  "use strict";

  var API = window.API;

  var loginCard = document.getElementById("login-card");
  var homeMain = document.getElementById("home-main");
  var nicknameInput = document.getElementById("nickname");
  var loginBtn = document.getElementById("login-btn");
  var newBtn = document.getElementById("new-btn");
  var greeting = document.getElementById("greeting");
  var recent = document.getElementById("recent");

  API.renderNav("home");

  // 从问诊页被踢回来时会带上原因，说清楚比直接显示登录框好
  var reason = new URLSearchParams(location.search).get("need");
  if (reason === "relogin") {
    API.showError("登录状态已失效（服务重启或记录被清理），请重新输入昵称进入。");
  } else if (reason === "login") {
    API.showError("请先输入昵称进入。");
  }

  /* ---------------- 登录 ---------------- */

  nicknameInput.addEventListener("keydown", function (event) {
    // 这是一个单行输入，回车直接提交；Shift+Enter 仍然换行
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      doLogin();
    }
  });

  loginBtn.addEventListener("click", doLogin);

  function doLogin() {
    var nickname = nicknameInput.value.trim();
    if (!nickname) {
      API.showError("请输入一个称呼。");
      nicknameInput.focus();
      return;
    }

    API.hideError();
    loginBtn.disabled = true;
    loginBtn.textContent = "进入中……";

    API.request("POST", "/api/users", { nickname: nickname })
      .then(function (data) {
        API.saveLogin(data);
        // 清掉地址栏里的提示参数，否则刷新还会再弹一次
        history.replaceState(null, "", "/index.html");
        showHome();
        newBtn.click();
      })
      .catch(function (err) {
        API.showError(err.detail || "进入失败，请稍后重试。");
      })
      .finally(function () {
        loginBtn.disabled = false;
        loginBtn.textContent = "开始智能问诊 →";
      });
  }

  /* ---------------- 已登录首页 ---------------- */

  function showHome() {
    var me = API.user();
    loginCard.hidden = true;
    homeMain.hidden = false;

    if (me && me.nickname) {
      greeting.textContent = "你好，" + me.nickname;
    }
    loadRecent();
  }

  newBtn.addEventListener("click", function () {
    API.hideError();
    newBtn.disabled = true;
    newBtn.textContent = "正在创建……";

    // 会话在进入问诊页之前就建好：问诊页要立刻上传附件，而附件需要
    // 挂在某个 session 上。先建会话再跳转，比在问诊页里「发送时才建」
    // 少一次状态分支（发送时才发现没会话，第一句话很容易丢）。
    API.request("POST", "/api/sessions", { title: "" })
      .then(function (session) {
        location.href = "/consult.html?session=" + encodeURIComponent(session.id);
      })
      .catch(function (err) {
        API.showError(err.detail || "创建会话失败，请稍后重试。");
        newBtn.disabled = false;
        newBtn.textContent = "开始新的问诊";
      });
  });

  function loadRecent() {
    API.request("GET", "/api/sessions?limit=3")
      .then(function (data) {
        var items = (data && data.items) || [];
        if (!items.length) {
          recent.innerHTML =
            '<div class="empty">还没有咨询记录，点上面的按钮开始第一次。</div>';
          return;
        }
        recent.innerHTML = '<div class="session-list">' + items.map(cardHtml).join("") + "</div>";
      })
      .catch(function (err) {
        if (err.status === 404) {
          // token 失效：清干净再让用户重新进
          API.clearLogin();
          location.replace("/index.html?need=relogin");
          return;
        }
        recent.innerHTML =
          '<div class="empty">加载失败：' + API.escapeHtml(err.detail) + "</div>";
      });
  }

  function cardHtml(item) {
    var id = encodeURIComponent(item.id);
    var tags = "";
    if (item.status === "emergency") {
      tags += '<span class="tag tag-emergency">急症</span>';
    }
    // 只显示数量不显示专科名：这里空间小，而 key 是英文
    // （`ophthalmology`），翻成中文要再请求一次注册表，不值得。
    if (item.specialty_keys && item.specialty_keys.length) {
      tags += '<span class="tag">' + item.specialty_keys.length + " 个专科</span>";
    }

    return (
      '<div class="session-item">' +
      '<div class="session-main">' +
      '<a class="session-title" href="/consult.html?session=' + id + '">' +
      API.escapeHtml(item.title || "新的问诊") +
      "</a>" +
      '<div class="session-meta">' +
      "<span>" + API.formatTime(item.updated_at) + "</span>" +
      "<span>" + item.message_count + " 条消息</span>" +
      "<span>" + API.statusText(item.status) + "</span>" +
      "</div>" +
      "</div>" +
      '<div class="session-tags">' + tags + "</div>" +
      "</div>"
    );
  }

  /* ---------------- 启动 ---------------- */

  if (API.token()) {
    showHome();
  } else {
    loginCard.hidden = false;
  }
})(window, document);
