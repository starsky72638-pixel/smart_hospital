/**
 * AI 智慧医院 · 前端公共模块
 *
 * 职责：**只有和后端打交道的事**——token 存取、请求封装、SSE 流式读取、
 * 文件鉴权下载、以及几个所有页面都要用的渲染小工具。
 *
 * 不含任何页面逻辑：哪个按钮触发什么、页面长什么样，都在各自的
 * `home.js / consult.js / result.js / history.js` 里。
 *
 * 暴露为全局 `window.API`，不引入模块系统——本前端没有构建步骤，
 * 用 `<script src>` 按顺序加载，改完刷新即可生效。
 */

(function (window, document) {
  "use strict";

  var TOKEN_KEY = "sh.token";
  var USER_KEY = "sh.user";

  /* ==================================================================
     一、登录态
     ================================================================== */

  function token() {
    try {
      return window.localStorage.getItem(TOKEN_KEY) || "";
    } catch (err) {
      // 隐私模式下 localStorage 会抛异常。降级成「未登录」而不是让整页崩掉
      return "";
    }
  }

  function user() {
    try {
      var raw = window.localStorage.getItem(USER_KEY);
      return raw ? JSON.parse(raw) : null;
    } catch (err) {
      return null;
    }
  }

  function saveLogin(data) {
    try {
      window.localStorage.setItem(TOKEN_KEY, data.token);
      window.localStorage.setItem(
        USER_KEY,
        JSON.stringify({ id: data.id, nickname: data.nickname, role: data.role })
      );
    } catch (err) {
      /* 存不进去也能用，只是刷新后要重新登录 */
    }
  }

  function clearLogin() {
    try {
      window.localStorage.removeItem(TOKEN_KEY);
      window.localStorage.removeItem(USER_KEY);
    } catch (err) {
      /* 忽略 */
    }
  }

  /** 没登录就回首页。页面脚本第一件事就调它。 */
  function requireLogin() {
    var value = token();
    if (!value) {
      location.replace("/index.html?need=login");
      return "";
    }
    return value;
  }

  /**
   * 校验本地 token 还有效，失效则清掉并回首页。
   *
   * ⚠ 为什么用「列出会话」这个接口来验，而不是随便找个接口试
   * -----------------------------------------------------------------
   * 后端的 404 有两种含义：**凭证失效**和**资源不存在**（第 48 节）。
   * 两者故意合并成同一个状态码——对用户来说「登录过期」和「没登录」
   * 要做的事完全一样（重新输昵称），区分开只会多一个没人能看懂的分支。
   *
   * 但前端不能见 404 就登出：用户点开一个已被删除的会话同样会拿到 404，
   * 那时把整个登录态清掉就等于「看了一眼旧记录被盗号」。
   *
   * `GET /api/sessions` 没有路径参数，**不存在「资源不存在」这种 404**，
   * 所以它返回 404 只可能是凭证问题。用这个接口验，判据是干净的。
   */
  function ensureAuth() {
    if (!requireLogin()) {
      return Promise.resolve(false);
    }
    return request("GET", "/api/sessions?limit=1").then(
      function () {
        return true;
      },
      function (err) {
        if (err.status === 404) {
          clearLogin();
          location.replace("/index.html?need=relogin");
          return false;
        }
        throw err;
      }
    );
  }

  /* ==================================================================
     二、请求封装
     ================================================================== */

  /**
   * 发一个 JSON 请求。
   *
   * 失败时抛出的 Error 上带三个字段，页面脚本据此决定怎么提示：
   *   `status`   HTTP 状态码
   *   `detail`   后端给的可读文案（已经是中文，直接可以展示）
   *   `payload`  完整响应体，调试时用
   */
  function request(method, path, body) {
    var headers = {};
    var value = token();
    if (value) {
      headers.Authorization = "Bearer " + value;
    }
    var options = { method: method, headers: headers };
    if (body !== undefined && body !== null) {
      headers["Content-Type"] = "application/json; charset=utf-8";
      options.body = JSON.stringify(body);
    }

    return window
      .fetch(path, options)
      .then(function (resp) {
        return readBody(resp).then(function (data) {
          if (!resp.ok) {
            throw makeError(resp.status, data);
          }
          return data;
        });
      });
  }

  /** 204 没有响应体；后端出错时可能返回非 JSON（例如代理的 HTML 错误页）。 */
  function readBody(resp) {
    if (resp.status === 204) {
      return Promise.resolve(null);
    }
    return resp
      .json()
      .catch(function () {
        return null;
      });
  }

  function makeError(status, data) {
    var detail = data && data.detail;
    if (Array.isArray(detail)) {
      // FastAPI 的参数校验错误
      detail = detail
        .map(function (item) {
          return item.msg || "参数不合法";
        })
        .join("；");
    }
    if (!detail) {
      detail = "请求失败（HTTP " + status + "）。";
    }
    var err = new Error(detail);
    err.status = status;
    err.detail = detail;
    err.payload = data;
    return err;
  }

  /* ==================================================================
     三、问诊：SSE 流式
     ================================================================== */

  /**
   * 跑一轮问诊，边跑边回调阶段状态（第 46/47 节）。
   *
   * ⚠ 为什么不用 `EventSource`
   * --------------------------
   * 它只能发 GET、不能带 `Authorization` 头。本接口要发用户输入的正文，
   * 也必须带 token，所以只能用 `fetch()` 读响应体流。
   *
   * ⚠ 为什么不能用 `response.json()`
   * -------------------------------
   * 流式响应的 body 是一个**逐步到达**的字节流，`json()` 会等到整个
   * 响应结束才返回——那正好把流式等待变成了普通等待，阶段状态一条都
   * 看不到，而页面看起来和卡死没有区别。
   *
   * @param {Object} payload  {session_id, content, attachment_ids}
   * @param {Object} handlers {stage(stageEvent), result(chatResponse), error(err), done()}
   * @returns {{abort: function}} 供「停止」按钮调用
   */
  function streamChat(payload, handlers) {
    var on = handlers || {};
    var ctrl = typeof AbortController !== "undefined" ? new AbortController() : null;

    //: 已经给出结论（收到 result 或 error）。此后不再报错——一轮问诊
    //: 拿到结果之后又冒出一条错误，会让页面把成功的那轮显示成失败。
    var settled = false;
    //: `done` 只回调一次。
    //:
    //: ⚠ 这两个标记**必须是分开的**。曾经只用一个 `settled`，结果
    //: `result` 事件把它置为 true，末尾那个 `.then` 看到 `settled`
    //: 就跳过了 `on.done()`——页面的 `running` 永远停在 true，
    //: 发送按钮卡在「停止」上，用户再也发不出第二条消息。
    //: 而流式路径**恰恰是靠 `result` 事件结束的**，所以这个 bug
    //: 在「一切正常」时 100% 触发。
    var finished = false;

    function notifyDone() {
      if (finished) {
        return;
      }
      finished = true;
      if (on.done) {
        on.done();
      }
    }

    function fail(err) {
      if (settled) {
        return;
      }
      settled = true;
      if (on.error) {
        on.error(err);
      }
      notifyDone();
    }

    var headers = { "Content-Type": "application/json; charset=utf-8" };
    var value = token();
    if (value) {
      headers.Authorization = "Bearer " + value;
    }

    window
      .fetch("/api/chat/stream", {
        method: "POST",
        headers: headers,
        body: JSON.stringify(payload),
        signal: ctrl ? ctrl.signal : undefined,
      })
      .then(function (resp) {
        if (!resp.ok) {
          // 这里能拿到状态码的，都是「响应头之前」就失败的请求：
          // 校验错误、没登录。真正跑图时的失败是 200 + event: error
          // （响应头早发出去了，改不了状态码，详见 api/chat.py 的说明）。
          return readBody(resp).then(function (data) {
            throw makeError(resp.status, data);
          });
        }
        if (!resp.body || !resp.body.getReader) {
          throw new Error("当前浏览器不支持流式响应，请更换浏览器。");
        }
        return pump(resp.body.getReader());
      })
      .then(function () {
        notifyDone();
      })
      .catch(function (err) {
        if (err && err.name === "AbortError") {
          fail(Object.assign(new Error("已停止本轮分析。"), { aborted: true }));
          return;
        }
        fail(err);
      });

    /** 逐块读取并按 SSE 的帧边界切分。 */
    function pump(reader) {
      var decoder = new TextDecoder("utf-8");
      var buffer = "";

      function step() {
        return reader.read().then(function (chunk) {
          if (chunk.done) {
            // 收尾：最后一个帧可能没有以空行结束
            if (buffer.trim()) {
              handleFrame(buffer);
            }
            return;
          }
          // `{stream: true}` 很关键：一个中文字符的 UTF-8 是 3 个字节，
          // 可能被切在两个 chunk 之间。不加这个参数会解出乱码。
          buffer += decoder.decode(chunk.value, { stream: true });

          var at;
          while ((at = buffer.indexOf("\n\n")) >= 0) {
            var frame = buffer.slice(0, at);
            buffer = buffer.slice(at + 2);
            handleFrame(frame);
          }
          return step();
        });
      }
      return step();
    }

    function handleFrame(raw) {
      var event = "message";
      var dataLines = [];

      raw.split(/\r?\n/).forEach(function (line) {
        if (line.indexOf("event:") === 0) {
          event = line.slice(6).trim();
        } else if (line.indexOf("data:") === 0) {
          dataLines.push(line.slice(5).replace(/^ /, ""));
        }
        // 以 ":" 开头的是注释（心跳），忽略
      });

      if (!dataLines.length) {
        return;
      }
      var text = dataLines.join("\n");
      var data;
      try {
        data = JSON.parse(text);
      } catch (err) {
        data = { raw: text };
      }

      if (event === "stage") {
        if (on.stage) {
          on.stage(data);
        }
      } else if (event === "result") {
        settled = true;
        if (on.result) {
          on.result(data);
        }
      } else if (event === "error") {
        fail(new Error((data && data.message) || "分析失败，请重试。"));
      }
    }

    return {
      abort: function () {
        if (ctrl) {
          ctrl.abort();
        }
      },
    };
  }

  /* ==================================================================
     四、文件
     ================================================================== */

  /**
   * 上传一批文件，返回 `[{file_id, kind, name, mime, size, ...}]`。
   *
   * 用 `FormData` 让浏览器自己拼 multipart——手工拼 `Content-Type`
   * 会因为漏掉 boundary 而让后端完全收不到文件。
   */
  function uploadFiles(files, sessionId) {
    var form = new FormData();
    for (var i = 0; i < files.length; i += 1) {
      form.append("files", files[i], files[i].name);
    }
    form.append("session_id", sessionId || "");
    form.append("kind", ""); // 留空：让后端按**内容**判断是图片还是报告

    var headers = {};
    var value = token();
    if (value) {
      headers.Authorization = "Bearer " + value;
    }

    return window
      .fetch("/api/files", { method: "POST", headers: headers, body: form })
      .then(function (resp) {
        return readBody(resp).then(function (data) {
          if (!resp.ok) {
            throw makeError(resp.status, data);
          }
          return (data && data.items) || [];
        });
      });
  }

  var blobCache = {};

  /**
   * 取回一个文件的可用地址与类型（带鉴权）。
   *
   * ⚠ 不能直接写 `<img src="/api/files/xxx">`：那个接口要求
   * `Authorization` 头，而浏览器加载 `<img>` 时**不会**带上我们自己加的
   * 请求头（它甚至不知道有「我们」）。所以必须用 fetch 取回字节，
   * 转成 blob URL 再交给 `<img>`。
   *
   * 返回 `{url, type, isImage}` 而不只是 url：对话流里既可能挂图片
   * 也可能挂 PDF 报告，渲染方式完全不同，而消息记录里只存了 file_id，
   * 没有类型信息。blob 上的 `type` 来自后端响应头（`FileResponse`
   * 按扩展名推断的 MIME），比再猜一次可靠。
   * 缓存在内存里，同一张图滚上滚下不会重复请求；页面关闭时浏览器回收。
   */
  function fileInfo(fileId) {
    if (blobCache[fileId]) {
      return Promise.resolve(blobCache[fileId]);
    }

    var headers = {};
    var value = token();
    if (value) {
      headers.Authorization = "Bearer " + value;
    }

    return window
      .fetch("/api/files/" + encodeURIComponent(fileId), { headers: headers })
      .then(function (resp) {
        if (!resp.ok) {
          throw makeError(resp.status, null);
        }
        return resp.blob();
      })
      .then(function (blob) {
        var info = {
          url: window.URL.createObjectURL(blob),
          type: blob.type || "",
          isImage: (blob.type || "").indexOf("image/") === 0,
        };
        blobCache[fileId] = info;
        return info;
      });
  }

  function fileUrl(fileId) {
    return fileInfo(fileId).then(function (info) {
      return info.url;
    });
  }

  /* ==================================================================
     五、渲染小工具
     ================================================================== */

  var ESCAPES = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };

  /**
   * 转义 HTML。
   *
   * ⚠ 所有要拼进 `innerHTML` 的用户内容、模型输出都必须先过这里。
   * 模型的正文是**可以被用户间接影响的**（用户的症状描述会进提示词），
   * 不转义就等于把一条 XSS 路径留给用户输入。
   */
  function escapeHtml(text) {
    return String(text == null ? "" : text).replace(/[&<>"']/g, function (ch) {
      return ESCAPES[ch];
    });
  }

  /**
   * 渲染一小段 Markdown。
   *
   * 刻意只支持模型实际会用的那几种语法（标题、粗体、列表、引用），
   * 而不是引入一个 Markdown 库：
   *  - 库的体积比整个前端还大，而本项目没有构建步骤；
   *  - 全功能 Markdown 允许内联 HTML，那正是上面要防的东西。
   *
   * **先转义再拼标签**，所以标签一定是安全的。
   */
  function renderMarkdown(text) {
    var lines = String(text == null ? "" : text).split(/\r?\n/);
    var out = [];
    var listOpen = false;
    var quoteOpen = false;

    function closeList() {
      if (listOpen) {
        out.push("</ul>");
        listOpen = false;
      }
    }
    function closeQuote() {
      if (quoteOpen) {
        out.push("</blockquote>");
        quoteOpen = false;
      }
    }
    function inline(value) {
      return escapeHtml(value)
        .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
        .replace(/`([^`]+)`/g, "<code>$1</code>");
    }

    lines.forEach(function (raw) {
      var line = raw.replace(/\s+$/, "");

      if (!line.trim()) {
        closeList();
        closeQuote();
        return;
      }

      var heading = /^(#{1,6})\s+(.*)$/.exec(line);
      if (heading) {
        closeList();
        closeQuote();
        // `###` 与 `####` 都映射到 h3/h4：模型用 `####` 表示专科名，
        // 它在视觉上是下一级，但再小就比正文还小了
        var level = Math.min(Math.max(heading[1].length, 3), 4);
        out.push("<h" + level + ">" + inline(heading[2]) + "</h" + level + ">");
        return;
      }

      var bullet = /^\s*[-*+]\s+(.*)$/.exec(line);
      if (bullet) {
        closeQuote();
        if (!listOpen) {
          out.push("<ul>");
          listOpen = true;
        }
        out.push("<li>" + inline(bullet[1]) + "</li>");
        return;
      }

      var quote = /^>\s?(.*)$/.exec(line);
      if (quote) {
        closeList();
        if (!quoteOpen) {
          out.push("<blockquote>");
          quoteOpen = true;
        }
        out.push("<p>" + inline(quote[1]) + "</p>");
        return;
      }

      closeList();
      closeQuote();
      out.push("<p>" + inline(line) + "</p>");
    });

    closeList();
    closeQuote();
    return out.join("");
  }

  /** 第 40 节的 0-4 级风险徽章。 */
  function riskBadge(risk) {
    var level = Math.min(Math.max(parseInt((risk && risk.level) || 0, 10), 0), 4);
    var label = (risk && risk.label) || "";
    return (
      '<span class="risk-badge risk-' +
      level +
      '">' +
      escapeHtml(label || "风险等级 " + level) +
      "</span>"
    );
  }

  /** `2026-09-11T07:28:46` → `09-11 15:28`（后端给的是 UTC）。 */
  function formatTime(value) {
    if (!value) {
      return "";
    }
    var date = new Date(/[zZ]|[+-]\d{2}:?\d{2}$/.test(value) ? value : value + "Z");
    if (isNaN(date.getTime())) {
      return String(value);
    }
    return (
      pad2(date.getMonth() + 1) +
      "-" +
      pad2(date.getDate()) +
      " " +
      pad2(date.getHours()) +
      ":" +
      pad2(date.getMinutes())
    );
  }

  function pad2(num) {
    return (num < 10 ? "0" : "") + num;
  }

  function formatSize(bytes) {
    var size = Number(bytes) || 0;
    if (size < 1024) {
      return size + " B";
    }
    if (size < 1024 * 1024) {
      return (size / 1024).toFixed(0) + " KB";
    }
    return (size / 1024 / 1024).toFixed(1) + " MB";
  }

  /** 会话状态的中文名（与后端 `sessions.status` 的取值一一对应）。 */
  function statusText(status) {
    if (status === "emergency") {
      return "急症";
    }
    if (status === "closed") {
      return "已结束";
    }
    return "进行中";
  }

  /** 渲染顶部导航，四个页面共用，避免四份各写一遍又慢慢跑偏。 */
  function renderNav(active) {
    var box = document.getElementById("nav");
    if (!box) {
      return;
    }
    var me = user();
    var links = [
      { href: "/index.html", text: "首页", key: "home" },
      { href: "/history.html", text: "历史咨询", key: "history" },
    ];
    var html =
      '<a class="nav-brand" href="/index.html">AI 智慧医院</a><nav class="nav-links">';
    links.forEach(function (item) {
      html +=
        '<a href="' +
        item.href +
        '"' +
        (item.key === active ? ' class="active"' : "") +
        ">" +
        item.text +
        "</a>";
    });
    html += "</nav>";
    if (me) {
      html += '<span class="nav-user">' + escapeHtml(me.nickname) + "</span>";
    }
    box.innerHTML = html;
  }

  /** 统一的错误提示。`#error-box` 在每个页面里都有。 */
  function showError(message) {
    var box = document.getElementById("error-box");
    if (!box) {
      window.alert(message);
      return;
    }
    box.textContent = message;
    box.hidden = false;
  }

  function hideError() {
    var box = document.getElementById("error-box");
    if (box) {
      box.hidden = true;
      box.textContent = "";
    }
  }

  window.API = {
    // 登录态
    token: token,
    user: user,
    saveLogin: saveLogin,
    clearLogin: clearLogin,
    requireLogin: requireLogin,
    ensureAuth: ensureAuth,
    // 请求
    request: request,
    streamChat: streamChat,
    // 文件
    uploadFiles: uploadFiles,
    fileInfo: fileInfo,
    fileUrl: fileUrl,
    // 渲染
    escapeHtml: escapeHtml,
    renderMarkdown: renderMarkdown,
    riskBadge: riskBadge,
    formatTime: formatTime,
    formatSize: formatSize,
    statusText: statusText,
    renderNav: renderNav,
    showError: showError,
    hideError: hideError,
  };
})(window, document);
