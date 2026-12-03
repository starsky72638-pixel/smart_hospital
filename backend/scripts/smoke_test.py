"""端到端冒烟测试：HTTP → Service → LangGraph → MCP → 模型 → 落库 的完整链路。

用法（需先启动服务）：

    cd backend
    ../.venv/Scripts/python.exe scripts/smoke_test.py
    ../.venv/Scripts/python.exe scripts/smoke_test.py --base-url http://127.0.0.1:8000

退出码：0 = 全部通过，1 = 存在失败项。

为什么这个文件不在 `pytest` 里
----------------------------
第 58 节把测试分七层，这是最外面的 End-to-End 层。它**要求服务已经起着**，
而这正是它不该进 `pytest` 的理由：一旦进去，「跑单测」就从
「两秒内出结果」变成「要先起服务」，于是没人再跑单测了。
放在这里，`pytest` 保持又快又无依赖，这一层则用一条命令单独跑。

它会**真的写数据库**：新建用户、会话、文件、结果，最后把会话删掉。
所以别拿它对着生产库跑。

这个脚本断言的重点是**契约**而不是文案：
「九段里第一节非空」有意义，「第一节等于某句话」没有——模型每轮说的都不一样。
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import httpx
from PIL import Image, ImageDraw

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

#: 信息完整的普通病例（部位/症状/时长齐全 → 不触发追问，直接进专科分派）
SYMPTOM = "右眼红痒三四天，早上分泌物多，最近换了新的护肤品。"
#: 高风险：命中 `risk_rules.json` 的胸痛 + 呼吸困难 → 必须在最早的分叉点短路
EMERGENCY = "胸口剧烈疼痛，出冷汗，喘不上气。"
#: 信息严重不足 → 走追问分支
VAGUE = "有点不舒服"

passed = 0
failed = 0


def check(name: str, condition: bool, detail: str = "") -> bool:
    """记一项断言，并**把它是否通过返回出去**。

    ⚠ 返回值不能省。调用方写的是 `if not check(...): return`——后续步骤
    都依赖前面拿到的 id，失败了继续跑只会引发一串莫名其妙的 `KeyError`。
    但如果这个函数不返回值，`not None` 恒为真，**每一道闸门都会在通过时
    把流程掐断**，表现是「第一个用例过了，后面全部跳过」。
    """
    global passed, failed
    condition = bool(condition)
    if condition:
        passed += 1
        print(f"  [PASS] {name}" + (f"  ({detail})" if detail else ""))
    else:
        failed += 1
        print(f"  [FAIL] {name}" + (f"  ({detail})" if detail else ""))
    return condition


def make_image(width: int = 3000, height: int = 2000, fmt: str = "JPEG") -> bytes:
    """生成一张指定尺寸的测试图（默认超过 1344 上限，用于验证降采样）。"""
    img = Image.new("RGB", (width, height), (238, 232, 226))
    draw = ImageDraw.Draw(img)
    draw.ellipse((900, 500, 1700, 1300), fill=(198, 120, 110), outline=(150, 70, 60), width=8)
    draw.text((140, 160), "TEST IMAGE - NOT REAL", fill=(90, 90, 90))
    buf = io.BytesIO()
    img.save(buf, fmt, quality=92)
    return buf.getvalue()


def describe_failure(response: httpx.Response) -> str:
    """把错误响应压成一行，方便失败时直接看出是哪一步。

    FastAPI 的校验错误体是一大坨嵌套 JSON，原样打出来会淹没终端。
    """
    try:
        body = response.json()
    except Exception:  # noqa: BLE001 - 非 JSON 响应（比如 502 的 HTML）
        return f"HTTP {response.status_code}: {response.text[:160]}"
    if isinstance(body, dict):
        detail = body.get("detail", body)
    else:
        detail = body
    return f"HTTP {response.status_code}: {json.dumps(detail, ensure_ascii=False)[:200]}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")

    print("=" * 62)
    print(f"智慧医院 · 端到端冒烟测试  ->  {base}")
    print("=" * 62)

    # 超时给到 300s：一次完整问诊要串四个专科，每个都可能调真实模型
    with httpx.Client(timeout=300.0) as client:
        health = run_health(client, base)
        if health is None:
            print("\n服务不可用，后续用例无法进行。请先启动：./scripts/serve.sh")
            return finish()

        using_mock = bool((health.get("model") or {}).get("using_mock"))

        run_static(client, base)
        session_id, auth = run_consult_flow(client, base)

        # ⚠ 后续步骤必须**沿用**创建会话时那个用户的 token。
        # `_login()` 每次都新建一个用户（见其文档字符串），拿它去查
        # 上一个用户建的会话，得到的 404 是**正确的**鉴权行为——
        # 脚本会显示一片红，而真正出的错是脚本自己换了身份。
        run_result_flow(client, base, session_id, auth)
        run_followup_flow(client, base, using_mock=using_mock)
        run_error_paths(client, base, session_id)

        # 清理放在最后，且要把**每一个**跑出来的会话都收进来。
        # 只删主流程那一个的话，急症会话会一轮一轮地留在开发库里——
        # 它带着 risk_level=4，人工翻库核对时最容易被当成真实病例。
        targets = [(session_id, auth)]
        targets.append(run_emergency_flow(client, base))
        run_cleanup(client, base, targets)

    return finish()


def finish() -> int:
    print("\n" + "=" * 62)
    print(f"结果: {passed} 项通过, {failed} 项失败")
    print("=" * 62)
    return 1 if failed else 0


# ---------------------------------------------------------------------------
# [1] 健康检查
# ---------------------------------------------------------------------------


def run_health(client: httpx.Client, base: str) -> dict | None:
    """第 48 节。「服务活着但依赖没接上」是这一步唯一要抓的东西。"""
    print("\n[1] 健康检查")
    r = client.get(f"{base}/api/health")
    check("GET /api/health 返回 200", r.status_code == 200, f"HTTP {r.status_code}")
    if r.status_code != 200:
        print("        响应:", r.text[:300])
        return None

    health = r.json()
    check("status 为 ok", health.get("status") == "ok")

    model = health.get("model") or {}
    check("模型角色齐全", {"main", "specialist"} <= set(model.get("roles") or {}))
    print(f"        provider={model.get('provider')}  using_mock={model.get('using_mock')}")

    # 数据库：整个链路最后要能落库，这里先确认。
    #
    # ⚠ `health["database"]` 里没有密码，但**有用户名和库名**。
    # 这里只打印 ok / 版本，不要把整个 dict 打出来。
    database = health.get("database") or {}
    check("数据库连通", bool(database.get("ok")), str(database.get("error", ""))[:120])
    if database.get("ok"):
        print(f"        MySQL {database.get('version')} / {database.get('database')}")

    prompts = health.get("prompts") or {}
    check("Prompt 层可加载", bool(prompts.get("ok")), f"{prompts.get('templates')} 个模板")
    check("每个模板都有版本号", all(prompts.get("versions", {}).values()))

    # ⚠ 这一条是本步骤的存在意义：MCP 会话没建立时 `ok` 必须是 False。
    # 只看「客户端对象存在」就报 True，会让运维在全绿的健康检查下
    # 面对每一次都失败的专科调用。
    mcp = health.get("mcp") or {}
    check("MCP 会话已建立", bool(mcp.get("ok")), str(mcp.get("error", ""))[:120])
    check("MCP 工具已注册", len(mcp.get("tools") or []) == 5, ",".join(mcp.get("tools") or []))

    return health


# ---------------------------------------------------------------------------
# [2] 前端静态资源
# ---------------------------------------------------------------------------


def run_static(client: httpx.Client, base: str) -> None:
    """四个页面与它们引用的静态文件（第 4、5 节）。

    逐个列出来而不是只测首页：`StaticFiles(html=True)` 对不存在的路径
    会回落到 `404.html`（本项目没有），于是少一个文件的表现是
    **页面能打开但功能没反应**，比 404 更难发现。
    """
    print("\n[2] 前端静态资源")
    for path, label in (
        ("/", "index.html"),
        ("/consult.html", "consult.html"),
        ("/result.html", "result.html"),
        ("/history.html", "history.html"),
        ("/css/style.css", "style.css"),
        ("/js/api.js", "api.js"),
        ("/js/home.js", "home.js"),
        ("/js/consult.js", "consult.js"),
        ("/js/result.js", "result.js"),
        ("/js/history.js", "history.js"),
    ):
        r = client.get(f"{base}{path}")
        check(f"GET {path}", r.status_code == 200, f"HTTP {r.status_code}, {len(r.content)}B")

    r = client.get(f"{base}/")
    if r.status_code == 200:
        check("首页含免责声明", "不能替代" in r.text)
        check("首页不再引用已删除的 app.js", "app.js" not in r.text)

    # 断言四个页面共用一套设计令牌，而不是各自内联样式
    r = client.get(f"{base}/css/style.css")
    if r.status_code == 200:
        for token in ("--surface", "--primary", "--danger"):
            check(f"style.css 含设计令牌 {token}", token in r.text)


# ---------------------------------------------------------------------------
# [3] 主流程：登录 → 建会话 → 传图 → 问诊 → 结果
# ---------------------------------------------------------------------------


def run_consult_flow(client: httpx.Client, base: str) -> tuple[str, dict[str, str] | None]:
    """一条走通的问诊链路。

    Returns:
        `(session_id, auth)` —— 后续步骤要拿**同一个用户**的 token 才能
        访问这个会话。返回空值表示这条链路没走通。
    """
    print("\n[3] 主流程（登录 → 建会话 → 传图 → 问诊 → 结果）")

    # ---- 登录 ----
    r = client.post(f"{base}/api/users", json={"nickname": "冒烟测试"})
    if not check("POST /api/users 返回 201", r.status_code == 201, describe_failure(r)):
        return "", None
    user = r.json()
    check("token 已签发", bool(user.get("token")))
    check("role 为 user", user.get("role") == "user")
    token = user["token"]
    auth = {"Authorization": f"Bearer {token}"}

    # ---- 未带 token 访问受保护接口 ----
    # 「未登录」与「token 失效」刻意返回同一个状态码（见 api/deps.py），
    # 所以这里只断言「被拒绝了」，不锁死具体是 401 还是 404。
    r = client.get(f"{base}/api/sessions")
    check("无 token 访问被拒绝", r.status_code in {401, 404}, f"HTTP {r.status_code}")

    # ⚠ token 必须是 ASCII：HTTP 头是按 latin-1/ascii 编码的，
    # 塞中文进去会在**客户端**就抛 UnicodeEncodeError，根本发不出去
    r = client.get(
        f"{base}/api/sessions", headers={"Authorization": "Bearer not-a-real-token"}
    )
    check("伪造 token 被拒绝", r.status_code in {401, 404}, f"HTTP {r.status_code}")

    # ---- 建会话 ----
    r = client.post(f"{base}/api/sessions", json={"title": "冒烟：眼科"}, headers=auth)
    if not check("POST /api/sessions 返回 201", r.status_code == 201, describe_failure(r)):
        return "", None
    session = r.json()
    session_id = session["id"]
    check("会话状态为 active", session.get("status") == "active")
    check("新会话没有消息", session.get("messages") == [])

    # ---- 传图 ----
    image_bytes = make_image()
    print(f"        测试图片: 3000x2000, {len(image_bytes) / 1024:.1f}KB（超过 1344 上限，验降采样）")
    r = client.post(
        f"{base}/api/files",
        headers=auth,
        files={"files": ("test.jpg", image_bytes, "image/jpeg")},
        data={"session_id": session_id},
    )
    if not check("POST /api/files 返回 201", r.status_code == 201, describe_failure(r)):
        return session_id, auth
    items = r.json().get("items") or []
    check("返回 1 个文件记录", len(items) == 1, f"实际 {len(items)}")
    if not items:
        return session_id, auth
    # 字段名是 `file_id` 而不是 `id`：这个值是给下一次请求
    # （`ChatRequest.attachment_ids`）用的引用，与数据库主键是两回事，
    # 叫 `file_id` 能让日志里一眼看出它是什么。
    file_id = items[0]["file_id"]
    check("文件类型判定为 image", items[0].get("kind") == "image", items[0].get("kind", ""))
    check("记录了图片尺寸", bool(items[0].get("width")), f"{items[0].get('width')}x{items[0].get('height')}")
    check("记录了文件大小", int(items[0].get("size", 0)) == len(image_bytes), str(items[0].get("size")))

    # ---- 问诊 ----
    r = client.post(
        f"{base}/api/chat",
        json={"session_id": session_id, "content": SYMPTOM, "attachment_ids": [file_id]},
        headers=auth,
    )
    if not check("POST /api/chat 返回 200", r.status_code == 200, describe_failure(r)):
        return session_id, auth
    chat = r.json()
    check("有回复正文", bool(chat.get("reply", "").strip()), f"{len(chat.get('reply', ''))} 字")
    check("有 trace_id", bool(chat.get("trace_id")))
    check("耗时为正数", isinstance(chat.get("elapsed_ms"), int) and chat["elapsed_ms"] > 0)
    check("带免责声明", "不能替代" in chat.get("disclaimer", ""))
    check("本轮已完成九段式", chat.get("finished") is True)
    check("调用了专科", bool(chat.get("specialties")), ",".join(chat.get("specialties") or []))
    check(
        "专科名与专科 key 数量一致",
        len(chat.get("specialty_names") or []) == len(chat.get("specialties") or []),
    )
    risk = chat.get("risk") or {}
    check("风险等级在 0-4 内", 0 <= int(risk.get("level", -1)) <= 4, f"level={risk.get('level')}")
    check("风险等级有中文名", bool(risk.get("label")), risk.get("label", ""))
    print(f"        专科={chat.get('specialties')}  风险={risk.get('level')}({risk.get('label')})")
    print("        回复前 80 字:", chat.get("reply", "")[:80].replace("\n", " "))

    # ---- 会话恢复（第 42 节：历史咨询要能接着问） ----
    r = client.get(f"{base}/api/sessions/{session_id}", headers=auth)
    if check("GET /api/sessions/{id} 返回 200", r.status_code == 200, describe_failure(r)):
        detail = r.json()
        roles = [m.get("role") for m in detail.get("messages") or []]
        check("消息含用户与助手两条", roles.count("user") >= 1 and roles.count("assistant") >= 1, str(roles))
        context = detail.get("medical_context") or {}
        # 这一条是「点进旧会话再问一句，系统还记不记得」的关键
        check("医疗上下文已持久化", bool(context.get("current_symptom")), f"键={sorted(context)}")

    return session_id, auth


def run_result_flow(
    client: httpx.Client, base: str, session_id: str, auth: dict[str, str] | None
) -> None:
    """第 39 节的九段式结果与第 20 节的专科原始意见。"""
    print("\n[4] 结果查询")
    if not session_id or auth is None:
        check("跳过：主流程未走通", False)
        return

    # 换个用户来验证越权：看不到别人的结果
    other = _login(client, base, nickname="冒烟测试-旁观者")
    if other is not None:
        r = client.get(f"{base}/api/results/{session_id}", headers=other)
        check("他人无法读取本会话结果", r.status_code in {403, 404}, f"HTTP {r.status_code}")

    r = client.get(f"{base}/api/results/{session_id}", headers=auth)
    if not check("GET /api/results/{id} 返回 200", r.status_code == 200, describe_failure(r)):
        return
    result = r.json()

    sections = result.get("sections") or {}
    check("第一节 症状总结 非空", bool(sections.get("symptom_summary")))
    check("第二节 初步分析方向 非空", bool(sections.get("analysis_direction")))
    check("第九节 免责声明 非空", bool(sections.get("disclaimer")))
    check("answer 与 sections 都在", bool(result.get("answer", "").strip()))

    # ⚠ 第三节的判据是**两分支**的，不能只断言「有内容」。
    #
    # 专科全部不可用时（模型欠费、限流、MCP 断链……），第三节**本来就该是空的**
    # ——第 64 节禁止系统为失败的专科编造结论。只断言「有专科意见」会把
    # 「上游挂了但系统如实降级」这个**正确行为**判成失败，而真实模型跑起来
    # 第一次就会撞上（本脚本就是在一次 403 欠费下暴露的这个问题）。
    #
    # 所以两个分支都要断言，而且降级分支断言得更严：不只是「没内容」，
    # 还必须**明确告诉用户缺了哪几个专科**。
    unavailable = result.get("unavailable_specialties") or []
    if unavailable:
        check(
            "第三节 无可信专科意见时为空（不编造）",
            not sections.get("specialty_analysis"),
            f"unavailable={unavailable} 但第三节仍有内容",
        )
        check(
            "降级轮如实告知缺失的专科",
            "未能提供" in result.get("answer", ""),
            f"unavailable={unavailable}",
        )
    else:
        check("第三节 有专科意见", bool(sections.get("specialty_analysis")))

    check("带 trace_id", bool(result.get("trace_id")))
    check("带创建时间", bool(result.get("created_at")))
    check("unavailable_specialties 是列表", isinstance(result.get("unavailable_specialties"), list))
    print(f"        结果 id={result.get('id')}  九段键={len(sections)}  不可用专科={unavailable}")

    # 专科原始意见（第 57 节的评估体系将来要吃这份数据）
    r = client.get(f"{base}/api/results/{session_id}/specialties", headers=auth)
    if check("GET .../specialties 返回 200", r.status_code == 200, describe_failure(r)):
        data = r.json()
        check("有专科条目", data.get("total", 0) >= 1, f"total={data.get('total')}")
        items = data.get("items") or []
        if items:
            first = items[0]
            check("专科条目含 status", bool(first.get("status")), first.get("status", ""))
            # 第 55 节：每一份专科意见都要能追溯到 Prompt 版本
            check("专科条目含 prompt_version", bool(first.get("prompt_version")), first.get("prompt_version", ""))
            check("专科条目含 model", bool(first.get("model")), first.get("model", ""))


# ---------------------------------------------------------------------------
# [5] 高风险短路（第 15 节）
# ---------------------------------------------------------------------------


def run_emergency_flow(
    client: httpx.Client, base: str
) -> tuple[str, dict[str, str] | None]:
    """急症必须在最早的分叉点短路，且这一轮也要有免责声明。

    ⚠ 「有回复」不够，要断言**没调专科**。真正要防的退化是
    「高风险照常跑完四个专科再附一句『建议就医』」——那样用户看到的
    是一份详尽的、看起来可以慢慢来的分析，而正确行为是立刻去急诊。

    返回 `(session_id, auth)` 供清理阶段使用：本函数会新建一个用户和一个
    会话，不还回去的话它们就留在开发库里了。
    """
    print("\n[5] 高风险短路")
    auth = _login(client, base)
    if auth is None:
        return "", None

    r = client.post(f"{base}/api/sessions", json={"title": "冒烟：急症"}, headers=auth)
    if not check("急症会话创建成功", r.status_code == 201, describe_failure(r)):
        return "", auth
    session_id = r.json()["id"]

    r = client.post(
        f"{base}/api/chat",
        json={"session_id": session_id, "content": EMERGENCY},
        headers=auth,
    )
    if not check("急症问诊返回 200", r.status_code == 200, describe_failure(r)):
        return session_id, auth
    chat = r.json()

    risk = chat.get("risk") or {}
    check("风险等级判为 4", int(risk.get("level", -1)) == 4, f"level={risk.get('level')}")
    check("标记为紧急", risk.get("is_emergency") is True)
    check("未调用任何专科", not chat.get("specialties"), str(chat.get("specialties")))
    check("回复含急救指引", "120" in chat.get("reply", "") or "急诊" in chat.get("reply", ""))
    # 急症分支绕过了 output_guardrail，这一轮最不能缺免责声明
    check("急症轮仍有免责声明", "不能替代" in chat.get("disclaimer", ""))
    print(f"        level={risk.get('level')} label={risk.get('label')}")

    r = client.get(f"{base}/api/results/{session_id}", headers=auth)
    if r.status_code == 200:
        check("急症结果已落库", r.json().get("risk", {}).get("level") == 4)

    return session_id, auth


# ---------------------------------------------------------------------------
# [6] 追问分支（第 12 节）
# ---------------------------------------------------------------------------


def run_followup_flow(client: httpx.Client, base: str, *, using_mock: bool) -> None:
    """信息不足时先追问，且这一轮**不产出**九段式结果。

    ⚠ mock 模式下**这个分支到不了**：追问与否看的是抽出来的症状
    （`routing.should_ask_followup()` 检查部位/症状/时长是否齐全），
    而 Mock provider 对 `symptom_extraction` 返回的是一份**固定且完整**的
    症状，无论用户输入什么。所以「随便说一句含糊的话」在 mock 下
    照样会一路跑到专科分派。

    这里如实跳过而不是硬断言，否则 `MODEL_PROVIDER=mock` 的冒烟测试
    会永远红着——而一个「运行前就知道会红」的检查等于没有检查。
    这条分支的覆盖在 `app/tests/test_graph.py::test_followup_branch_skips_specialists`
    （那里直接构造空症状状态），以及真实模型下的本脚本。
    """
    print("\n[6] 追问分支")
    if using_mock:
        print("  [SKIP] mock 模式下症状抽取返回固定完整结果，触发不了追问分支")
        print("         覆盖见 app/tests/test_graph.py::test_followup_branch_skips_specialists")
        return

    auth = _login(client, base)
    if auth is None:
        return

    r = client.post(f"{base}/api/sessions", json={"title": "冒烟：追问"}, headers=auth)
    if not check("追问会话创建成功", r.status_code == 201, describe_failure(r)):
        return
    session_id = r.json()["id"]

    r = client.post(
        f"{base}/api/chat", json={"session_id": session_id, "content": VAGUE}, headers=auth
    )
    if not check("追问轮返回 200", r.status_code == 200, describe_failure(r)):
        return
    chat = r.json()

    check("标记需要补充信息", chat.get("needs_followup") is True)
    check("提出了问题", bool(chat.get("followup_questions")), str(chat.get("followup_questions"))[:80])
    check("本轮未调用专科", not chat.get("specialties"))
    # 追问轮不该给一个「看起来已经咨询完了」的结果页
    check("本轮未标记完成", chat.get("finished") is False)
    if chat.get("followup_questions"):
        check(
            "问题出现在回复正文里",
            chat["followup_questions"][0] in chat.get("reply", ""),
        )


# ---------------------------------------------------------------------------
# [7] 错误路径
# ---------------------------------------------------------------------------


def run_error_paths(client: httpx.Client, base: str, session_id: str) -> None:
    """非法输入要被**明确拒绝**，而不是静默接受。

    静默接受比报错更糟：用户上传了一张不是图片的文件，系统回一句
    「分析完成」，他会以为图被看过了。
    """
    print("\n[7] 错误路径")
    auth = _login(client, base)
    if auth is None:
        return

    if session_id:
        # 不属于自己的会话（用另一个用户的 token 去写）
        r = client.post(
            f"{base}/api/chat",
            json={"session_id": session_id, "content": SYMPTOM},
            headers=auth,
        )
        check("不能向他人会话发消息", r.status_code in {403, 404}, f"HTTP {r.status_code}")

    # 非图片内容
    r = client.post(
        f"{base}/api/files",
        headers=auth,
        files={"files": ("fake.jpg", b"this is definitely not an image", "image/jpeg")},
    )
    check("伪装成 jpg 的文本被拒绝", 400 <= r.status_code < 500, describe_failure(r))

    # 空文件
    r = client.post(
        f"{base}/api/files",
        headers=auth,
        files={"files": ("empty.jpg", b"", "image/jpeg")},
    )
    check("空文件被拒绝", 400 <= r.status_code < 500, describe_failure(r))

    # 不存在的会话
    r = client.post(
        f"{base}/api/chat",
        json={"session_id": "nope" * 10, "content": SYMPTOM},
        headers=auth,
    )
    check("不存在的会话被拒绝", 400 <= r.status_code < 500, describe_failure(r))

    # 缺少必填字段
    r = client.post(f"{base}/api/chat", json={"content": SYMPTOM}, headers=auth)
    check("缺 session_id 返回 422", r.status_code == 422, f"HTTP {r.status_code}")

    # 空内容且无附件
    r = client.post(
        f"{base}/api/chat", json={"session_id": "x" * 32, "content": ""}, headers=auth
    )
    check("空消息被拒绝", 400 <= r.status_code < 500, describe_failure(r))

    # 没有结果的新会话
    r = client.post(f"{base}/api/sessions", json={"title": "空会话"}, headers=auth)
    if r.status_code == 201:
        empty_id = r.json()["id"]
        r = client.get(f"{base}/api/results/{empty_id}", headers=auth)
        check("空会话取结果返回 404", r.status_code == 404, f"HTTP {r.status_code}")


# ---------------------------------------------------------------------------
# [8] 清理
# ---------------------------------------------------------------------------


def run_cleanup(
    client: httpx.Client,
    base: str,
    targets: list[tuple[str, dict[str, str] | None]],
) -> None:
    """删掉本次跑出来的**每一个**会话，别给开发库留垃圾。

    收一个列表而不是单个 `session_id`：本脚本会建不止一个会话
    （主流程 + 急症），每个用的是**不同用户**的 token，
    所以清理必须连着 `(session_id, auth)` 一起传——
    租户隔离是对的，越权删只会拿到 404。
    """
    print("\n[8] 清理")
    todo = [(sid, auth) for sid, auth in targets if sid and auth]
    if not todo:
        print("        跳过：没有走通的主流程，没有需要清理的会话")
        return

    for session_id, auth in todo:
        r = client.delete(f"{base}/api/sessions/{session_id}", headers=auth)
        check("DELETE /api/sessions/{id} 返回 204", r.status_code == 204, f"HTTP {r.status_code}")

        r = client.get(f"{base}/api/sessions/{session_id}", headers=auth)
        check("删除后查不到", r.status_code == 404, f"HTTP {r.status_code}")


def _login(client: httpx.Client, base: str, *, nickname: str = "冒烟测试") -> dict[str, str] | None:
    """登录并返回请求头。

    ⚠ 每次调用都会**新建**一个用户（见 `api/session.py::login` 的说明）：
    昵称不是秘密，按昵称找回会让任何输入「张三」的人看到张三的全部病史。
    所以**不能**靠「用同一个昵称登录」来复用身份——同一个 nickname 传两次
    拿到的是两个不同的用户，token 互不相通，用它去访问上一个用户建的会话
    只会得到 404（而且是正确的鉴权行为）。要复用一个身份就把返回的
    请求头传下去，别重新登录。
    """
    r = client.post(f"{base}/api/users", json={"nickname": nickname})
    if r.status_code != 201:
        check("登录失败", False, describe_failure(r))
        return None
    return {"Authorization": f"Bearer {r.json()['token']}"}


if __name__ == "__main__":
    sys.exit(main())
