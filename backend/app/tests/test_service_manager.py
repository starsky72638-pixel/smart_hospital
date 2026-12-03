"""`app/service_manager.py` 的单元测试 —— 一键启动链路的硬约束。

这里守的是四条「错了会很难查」的性质：

1. **端口回退顺序**是用户指定的既定策略，不能被随手重排（换到的端口越远，
   用户越记不住，浏览器和 .env 也越容易对不上）。
2. **端口可用性用 bind 判定**，不是「连不上就算空闲」——TIME_WAIT 和独占端口
   都是「连不上但绑不上」，用错判据会挑到一个 uvicorn 随后绑不上的端口。
3. **复用判定只看服务自己说的话**（`/health` = ok），不看进程名。
   本机 Ollama 内部 runner 就叫 `llama-server.exe`，按名字判会认贼作父。
4. **清理只作用于本进程用 Popen 拉起的那个句柄**。用户自己起的服务、
   Ollama 的同名 runner，一个都不能碰。

跑法：`cd backend && pytest app/tests/test_service_manager.py -q`
"""

from __future__ import annotations

import http.server
import json
import socket
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from app import service_manager as sm


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def _free_port() -> int:
    """拿一个当前空闲的端口号（拿到就立刻释放，存在理论上的竞争，测试够用）。"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler 的既定接口
        body = b"{}"
        if self.path == "/health":
            body = json.dumps({"status": self.server.health_status}).encode()
        elif self.path == "/props":
            body = json.dumps(self.server.props).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:  # 静音，别把测试输出淹了
        return


class _FakeServer:
    """一个假的服务端：用来验证「是不是 llama-server」的判据。"""

    def __init__(self, *, health_status: str = "ok", props: dict | None = None) -> None:
        self.port = _free_port()
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", self.port), _Handler)
        self.httpd.health_status = health_status
        self.httpd.props = props or {"model_path": "/x/y.gguf", "model_ftype": "Q4_K_M",
                                     "total_slots": 3, "modalities": {"vision": True}}
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


def _spawn_sleeper(seconds: int = 60) -> subprocess.Popen:
    """起一个和模型无关的长命子进程，用来验证生命周期管理。"""
    return subprocess.Popen(
        [sys.executable, "-c", f"import time; time.sleep({seconds})"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
    )


def _alive(proc: subprocess.Popen) -> bool:
    return proc.poll() is None


# ---------------------------------------------------------------------------
# 1. 端口回退顺序
# ---------------------------------------------------------------------------
class TestCandidateOrder:
    def test_llama_order_matches_policy(self) -> None:
        """用户指定的 llama-server 邻近端口顺序必须原样生效。"""
        assert sm.candidate_ports(8080, sm.LLAMA_PORT_CANDIDATES)[:8] == [
            8080, 8090, 8070, 8100, 8060, 8110, 8050, 8120,
        ]

    def test_fastapi_order_matches_policy(self) -> None:
        assert sm.candidate_ports(8000, sm.FASTAPI_PORT_CANDIDATES)[:8] == [
            8000, 8010, 7990, 8020, 7980, 8030, 7970, 8040,
        ]

    def test_explicit_table_only_applies_to_its_own_head(self) -> None:
        """8080 的表不能被用在别的首选端口上。

        否则「FastAPI 端口回退」会跑出一串 8090/8070 —— 那是 llama-server 的地盘，
        两边开始互相抢端口。
        """
        seq = sm.candidate_ports(8050, sm.LLAMA_PORT_CANDIDATES)
        assert seq[0] == 8050
        assert 8090 not in seq[:4]

    def test_no_duplicates_and_no_privileged_ports(self) -> None:
        seq = sm.candidate_ports(8080, sm.LLAMA_PORT_CANDIDATES)
        assert len(seq) == len(set(seq))
        assert all(port > 1024 for port in seq)
        # 通用扩展必须兜得住（显式表只有 8 个）
        assert len(seq) > 8


# ---------------------------------------------------------------------------
# 2. 端口可用性判据
# ---------------------------------------------------------------------------
class TestPortFree:
    def test_free_port_is_free(self) -> None:
        assert sm.port_free("127.0.0.1", _free_port()) is True

    def test_listening_port_is_not_free(self) -> None:
        server = _FakeServer()
        try:
            assert sm.port_free("127.0.0.1", server.port) is False
        finally:
            server.close()

    def test_after_close_becomes_free(self) -> None:
        server = _FakeServer()
        port = server.port
        server.close()
        assert sm.port_free("127.0.0.1", port) is True


# ---------------------------------------------------------------------------
# 3. 「是不是一个健康的 llama-server」
# ---------------------------------------------------------------------------
class TestProbeLlama:
    def test_nothing_listening(self) -> None:
        assert sm.probe_llama("127.0.0.1", _free_port()).healthy is False

    def test_http_server_without_ok_health_is_not_llama(self) -> None:
        """端口上有 HTTP 服务但 /health 不是 ok ⇒ 不是 llama-server。

        这条对应「8080 被别的程序占着」的场景：不能因为端口通就认为模型可用。
        """
        server = _FakeServer(health_status="loading model")
        try:
            assert sm.probe_llama("127.0.0.1", server.port).healthy is False
        finally:
            server.close()

    def test_ok_health_is_llama_and_carries_props(self) -> None:
        server = _FakeServer()
        try:
            probe = sm.probe_llama("127.0.0.1", server.port)
            assert probe.healthy is True
            assert probe.model_name == "y.gguf"
            assert probe.ftype == "Q4_K_M"
            assert probe.vision is True
        finally:
            server.close()


class TestPortAvailability:
    def test_port_claimed_on_another_address_is_still_taken(self, monkeypatch) -> None:
        """**同号不同址也必须算「被占用」**（2026-10-01 实测的 docker 场景）。

        Windows 允许 `0.0.0.0:8000`（docker 里的 Milvus attu）与 `127.0.0.1:8000`
        并存，于是 `127.0.0.1:8000` 明明能绑上，同一个端口号上却已经住着另一个服务：
        浏览器敲 `127.0.0.1:8000` 到 FastAPI、敲 `localhost:8000`（解析成 ::1）到 attu。
        「能绑上」因此不足以判定端口干净，这条断言锁住那第二层判据。
        """
        monkeypatch.setattr(sm, "port_free", lambda host, port: True)
        monkeypatch.setattr(sm, "listening_ports", lambda: {8000: "6060"})
        assert sm.port_available("127.0.0.1", 8000) is False

    def test_port_nobody_listens_on_but_unbindable_is_taken(self, monkeypatch) -> None:
        """反面：没人在听但绑不上（独占/TIME_WAIT）也要判为不可用。"""
        monkeypatch.setattr(sm, "port_free", lambda host, port: False)
        monkeypatch.setattr(sm, "listening_ports", lambda: {})
        assert sm.port_available("127.0.0.1", 9000) is False

    def test_clean_port_is_available(self, monkeypatch) -> None:
        monkeypatch.setattr(sm, "port_free", lambda host, port: True)
        monkeypatch.setattr(sm, "listening_ports", lambda: {})
        assert sm.port_available("127.0.0.1", 9001) is True

    def test_listening_ports_reports_real_listener(self) -> None:
        """不打桩的真实验证：`listening_ports` 必须能认出真实监听者。"""
        server = _FakeServer()
        try:
            assert sm.listening_ports().get(server.port) is not None
        finally:
            server.close()


# ---------------------------------------------------------------------------
# 4. 端口选择：空闲就自己起、活的就复用、别的占用者就跳过
# ---------------------------------------------------------------------------
class TestSelectPort:
    def test_free_requested_port_is_used(self, monkeypatch) -> None:
        monkeypatch.setattr(sm, "port_free", lambda host, port: True)
        monkeypatch.setattr(sm, "listening_ports", lambda: {})
        monkeypatch.setattr(sm, "probe_llama", lambda host, port, timeout=2.5: sm.LlamaProbe(False))
        port, note, probe = sm._select_llama_port("127.0.0.1", 8080)
        assert (port, note, probe) == (8080, "", None)

    def test_occupied_by_foreign_takes_next_candidate(self, monkeypatch) -> None:
        """8080 被不相干的进程占着 ⇒ 退到 8090。"""
        monkeypatch.setattr(sm, "port_free", lambda host, port: port != 8080)
        monkeypatch.setattr(sm, "listening_ports", lambda: {8080: "4242"})
        monkeypatch.setattr(sm, "probe_llama", lambda host, port, timeout=2.5: sm.LlamaProbe(False))
        port, note, probe = sm._select_llama_port("127.0.0.1", 8080)
        assert port == 8090
        assert probe is None
        assert "8080" in note and "4242" in note

    def test_healthy_instance_is_reused_not_duplicated(self, monkeypatch) -> None:
        """端口上已经有个健康的 llama-server ⇒ 复用它，绝不再起一个。

        本机 6GB 显存只够一份 7B：起第二个不是"更保险"，是必然 OOM。
        """
        good = sm.LlamaProbe(healthy=True, model="/m/Qwen2.5-VL-7B-SFT-Q4_K_M.gguf")
        monkeypatch.setattr(sm, "port_free", lambda host, port: False)
        monkeypatch.setattr(sm, "listening_ports", lambda: {8080: "4144"})
        monkeypatch.setattr(sm, "probe_llama", lambda host, port, timeout=2.5: good)
        port, note, probe = sm._select_llama_port("127.0.0.1", 8080)
        assert port == 8080
        assert probe is good and note == ""

    def test_all_candidates_busy_returns_none(self, monkeypatch) -> None:
        monkeypatch.setattr(sm, "port_free", lambda host, port: False)
        monkeypatch.setattr(sm, "listening_ports", lambda: {8080: "1"})
        monkeypatch.setattr(sm, "probe_llama", lambda host, port, timeout=2.5: sm.LlamaProbe(False))
        port, note, probe = sm._select_llama_port("127.0.0.1", 8080)
        assert port is None and probe is None and note


# ---------------------------------------------------------------------------
# 5. 进程生命周期：只动自己拉起的那个
# ---------------------------------------------------------------------------
class TestOwnership:
    def test_shutdown_ignores_foreign_process(self) -> None:
        """没有自己启动的记录时，清理必须是空操作。

        对应硬要求：main.py 复用了用户手工启动的 llama-server 后退出，
        不可以把用户的服务杀掉。
        """
        foreign = _spawn_sleeper()
        try:
            sm._OWNED = None
            sm._CLEANUP_DONE = False
            assert sm.shutdown_owned_llama("单测", announce_noop=False) is False
            assert _alive(foreign) is True
        finally:
            foreign.kill()
            foreign.wait(timeout=10)

    def test_shutdown_kills_only_the_owned_handle(self) -> None:
        """两个同名/同源进程并存时，只有登记在 `_OWNED` 里的那个被停掉。"""
        owned_proc = _spawn_sleeper()
        bystander = _spawn_sleeper()
        try:
            sm._OWNED = sm.OwnedLlama(
                proc=owned_proc, pid=owned_proc.pid, host="127.0.0.1", port=8080,
                requested_port=8080, log_path=Path("nul"),
            )
            sm._CLEANUP_DONE = False
            assert sm.shutdown_owned_llama("单测", announce_noop=False) is True
            owned_proc.wait(timeout=15)
            assert _alive(owned_proc) is False
            assert _alive(bystander) is True, "清理动作越界，碰了不属于自己的进程"
        finally:
            for proc in (owned_proc, bystander):
                if _alive(proc):
                    proc.kill()
                proc.wait(timeout=10)
            sm._OWNED = None
            sm._CLEANUP_DONE = False

    def test_cleanup_is_idempotent(self) -> None:
        sm._OWNED = None
        sm._CLEANUP_DONE = False
        assert sm.shutdown_owned_llama("第一次", announce_noop=False) is False
        # 第二次什么都不做，但也不能报错（atexit 一定会再调一次）
        assert sm.shutdown_owned_llama("第二次", announce_noop=False) is False
        sm._CLEANUP_DONE = False

    def test_job_object_binding_keeps_child_alive(self) -> None:
        """挂进 Job Object 不等于杀掉它；绑定后子进程必须还活着。

        真正「父进程死 -> 子进程死」的内核保证由集成测试覆盖（要在进程外强杀
        父进程才能验）。这里守的是「绑定动作本身不产生副作用」。
        """
        proc = _spawn_sleeper()
        try:
            ok, note = sm._bind_child_to_job(proc.pid)
            assert note, "无论成败都要给出可供排障的说明"
            if ok:
                assert sm._JOB_HANDLE is not None, "句柄必须被持有，否则内核会立刻杀掉子进程"
            assert _alive(proc) is True
        finally:
            proc.kill()
            proc.wait(timeout=10)


# ---------------------------------------------------------------------------
# 6. 配置解析与开关
# ---------------------------------------------------------------------------
class TestConfigResolution:
    def test_env_wins_over_dotenv(self, monkeypatch) -> None:
        """与 `load_dotenv(override=False)` 同语义：真实环境变量优先。"""
        monkeypatch.setenv("SH_TEST_KEY_X", "from-env")
        monkeypatch.setattr(sm, "_read_env_file", lambda key: "from-file")
        assert sm._env_or_dotenv("SH_TEST_KEY_X", "default") == "from-env"

    def test_dotenv_used_when_env_absent(self, monkeypatch) -> None:
        monkeypatch.delenv("SH_TEST_KEY_Y", raising=False)
        monkeypatch.setattr(sm, "_read_env_file", lambda key: "from-file")
        assert sm._env_or_dotenv("SH_TEST_KEY_Y", "default") == "from-file"

    def test_split_base_url(self) -> None:
        assert sm.split_base_url("http://127.0.0.1:8080/v1") == ("127.0.0.1", 8080)
        assert sm.split_base_url("https://api.example.com/v1") == ("api.example.com", 443)
        assert sm.split_base_url("not a url") is None

    def test_autostart_off_by_default_for_imports(self) -> None:
        """`import app.main` 的场景不得拉起模型（否则跑单测会加载 7B）。"""
        plan = sm.bootstrap(entry_point=False)
        assert plan.status == "skipped"
        assert plan.actual_port is None

    def test_degraded_start_requires_explicit_opt_in(self, monkeypatch) -> None:
        monkeypatch.delenv("SMART_HOSPITAL_REQUIRE_MODEL", raising=False)
        monkeypatch.setattr(sm, "_read_env_file", lambda key: None)
        assert sm.degraded_start_allowed() is False
        monkeypatch.setenv("SMART_HOSPITAL_REQUIRE_MODEL", "0")
        assert sm.degraded_start_allowed() is True

    def test_failed_plan_makes_ready_check_raise(self, monkeypatch) -> None:
        """llama-server 起不来时必须抛错，而不是让服务"看起来正常"。"""
        monkeypatch.setattr(
            sm, "_PLAN",
            sm.LlamaPlan(status="failed", error="模拟：权重文件不存在"),
        )
        with pytest.raises(sm.LlamaStartupError, match="拒绝启动"):
            sm.ensure_llama_ready()
        sm._PLAN = None

    def test_ready_check_revalidates_health(self, monkeypatch) -> None:
        """bootstrap 之后、lifespan 之前服务被关掉 ⇒ 必须发现，而不是照旧放行。"""
        monkeypatch.setattr(
            sm, "_PLAN",
            sm.LlamaPlan(status="reused", host="127.0.0.1", actual_port=8080,
                         requested_port=8080, model=Path("m.gguf")),
        )
        monkeypatch.setattr(sm, "probe_llama", lambda host, port, timeout=2.5: sm.LlamaProbe(False))
        with pytest.raises(sm.LlamaStartupError, match="不再响应"):
            sm.ensure_llama_ready()
        sm._PLAN = None


# ---------------------------------------------------------------------------
# 7. 无代理探测
# ---------------------------------------------------------------------------
class TestNoProxy:
    def test_default_opener_has_proxy_ours_does_not(self) -> None:
        """A/B 对照：默认 opener 会挂代理处理器，我们的探测 opener 一个都不挂。

        `build_opener` 有个不太直观的语义：传入 `ProxyHandler({})` 会让它把
        **默认的** ProxyHandler 从处理器列表里剔除（`isinstance` 命中即 skip），
        而空代理实例本身因为没有任何 `*_open` 方法也不会被挂上 ——
        净效果就是「这个 opener 完全没有代理能力」。这条断言守的正是这个净效果：
        不是"代理被绕过"，而是"代理压根不存在"。
        """
        import urllib.request

        control = [
            type(h).__name__
            for h in urllib.request.build_opener(
                urllib.request.ProxyHandler({"http": "http://127.0.0.1:7897"})
            ).handlers
        ]
        ours = [type(h).__name__ for h in sm.no_proxy_opener().handlers]

        assert "ProxyHandler" in control, "前提不成立：对照组本该带上代理处理器"
        assert "ProxyHandler" not in ours, "探测 opener 里不该有任何代理处理器"

    def test_probe_ignores_system_proxy_env(self, monkeypatch) -> None:
        """把系统代理指到一个死地址，探测本机服务也必须成功。

        这是上一条的行为级证据：死代理不会回退，只要请求走了代理就必然失败。
        """
        server = _FakeServer()
        try:
            monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
            monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
            monkeypatch.setenv("NO_PROXY", "")
            monkeypatch.setenv("no_proxy", "")
            assert sm.probe_llama("127.0.0.1", server.port).healthy is True
        finally:
            server.close()

    def test_serve_model_probes_are_shadowed_too(self) -> None:
        """`scripts/serve_model.py` 的探测腿必须同样直连。

        它和 service_manager 是两条独立实现（一个是命令行工具、一个被 main.py 调用），
        只修一条就会出现「main.py 起得来，--verify 却报 502」这种自相矛盾的排查体验。
        """
        import importlib.util

        spec = importlib.util.spec_from_file_location("_sm_probe_check", sm.SERVE_MODEL_PY)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        handlers = [type(h).__name__ for h in module._NO_PROXY_OPENER.handlers]
        assert "ProxyHandler" not in handlers


# ---------------------------------------------------------------------------
# 8. FastAPI 端口回退
# ---------------------------------------------------------------------------
class TestFastApiPort:
    def test_falls_back_when_preferred_busy(self, monkeypatch) -> None:
        monkeypatch.setattr(sm, "port_free", lambda host, port: True)
        monkeypatch.setattr(sm, "listening_ports", lambda: {8000: "6060"})
        sm._FASTAPI_PORT = None
        assert sm.plan_fastapi_port("127.0.0.1", 8000) == 8010
        assert sm.current_fastapi_port(8000) == 8010
        sm._FASTAPI_PORT = None

    def test_uses_preferred_when_free(self, monkeypatch) -> None:
        monkeypatch.setattr(sm, "port_free", lambda host, port: True)
        monkeypatch.setattr(sm, "listening_ports", lambda: {})
        sm._FASTAPI_PORT = None
        assert sm.plan_fastapi_port("127.0.0.1", 8000) == 8000
        sm._FASTAPI_PORT = None

    def test_real_busy_port_is_detected(self) -> None:
        """不 monkeypatch 的真实验证：真占着的端口必须被认出来并跳过。"""
        server = _FakeServer()
        try:
            port = sm.plan_fastapi_port("127.0.0.1", server.port)
            assert port != server.port
            assert port in sm.candidate_ports(server.port, ())
        finally:
            server.close()
            sm._FASTAPI_PORT = None


# ---------------------------------------------------------------------------
# 9. 依赖检查与横幅
# ---------------------------------------------------------------------------
class TestDependencies:
    def test_three_dependencies_from_env(self, monkeypatch) -> None:
        monkeypatch.setenv("MYSQL_HOST", "127.0.0.1")
        monkeypatch.setenv("MYSQL_PORT", "3306")
        monkeypatch.setenv("RAG_EMBED_BASE_URL", "http://127.0.0.1:11434")
        monkeypatch.setenv("RAG_MILVUS_PORT", "19530")
        deps = sm.dependency_list()
        assert [d.label for d in deps] == ["MySQL", "Ollama", "Milvus"]
        assert [(d.host, d.port) for d in deps] == [
            ("127.0.0.1", 3306), ("127.0.0.1", 11434), ("127.0.0.1", 19530),
        ]

    def test_banner_prints_actual_ports_not_requested(self, capsys) -> None:
        plan = sm.LlamaPlan(
            status="started", host="127.0.0.1", requested_port=8080, actual_port=8090,
            port_changed=True, model=Path("Qwen2.5-VL-7B-SFT-Q4_K_M.gguf"),
        )
        sm.print_banner(plan, fastapi_host="127.0.0.1", fastapi_port=8010, fastapi_requested=8000)
        out = capsys.readouterr().out
        assert "8090" in out and "8080" in out      # 实际值 + 请求值都要有
        assert "8010" in out and "8000" in out
        assert "System Ready" in out
        assert "http://127.0.0.1:8010" in out       # 用户要照这个地址访问


# ---------------------------------------------------------------------------
# 10. 参数表单一来源
# ---------------------------------------------------------------------------
def test_llama_params_come_from_serve_model() -> None:
    """启动参数必须复用 serve_model.py，不能有第二份默认值副本。

    第二份副本的代价不是"多写几行"，是两边会静默漂移：改了 sh/py 里的
    `-np 3`，而 main.py 这条腿还是 4，于是 slot 上下文被切到 8192，
    专科 prompt + 重试就会超过上限（本仓踩过）。
    """
    mod = sm.load_serve_model()
    assert hasattr(mod, "build_command")
    assert mod.DEFAULT_SLOTS == "3"
    assert mod.DEFAULT_CTX == "32768"
    assert mod.DEFAULT_NO_CACHE_PROMPT == "1"


def test_shipped_main_window_config_exists() -> None:
    """正式启动配置必须存在，否则「以后怎么启动」这个问题又变成口头约定。"""
    project_root = Path(sm.__file__).resolve().parents[2]
    config = project_root / ".idea" / "runConfigurations" / "Smart_Hospital.xml"
    assert config.is_file(), f"缺少唯一正式启动配置：{config}"
    text = config.read_text(encoding="utf-8")
    assert "backend/app/main.py" in text.replace("$PROJECT_DIR$/", "")
    assert 'name="Smart Hospital"' in text
