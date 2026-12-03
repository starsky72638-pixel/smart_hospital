"""回归护栏：llama-server 槽位挂死判据（2026-10-01，现场故障驱动）。

背景（一手证据见 `logs/llama-server.log` 第 1438–1448 行）
----------------------------------------------------------
2026-09-30 20:18:40 的一次追问中，routing 请求跑不完 120 秒被客户端取消。
服务端只打印 `cancel task, id_task = 13280`，**没有中断在跑的生成**，
该槽位再也没被释放；此后 8 个请求一个都没被 launch（`launch_slot_` 计数
停在 179 不动），逐个耗光自身超时 ⇒ 用户看到「完全卡住」10 分 43 秒。

修法不是猜「模型没接上」或「显存不够」，而是把**挂死判据**写成可复跑的
纯函数并锁进测试：三条同时成立才算挂死（详见 `scripts/llama_watchdog.py`
的模块 docstring），任何一条单独成立都会误报，所以每条都要有反向用例。

为什么测试要跨目录加载 `scripts/` 下的脚本：该脚本是运维工具，不属于
`app` 包（pytest 的 rootdir 是 `backend/`），但它承载的判据是**产品级**
正确性的一部分，必须和产品代码一起回归。
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "llama_watchdog.py"


def _load_watchdog():
    assert _SCRIPT.exists(), f"看门狗脚本不存在：{_SCRIPT}"
    spec = importlib.util.spec_from_file_location("llama_watchdog", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    # 必须先登记进 sys.modules 再 exec：脚本里的 @dataclass 会通过
    # sys.modules[cls.__module__] 解析注解，缺失时会抛 AttributeError。
    sys.modules["llama_watchdog"] = module
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


wd = _load_watchdog()


# ---------------------------------------------------------------------------
# 一手证据：真实事故的最后 4 行（逐字抄自 logs/llama-server.log）
# ---------------------------------------------------------------------------
REAL_INCIDENT_TAIL = """\
90.27.773.537 I slot launch_slot_: id  2 | task 13280 | processing task, is_child = 0
92.27.840.933 W srv          stop: cancel task, id_task = 13280
94.28.894.644 W srv          stop: cancel task, id_task = 13283
96.31.831.617 W srv          stop: cancel task, id_task = 13285
"""

HEALTHY_TAIL = """\
110.00.000.000 I slot launch_slot_: id  2 | task 500 | processing task, is_child = 0
110.05.000.000 I slot print_timing: id  2 | task 500 | prompt eval time = 1000.00 ms
110.05.100.000 I slot      release: id  2 | task 500 | stop processing: n_tokens = 1200
111.00.000.000 I slot launch_slot_: id  2 | task 501 | processing task, is_child = 0
111.02.000.000 W srv          stop: cancel task, id_task = 501
111.02.300.000 I slot      release: id  2 | task 501 | stop processing: n_tokens = 900
"""


def test_real_incident_is_detected():
    """真实事故：cancel 无 release + 之后零 launch ⇒ 必须命中，且指向 13280。"""
    ev = wd.parse_events(REAL_INCIDENT_TAIL)
    assert ev.n_launch == 1, "真实尾部只有 1 次 launch（13280）"
    assert set(ev.cancelled) == {"13280", "13283", "13285"}
    assert ev.released == {}, "整个尾部没有任何 release —— 这正是挂死签名"

    # 取「最后一个 cancel 之后再过 180 秒」作为此刻
    now_rel = max(ev.cancelled.values()) + 3.0
    stuck = wd.detect_stuck(ev, now_rel, grace_seconds=120.0)

    assert stuck is not None, "三条判据全部成立时必须报挂死"
    assert stuck["task"] == "13280", "应指向被取消却没释放的那个 task"
    assert stuck["stuck_seconds"] > 120
    assert stuck["launches_total"] == 1


def test_healthy_log_is_not_flagged():
    """健康：每个 task 都有 release（含被取消后立刻释放的那个）⇒ 不报。"""
    ev = wd.parse_events(HEALTHY_TAIL)
    assert set(ev.released) == {"500", "501"}
    assert wd.detect_stuck(ev, now_rel=200.0, grace_seconds=120.0) is None


def test_cancelled_but_released_is_not_flagged():
    """反向：cancel 之后紧跟 release ⇒ 不许报（否则会去重启一个健康服务）。"""
    text = (
        "90.00.000.000 I slot launch_slot_: id  2 | task 9 | processing task, is_child = 0\n"
        "92.00.000.000 W srv          stop: cancel task, id_task = 9\n"
        "92.00.500.000 I slot      release: id  2 | task 9 | stop processing: n_tokens = 10\n"
    )
    ev = wd.parse_events(text)
    assert wd.detect_stuck(ev, now_rel=600.0, grace_seconds=120.0) is None


def test_cancelled_within_grace_is_not_flagged():
    """反向：还没超过宽限期（客户端超时=120s）⇒ 不许报，可能只是慢。"""
    ev = wd.parse_events(REAL_INCIDENT_TAIL)
    # 13280 在 92.27 取消；此刻只过了 30 秒
    now_rel = 92.27 + 0.5
    assert wd.detect_stuck(ev, now_rel, grace_seconds=120.0) is None


def test_cancelled_but_server_still_serving_is_not_flagged():
    """反向：cancel 之后**还有**新 launch ⇒ 服务端没死，不许报。"""
    text = (
        "90.00.000.000 I slot launch_slot_: id  2 | task 7 | processing task, is_child = 0\n"
        "92.00.000.000 W srv          stop: cancel task, id_task = 7\n"
        "95.00.000.000 I slot launch_slot_: id  2 | task 8 | processing task, is_child = 0\n"
        "95.10.000.000 I slot      release: id  2 | task 8 | stop processing: n_tokens = 30\n"
    )
    ev = wd.parse_events(text)
    assert wd.detect_stuck(ev, now_rel=600.0, grace_seconds=120.0) is None


def test_idle_server_without_any_cancel_is_not_flagged():
    """反向：纯空闲（全部 release、无 cancel）⇒ 不许报。"""
    text = (
        "110.00.000.000 I slot launch_slot_: id  2 | task 600 | processing task, is_child = 0\n"
        "110.05.100.000 I slot      release: id  2 | task 600 | stop processing: n_tokens = 1200\n"
    )
    ev = wd.parse_events(text)
    assert not ev.cancelled, "该夹具刻意不含任何 cancel"
    assert wd.detect_stuck(ev, now_rel=9999.0, grace_seconds=120.0) is None


def test_timestamp_parsing_matches_llama_cpp_format():
    """时间戳是「分.秒.毫秒.微秒」，换算成分钟必须单调可比。"""
    assert wd._to_rel_minutes("90.27.773.537") == pytest.approx(90 + 27.773 / 60, abs=1e-6)
    assert wd._to_rel_minutes("101.10.878.303") > wd._to_rel_minutes("90.27.773.537")


def test_slot_affinity_is_visible_in_real_tail():
    """真实事故里所有 launch 都落在同一个 slot 2（LCP 提示词缓存亲和）。

    这不是断言脚本行为，而是把「单槽即单点」这一事实钉在测试里：只要
    亲和还在，任何一次槽位挂死都会让整个服务端停摆。
    """
    ev = wd.parse_events(REAL_INCIDENT_TAIL)
    slots = {
        line.split("id")[1].split("|")[0].strip()
        for line in REAL_INCIDENT_TAIL.splitlines()
        if "launch_slot_" in line
    }
    assert slots == {"2"}
    assert ev.n_launch == 1


# ---------------------------------------------------------------------------
# 进程身份识别：Win11 24H2 已移除 wmic，必须能降级（2026-10-01 实测缺陷）
# ---------------------------------------------------------------------------


class TestProcessIdentity:
    """`is_llama_server()` 曾经恒为 False —— 因为它唯一的证据来源 wmic 已被移除。

    实测（本机 Windows build 26200）：`command -v wmic` 输出为空、
    `wmic process where ProcessId=... get CommandLine` 报 command not found
    ⇒ `process_cmdline()` 恒返回空串 ⇒ 看门狗每次都输出
    `verdict=server-not-running`，`--apply` 也永远不重启 —— 工具成了摆设，
    而且是在**最需要它的那次故障**上失效。这组用例把「命令行优先、
    映像名降级」两档都钉住。
    """

    def test_cmdline_with_our_path_is_recognised(self):
        assert wd.looks_like_llama_server(
            r"E:\smart_hospital\tools\llama-bin-cuda\llama-server.exe -m E:\x.gguf", ""
        )

    def test_cmdline_wins_over_image_name(self):
        """命令行拿得到时以它为准：映像名像 llama-server，但命令行是别的程序，不算。"""
        assert not wd.looks_like_llama_server(
            r"C:\Python312\python.exe tool.py", "llama-server.exe"
        )

    def test_falls_back_to_image_name_when_wmic_is_gone(self):
        assert wd.looks_like_llama_server("", "llama-server.exe")

    @pytest.mark.parametrize("image", ["python.exe", "com.docker.backend.exe", "", "llama.exe"])
    def test_empty_cmdline_and_other_image_is_not_ours(self, image):
        assert not wd.looks_like_llama_server("", image)

    def test_identity_reports_which_evidence_was_used(self, monkeypatch):
        monkeypatch.setattr(wd, "process_cmdline", lambda pid: "")
        monkeypatch.setattr(wd, "process_image_name", lambda pid: "llama-server.exe")
        assert wd.process_identity(17892) == (True, "image-name")

        monkeypatch.setattr(wd, "process_cmdline", lambda pid: r"E:\x\llama-server.exe")
        assert wd.process_identity(17892) == (True, "cmdline")

    def test_unidentified_port_holder_is_not_reported_as_server_down(self, monkeypatch):
        """端口被占但认不出是谁 ⇒ 报「无法判定」，**不能**报「服务没起」。

        报成「没起」的后果很实际：`--apply --start-if-down` 会去拉第二个实例，
        撞端口之后的症状比原问题更难查。这里的 PID/映像名取自本机真实情况
        （8000 端口上是 Docker Desktop 的端口代理，即 milvus-attu）。
        """
        monkeypatch.setattr(wd, "listening_pids", lambda port: [6060])
        monkeypatch.setattr(wd, "process_cmdline", lambda pid: "")
        monkeypatch.setattr(wd, "process_image_name", lambda pid: "com.docker.backend.exe")

        args = wd.build_parser().parse_args(["--port", "8000"])
        code, report = wd.check_once(args)
        assert code == 3
        assert report["verdict"] == "port-held-by-unidentified-process"
        assert report["pids_on_port"] == [6060]
