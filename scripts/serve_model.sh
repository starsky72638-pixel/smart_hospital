#!/usr/bin/env sh
# 启动本地推理引擎 llama-server（llama.cpp 的 OpenAI 兼容服务）。
#
# 为什么要独立的启动脚本
# ----------------------
# 主程序（scripts/serve.sh）只负责 FastAPI，**不负责拉起模型服务**。
# 生产配置（.env 的 MODEL_PROVIDER=llamacpp / MODEL_BASE_URL=:8080）默认这台
# 引擎已经在监听 —— 没起来时所有模型调用都会连接失败（表现为「专科暂不可用」）。
# 这个脚本就是那条前置条件，把参数固定下来，避免每次手敲时漏掉关键开关。
#
# 为什么引擎从 ollama 换成 llama-server（2026-09-28 实测）
# -------------------------------------------------------
# 同一份 Q4_K_M 权重（4.68GB）+ mmproj（1.35GB）在这台 6GB 显卡上：
#    ollama       : 只把 3.09GB 放上显存，其余回落到 CPU
#                   → 24 个 prompt token 用了 42.5s、2 个输出 token 用了 29.9s
#                   → 约 0.067 token/s（不可用）
#    llama-server : 20/28 层上显卡，输出约 13.5 token/s，首 token 秒级
# 差距约 270 倍。这是「能不能真的跑 7B」的分界线，不是调优。
#
# Usage:
#     ./scripts/serve_model.sh                 # 前台运行，Ctrl-C 停止
#     NGL=24 ./scripts/serve_model.sh          # 覆盖单个参数
#     LOG=/tmp/llama.log ./scripts/serve_model.sh
#
# 参数与显存的对应关系（改之前先读，数字均为本机实测）
# ----------------------------------------------------
#   本机 RTX 4050 Laptop 6141 MiB，桌面占用约 0.6~0.8GB ⇒ 可用约 5.1~5.3GB
#   实测（启动后空闲）：NGL=20/-np 4/c 32768 -> 5657 MiB
#                       NGL=16/-np 3/c 32768 -> 5698 MiB
#                       NGL=20/-np 3/c 32768 -> 5717 MiB
#   ⇒ **降 NGL 几乎不省显存**（20→16 只差约 40 MiB）。占显存的大头是
#     mmproj（1.35GB，视觉塔，必须常驻）+ 总 KV 量（由 -c 决定，与 -np 无关）
#     + CUDA 计算缓冲。所以：想腾显存要降 `-c`，不要降 `-ngl`（降层反而拖速度）。
#   ⇒ 运行期余量只有约 130~230 MiB。已实测最重负载可承受：
#     应用侧最大图（1344 边长）单请求 + 3 路带图并发，全部 attempts=1 无 OOM。
#   ⚠ 余量确实很薄：如果换更大的权重、或把 MAX_IMAGE_SIDE 调高、
#     或同时跑别的占显存程序，优先把 CTX 降到 24576 再试。

set -e

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# ---- 可覆盖配置 ----
LLAMA_DIR="${LLAMA_DIR:-/e/smart_hospital/tools/llama-bin-cuda}"
MODEL="${MODEL:-E:/smart_hospital/models/gguf/Qwen2.5-VL-7B-SFT-Q4_K_M.gguf}"
# 多模态投影器（视觉塔）。**不能省**：没有它服务是纯文本的，
# 主 Agent 的 multimodal_analysis（读照片/报告）会直接失败。
MMPROJ="${MMPROJ:-E:/smart_hospital/models/gguf/mmproj-Qwen2.5-VL-7B-SFT-F16.gguf}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
# 总上下文；每 slot 分到 CTX/SLOTS。合并后的五官科专科 prompt 约 4700~5100 token，
# 加上输出与图片 token（应用侧最长边上限 1344 -> 实测约 2350 token），
# 单请求最坏需要 ≈8300 ⇒ CTX 不能低于 3×8300 ≈ 25000，这里取 32768。
CTX="${CTX:-32768}"
SLOTS="${SLOTS:-3}"
NGL="${NGL:-20}"
THREADS="${THREADS:-12}"
LOG="${LOG:-$ROOT/logs/llama-server.log}"
# 1 = 禁用提示词前缀缓存，0 = 启用。
# ⚠ 2026-10-01 起默认改为 **1**（原为 0）：见下方「缓存策略实测」末尾的勘误与处置——
#   缓存开时全部请求按 LCP 亲和挤进同一个槽（实测 179/186 落在 slot 2），
#   一次槽位挂死即整台服务停摆；关掉后不再有亲和。
#   代价约 +0.5~1.7 秒/请求（既有基线）；回退：NO_CACHE_PROMPT=0 sh scripts/serve_model.sh
NO_CACHE_PROMPT="${NO_CACHE_PROMPT:-1}"

BIN="$LLAMA_DIR/llama-server.exe"
[ -x "$BIN" ] || BIN="$LLAMA_DIR/llama-server"
if [ ! -x "$BIN" ]; then
    echo "错误：找不到 llama-server（找过 $LLAMA_DIR）—— 用 LLAMA_DIR=... 指定目录" >&2
    exit 1
fi
if [ ! -f "$MODEL" ]; then
    echo "错误：找不到权重文件 $MODEL —— 用 MODEL=... 指定" >&2
    exit 1
fi
if [ ! -f "$MMPROJ" ]; then
    echo "错误：找不到 mmproj $MMPROJ —— 用 MMPROJ=... 指定" >&2
    exit 1
fi

mkdir -p "$(dirname "$LOG")"

# 端口占用检查：已经有一个在跑时直接退出，而不是让第二个进程报一句
# 难以理解的 bind 失败（两个引擎抢同一个端口，症状是「服务起来了但请求超时」）。
if command -v netstat >/dev/null 2>&1; then
    if netstat -ano 2>/dev/null | grep -q "LISTENING" && \
       netstat -ano 2>/dev/null | grep ":$PORT " | grep -q "LISTENING"; then
        echo "错误：端口 $PORT 已被占用 —— 先停掉旧进程，或 PORT=8081 换端口" >&2
        exit 1
    fi
fi

# 缓存策略实测（2026-09-28，本机 RTX 4050 6GB）
# ------------------------------------------------
# 背景：曾出现「请求挂到客户端超时」的故障，日志特征是 n_past == n_tokens
# （缓存认为提示词已全部处理、实际没有推进）。当时的配置是 **-np 1 + 缓存开启**。
#
# 实测三组配置（同一台机器、同一权重、相同 system 前缀反复请求）：
#   配置                        串行3次   并发3次   带图并发3次   结果
#   -np 1 -c 16384 缓存开        挂死      —         —            历史故障
#   -np 3 -c 32768 缓存关        12.5s    8.1s      13.3s        正常
#   -np 3 -c 32768 缓存开        11.0s    6.4s       8.2s        正常（本次采用）
#
# 结论：挂死的触发条件是 **-np 1（单槽）**，不是缓存本身。多 slot 下缓存
# 是纯收益 —— 相同 system 前缀的第 2、3 次请求从 6.5s 降到 2.2s，
# 带图并发整体快 38%。故默认启用缓存。
# 万一在生产上再次观察到挂死：把本脚本的 NO_CACHE_PROMPT=1 打开重启即可，
# 代价是每次请求重算提示词（约多 4~5 秒）。
#
# ⚠⚠ 勘误（2026-10-01，实测推翻上面的结论）⚠⚠
# 生产**再次观察到挂死**，而且是 `-np 3 + 缓存开`（就是上表第 3 行那个「正常」配置）：
#   20:18:40 routing 请求（提示词 4120 字）跑不完 120 秒 → 客户端取消；
#   llama-server 只打印 `cancel task, id_task = 13280` 而**不中断在跑的生成**
#   （上游 ggml-org/llama.cpp#11414：取消是协作式的、只在 decode 循环边界检查），
#   该槽位再没释放；此后 8 个请求**一个都没被 launch**，逐个耗光自身超时，
#   用户看到「完全卡住」10 分 43 秒。
#   判据（全日志）：`launch_slot_` 186 次 / `release` 185 次，差额唯一 = task 13280。
#
# 由此更正两点：
#   ① 「-np 1 才是触发条件」**不成立** —— 多 slot 也没能挡住挂死；
#   ② 多 slot 并不能提供冗余：槽位按**提示词 LCP 亲和**分配，同一会话会全挤一个槽
#      （实测 186 次 launch 里 **179 次落在 slot 2**，slot 1 只用过 7 次）
#      ⇒ 名义 `-np 3`，**实际是单点**。
# 同一份日志同时显示解码速率在会话内**单调劣化**（5 分钟桶中位 13.79 → 6.76 tok/s，
# 最低 1.95），这才是「跑不完 120 秒」的前因；与该劣化强相关的线索是 ollama 的
# bge-m3 与 llama-server 抢同一块 6 GB 卡（但未做「嵌入开/关」隔离对照，未定论）。
#
# 处置（2026-10-01）：新增 `scripts/llama_watchdog.py` 作为**唯一**能兜住挂死的组件
# （默认只报告，`--apply` 才重启，判据见该文件 docstring）。
# 并把 `NO_CACHE_PROMPT` 的**默认值翻成 1**（本文件第 60 行处），理由与代价写清如下。
#
# 为什么翻默认值（默认假设，写在这里备查）
#   ① 直接打掉「单点」：槽位是按**提示词 LCP 相似度**挑的，缓存开着时同一会话的所有
#      请求都命中同一个槽（实测 179/186 落在 slot 2）。缓存关掉后相似度全部低于
#      0.100 阈值，不再有亲和 ⇒ 一个槽挂死不会再拖垮整台服务。这一条是**由实测日志
#      直接推出**的，不是猜测。
#   ② 本仓两次实测挂死（历史 `-np 1`、本次 `-np 3`）**都是缓存开**；唯一被实测标为
#      「正常」的配置是缓存关。但两次都没做「带取消的压力用例」隔离对照，
#      所以「缓存本身导致挂死」**仍未证实**，此处不宣称。
#   ③ 代价有既有基线（本文件上表）：串行 3 次 11.0s→12.5s、并发 3 次 6.4s→8.1s、
#      带图并发 3 次 8.2s→13.3s ⇒ 约 +0.5~1.7 秒/请求。相对一次问诊 240 秒量级，
#      这个代价换「不再出现 10 分钟级停摆」是划算的。
#   ④ 一行可回退：`NO_CACHE_PROMPT=0 sh scripts/serve_model.sh`。
#
# -np 3 的理由：LangGraph 的 Send 最多并行派发 3 个专科（合并后只有 3 个专科），
# 所以 3 是峰值并发。而 -c 是**总**上下文，slot 越多每个 slot 分到的越少：
#   实测五官科专科提示词（system+user，含 RAG 参考知识与提交前自检）
#   用 llama-server 的 /tokenize 量得 **5665~5916 token**；而失败重试阶梯的
#   最后一档输出上限是 3072（config/__init__.py 的 MODEL_MAX_TOKENS_RETRY_LADDER）。
#   -np 4 -> 8192/slot，5916 + 3072 = 8988 **超出 796 token，最终重试会被截断**；
#   -np 3 -> 11008/slot，余量 2000+，且总显存占用与 -np 4 几乎相同
#            （实测 5717 vs 5698 MiB，因为 KV 总量只由 -c 决定）。
CACHE_FLAG=""
if [ "$NO_CACHE_PROMPT" = "1" ]; then
    CACHE_FLAG="--no-cache-prompt"
fi

echo "启动 llama-server"
echo "  权重     : $MODEL"
echo "  mmproj   : $MMPROJ"
echo "  监听     : http://$HOST:$PORT  (OpenAI 兼容: /v1)"
echo "  上下文   : 共 $CTX token / $SLOTS slot = 每 slot $((CTX / SLOTS)) token"
echo "  显卡层数 : $NGL 层  |  线程: $THREADS  |  缓存: $([ -n "$CACHE_FLAG" ] && echo 关闭 || echo 开启)"
echo "  日志     : $LOG"
echo

# -ctk/-ctv q8_0：KV cache 量化到 8bit。在 6GB 卡上这是「4 个 slot 还能开」的前提；
# 换来的是极小的质量损失（KV 不是权重，重训/权重量化都不受影响）。
exec "$BIN" \
    -m "$MODEL" \
    --mmproj "$MMPROJ" \
    -c "$CTX" -np "$SLOTS" \
    -ngl "$NGL" -t "$THREADS" \
    -ctk q8_0 -ctv q8_0 \
    $CACHE_FLAG \
    --host "$HOST" --port "$PORT" \
    > "$LOG" 2>&1
