#!/usr/bin/env sh
# 部署自检（**只读**：不改任何状态、不拉任何服务、不写业务数据）
# ------------------------------------------------------------------
# 用途：开机 / 重启 / 换机器后，一条命令确认「本机部署是否已完整恢复」。
#
# 用法：
#     sh scripts/check_deploy.sh              # 默认检查 API 端口 8001
#     sh scripts/check_deploy.sh 8000         # 换端口
#
# 为什么默认 8001：宿主机 8000 被 milvus-attu 容器占用
#   （docker: milvus-attu  0.0.0.0:8000->3000/tcp），主程序只能换端口起。
#
# 五层依赖链（缺一层后面全废，所以按顺序报）：
#   MySQL 3306 → ollama 11434 → Milvus 19530 → llama-server 8080 → FastAPI <PORT>
#   ⚠ ollama 虽然不再跑生成，但 **RAG 的嵌入仍用它**（bge-m3, :11434）。
#     它不在时 RAG 不会报错，而是**静默退化成空检索** —— 必须显式检查。

API_PORT="${1:-8001}"
FAIL=0

line() { printf '%-46s %s\n' "$1" "$2"; }
ok()   { line "[ OK ] $1" "$2"; }
bad()  { line "[FAIL] $1" "$2"; FAIL=$((FAIL + 1)); }

port_listening() {
    netstat -ano 2>/dev/null | grep "LISTENING" | grep -q ":$1 "
}

echo "=============================================================="
echo " smart_hospital 部署自检   $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================================="
echo "-- 依赖层 ----------------------------------------------------"

# 1) MySQL
if port_listening 3306; then
    ok "MySQL :3306" "已监听"
else
    bad "MySQL :3306" "未监听 → net start MySQL80"
fi

# 2) ollama（RAG 嵌入，不能停）
if port_listening 11434; then
    ok "ollama :11434（RAG 嵌入 bge-m3）" "已监听"
else
    bad "ollama :11434（RAG 嵌入 bge-m3）" "未监听 → 起 Ollama；否则 RAG 静默降级"
fi

# 3) Milvus
if port_listening 19530; then
    ok "Milvus :19530" "已监听"
else
    bad "Milvus :19530" "未监听 → 起 Docker Desktop 后：cd /d/my-milvus && docker compose up -d"
fi

echo "-- 推理层 ----------------------------------------------------"

# 4) llama-server（真正的生成引擎；权重由启动脚本的 -m 固定）
LLAMA_HEALTH="$(curl -s -m 5 http://127.0.0.1:8080/health 2>/dev/null)"
case "$LLAMA_HEALTH" in
    *'"ok"'*) ok "llama-server :8080" "$LLAMA_HEALTH" ;;
    *Loading*) bad "llama-server :8080" "仍在加载模型（等 30~60s 再跑本脚本）" ;;
    *)         bad "llama-server :8080" "无响应 → sh scripts/serve_model.sh（须先确认 8080 空闲）" ;;
esac

# 载入的权重到底是不是微调产物 —— 这是「固定调用 7B 微调模型」的唯一真源
LOG="$(cd "$(dirname "$0")/.." && pwd)/logs/llama-server.log"
if [ -f "$LOG" ]; then
    LOADED_MMPROJ="$(grep -o "loaded multimodal model, '[^']*'" "$LOG" 2>/dev/null | tail -1 | sed "s/.*'\(.*\)'/\1/")"
    SLOTS="$(grep -o 'n_slots = [0-9]*' "$LOG" 2>/dev/null | tail -1)"
    case "$LOADED_MMPROJ" in
        *SFT*) ok "载入的 mmproj（视觉塔）" "$LOADED_MMPROJ" ;;
        "")    line "[ -- ] 载入的 mmproj（视觉塔）" "日志里还没出现（服务未起过？）" ;;
        *)     bad "载入的 mmproj（视觉塔）" "$LOADED_MMPROJ ← 非 SFT 微调版，检查 MMPROJ 变量" ;;
    esac
    [ -n "$SLOTS" ] && line "[ -- ] 并发槽位" "$SLOTS（由 -np 决定，应为 3）"
else
    line "[ -- ] llama-server 日志" "不存在：$LOG"
fi

echo "-- 应用层 ----------------------------------------------------"

# 5) FastAPI 主程序
API_HEALTH="$(curl -s -m 8 "http://127.0.0.1:$API_PORT/api/health" 2>/dev/null)"
if [ -z "$API_HEALTH" ]; then
    bad "FastAPI :$API_PORT" "无响应 → sh scripts/serve.sh --port $API_PORT"
else
    if echo "$API_HEALTH" | grep -q '"provider":"llamacpp"'; then
        ok "FastAPI :$API_PORT / 引擎" "provider=llamacpp（生产配置生效）"
    elif echo "$API_HEALTH" | grep -q '"provider":"ollama"'; then
        bad "FastAPI :$API_PORT / 引擎" "provider=ollama ← 回滚态，非生产配置"
    else
        bad "FastAPI :$API_PORT / 引擎" "未识别：$(echo "$API_HEALTH" | head -c 160)"
    fi
    echo "$API_HEALTH" | grep -q '"using_mock":false' \
        && ok "模型调用 / mock 开关" "using_mock=false" \
        || bad "模型调用 / mock 开关" "using_mock=true ← 走的是离线占位，不是真模型"
    echo "$API_HEALTH" | grep -q '"ok":true' \
        && ok "数据库 / 提示词 / MCP" "database+prompts+mcp 已就绪" \
        || bad "数据库 / 提示词 / MCP" "有一项未就绪，看上面的原始响应"
    echo "$API_HEALTH" | grep -o '"specialist.ent_eye":"[^"]*"' | tail -1 \
        | sed 's/^/       ent_eye 提示词版本：/'
fi

echo "--------------------------------------------------------------"
if [ "$FAIL" -eq 0 ]; then
    echo " 结论：全部就绪（0 项失败）"
else
    echo " 结论：$FAIL 项失败 —— 按上面 [FAIL] 行的箭头命令逐条修复后重跑本脚本"
fi
echo "=============================================================="
exit 0
