#!/usr/bin/env bash
# ==============================================================================
# 4-bit 量化导出：合并后的 Qwen2.5-VL-7B SFT 权重 → 可回迁本地 6GB 显卡的量化权重
# ==============================================================================
# 由 train.sh --stage quant 调用，也可独立运行。
#
# 用法：
#   bash export_4bit_awq.sh --model <merged_dir> --data <sft_dir> --out <awq_dir>
#   bash export_4bit_awq.sh --model ... --method gptq        # 备选量化后端
#
# 环境变量：N_SAMPLES(默认 256) SEQLEN(默认 512) QUANT_BITS(默认 4)
#
# ------------------------------------------------------------------ 显存核算
# Qwen2.5-VL-7B 由「ViT + Aligner + LLM」三段组成，量化粒度不同：
#     组件            参数量       fp16 占用      4-bit 占用
#     ViT + Aligner   ~0.68 B      ~1.36 GB       ~1.36 GB（AWQ 默认不动 ViT）
#     LLM             ~7.6  B      ~15.2 GB       ~4.30 GB（AWQ W4 g128）
#     ─────────────────────────────────────────────────────
#     权重小计                      ~16.6 GB       ~5.66 GB
#     推理 KV/激活（2K 上下文）      ~1.0 GB        ~1.0 GB
#     图像视觉 token 附加           视分辨率而定
#     ⇒ 4-bit 权重 + 推理开销 ≈ 6.7 GB，**6GB 显存属紧边界**。
#
# 本地 6GB 显卡的两条落地路径（本项目本地部署栈是 Ollama，优先路径 A）：
#   A. GGUF Q4_K_M（llama.cpp/Ollama）—— 权重大小 ≈4.7GB，KV 可用 CPU offload，
#      6GB 卡实测可跑；由 train.sh --stage gguf 产出。注意：VL 的视觉塔需配套
#      mmproj 文件，llama.cpp 对 Qwen2.5-VL 的支持随版本演进，落地前需实测。
#   B. AWQ 4-bit（vLLM / transformers + autoawq）—— 权重 ≈5.7GB，
#      需把 max_pixels 限制在 448×448 档（min_pixels）以压低视觉 token 数。
# 两条路径都建议把 max_pixels 限制在 ≤200704（≈448×448）后再评估显存余量。
# ==============================================================================
set -euo pipefail

MODEL=""; DATA_DIR=""; OUT=""; METHOD="${METHOD:-awq}"
N_SAMPLES="${N_SAMPLES:-256}"
SEQLEN="${SEQLEN:-512}"
QUANT_BITS="${QUANT_BITS:-4}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="${2:-}"; shift 2 ;;
    --data)  DATA_DIR="${2:-}"; shift 2 ;;
    --out)   OUT="${2:-}"; shift 2 ;;
    --method) METHOD="${2:-}"; shift 2 ;;
    -h|--help) sed -n '2,40p' "$0"; exit 0 ;;
    *) echo "未知参数：$1"; exit 2 ;;
  esac
done

die() { printf '\n[FATAL] %s\n' "$*" >&2; exit 3; }
say() { printf '\n=== %s ===\n' "$*"; }

[[ -n "$MODEL" ]] || die "缺 --model <合并后权重目录>"
[[ -d "$MODEL" ]] || die "权重目录不存在：$MODEL"
[[ -f "$MODEL/config.json" ]] || die "不是有效的 HF 权重目录（缺 config.json）：$MODEL"
[[ -n "$OUT" ]] || OUT="$(dirname "$MODEL")/$(basename "$MODEL")_${METHOD}${QUANT_BITS}bit"
command -v swift >/dev/null 2>&1 || die "未找到 swift（需先装 ms-swift）"

# 离线硬约束
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# ---------------------------------------------------------------- 校准集
# AWQ/GPTQ 校准只喂**纯文本**样本：多模态的 <image> 占位符在此无对应像素输入，
# 喂进去会让校准统计失真。故从 consult（纯文本问诊）里取前 N 条。
CALIB=""
if [[ -n "$DATA_DIR" && -f "$DATA_DIR/consult/train.jsonl" ]]; then
  CALIB="$(dirname "$OUT")/_calib_text_${N_SAMPLES}.jsonl"
  mkdir -p "$(dirname "$CALIB")"
  head -n "$N_SAMPLES" "$DATA_DIR/consult/train.jsonl" > "$CALIB"
  echo "校准集：$CALIB（$(wc -l < "$CALIB") 条纯文本样本）"
elif [[ -n "$DATA_DIR" && -f "$DATA_DIR/mix/train.jsonl" ]]; then
  CALIB="$(dirname "$OUT")/_calib_text_${N_SAMPLES}.jsonl"
  mkdir -p "$(dirname "$CALIB")"
  head -n "$N_SAMPLES" "$DATA_DIR/mix/train.jsonl" > "$CALIB"
  echo "校准集（mix 兜底）：$CALIB（$(wc -l < "$CALIB") 条，注意其中可能含 <image> 样本）"
else
  echo "[warn] 未提供有效 --data，跳过 --quant_dataset（由 swift 使用内置默认校准集）"
fi

# ---------------------------------------------------------------- 量化导出
say "量化导出：method=$METHOD bits=$QUANT_BITS → $OUT"
mkdir -p "$OUT"
ARGS=(
  --model "$MODEL"
  --quant_method "$METHOD"
  --quant_bits "$QUANT_BITS"
  --quant_n_samples "$N_SAMPLES"
  --quant_seqlen "$SEQLEN"
  --output_dir "$OUT"
  --safe_serialization true
)
[[ -n "$CALIB" ]] && ARGS+=(--quant_dataset "$CALIB")

swift export "${ARGS[@]}"

# ---------------------------------------------------------------- 校验
say "产物校验"
[[ -f "$OUT/config.json" ]] || die "量化产物缺 config.json：$OUT"
SRC_SZ=$(du -sm "$MODEL" | cut -f1)
OUT_SZ=$(du -sm "$OUT" | cut -f1)
echo "  fp16 合并权重 : ${SRC_SZ} MB"
echo "  量化产物      : ${OUT_SZ} MB  （压缩比 ≈ $(awk "BEGIN{printf \"%.2f\", $SRC_SZ/$OUT_SZ}")×）"
ls -1 "$OUT" | head -12 | sed 's/^/    /'
if [[ "$METHOD" == "awq" ]]; then
  grep -q '"quantization_config"' "$OUT/config.json" 2>/dev/null \
    && echo "  ✓ config.json 已写入 quantization_config" \
    || echo "  [warn] config.json 未见 quantization_config，本地加载前请确认"
fi
cat <<EOF

下一步（回迁本地 6GB 显卡）：
  路径 A（推荐，本地为 Ollama）：在服务器执行  bash train.sh --stage gguf  产出 Q4_K_M，
        拷回本机后  ollama create qwen25vl7b-sft -f Modelfile   （Modelfile: FROM <path>/qwen25vl7b_sft-Q4_K_M.gguf）
  路径 B（vLLM）：把 $OUT 拷回本机后用 autoawq/vLLM 加载，
        建议先设 max_pixels=200704（≈448×448）再压测显存；
        若仍超 6GB，改用路径 A 或进一步降低视觉分辨率。
EOF
say "完成：$OUT"
