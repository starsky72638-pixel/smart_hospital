#!/usr/bin/env bash
# ==============================================================================
# Qwen2.5-VL-7B-Instruct 多任务 LoRA 离线训练总入口（无网 40GB / 80GB 机房）
# ==============================================================================
# 作用：在**完全离线**的外部服务器上，一次性完成
#        ① LoRA SFT 训练 → ② 合并 LoRA → ③ 4-bit AWQ 量化 → ④（可选）GGUF 导出
#
# 前置：
#   1) bundle 已 scp 到服务器并解包；
#   2) 已执行 install_offline.sh 装好 venv（或用 CONDA_PYTHON 指定已有解释器）；
#   3) 数据集已由联网机跑 build_sft_dataset.py 产出并打进 bundle 的 datasets/sft/。
#
# 用法：
#   bash train.sh                        # = --stage all（训练+合并+AWQ量化）
#   bash train.sh --stage train          # 只训练
#   bash train.sh --stage merge          # 只合并 LoRA 到基座
#   bash train.sh --stage quant          # 只做 4-bit AWQ（需已 merge）
#   bash train.sh --stage gguf           # 合并权重 → GGUF Q4_K_M（本地 Ollama 6GB 用）
#   bash train.sh --stage all --smoke    # 小步冒烟：20 步即停，验证链路后再全量
#
# 常用环境变量覆盖（不传则用默认）：
#   NPROC_PER_NODE=1 CUDA_VISIBLE_DEVICES=0 EPOCHS=2 BS=1 GRAD_ACCUM=8 \
#   LORA_RANK=16 MAX_LENGTH=2048 MAX_PIXELS=1003520 OUTPUT_DIR=/path/to/out
#
# 显存档位（本项目两份目标机器）：
#   40GB（A100-40G / A800-40G）：BS=1 + GRAD_ACCUM=8 + gradient_checkpointing=true（默认档）
#   80GB（A100-80G / H100）：BS=2~4、GRAD_ACCUM 可降到 2~4；多卡设 NPROC_PER_NODE=N
# ==============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---------------------------------------------------------------- 布局自适应
# 两种运行形态：bundle 解包目录（train.sh 与 model/ datasets/ 同级）
#              或源码仓库（fine_tuning/train.sh，配置在 configs/ 下）
if [[ -d "$HERE/configs" ]]; then
  CFG_DIR="$HERE/configs"                       # 仓库布局
else
  CFG_DIR="$HERE/code/configs"                  # bundle 布局
fi
export BUNDLE_DIR="${BUNDLE_DIR:-$HERE}"

# ---------------------------------------------------------------- 参数解析
STAGE="all"
SMOKE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage) STAGE="${2:-}"; shift 2 ;;
    --smoke) SMOKE=1; shift ;;
    -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
    *) echo "未知参数：$1（-h 查看用法）"; exit 2 ;;
  esac
done

# ---------------------------------------------------------------- 离线环境（硬隔离联网）
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HOME="${HF_HOME:-$BUNDLE_DIR/model/.hf_home}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-$BUNDLE_DIR/model/.ms_cache}"
export WANDB_DISABLED=true
export SWANLAB_MODE=disabled
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# ---------------------------------------------------------------- 路径
MODEL_PATH="${MODEL_PATH:-$BUNDLE_DIR/model/Qwen2.5-VL-7B-Instruct}"
DATA_DIR="${DATA_DIR:-$BUNDLE_DIR/datasets/sft}"
OUTPUT_DIR="${OUTPUT_DIR:-$BUNDLE_DIR/outputs/sft_lora}"
MERGED_DIR="${MERGED_DIR:-$BUNDLE_DIR/outputs/merged_qwen25vl7b_sft}"
AWQ_DIR="${AWQ_DIR:-$BUNDLE_DIR/outputs/awq4bit_qwen25vl7b_sft}"
LOG_DIR="${LOG_DIR:-$BUNDLE_DIR/logs}"
mkdir -p "$LOG_DIR"

say()  { printf '\n=== %s ===\n' "$*"; }
die()  { printf '\n[FATAL] %s\n' "$*" >&2; exit 3; }
have() { command -v "$1" >/dev/null 2>&1; }

# ---------------------------------------------------------------- 目录兼容
# build_sft_dataset.py 产出的 vision 样本里 `images` 是**相对路径**
# （形如 "data/images/ent/xxx.jpg"，相对 fine_tuning/ 根）。
# 而 bundle 布局下图像实际落在 datasets/images → 到服务器上会全部解析失败。
# 处理策略（三级，全部幂等）：
#   ① 若 data/images 已存在（仓库布局）→ 无需处理；
#   ② 尝试软链 data/images -> datasets/images（Linux 默认可行，零拷贝）；
#   ③ 软链不可用（如 Windows 未开开发者模式、只读挂载）→ 直接复制一份。
# 最后把 cwd 切到 $BUNDLE_DIR，保证 swift 解析相对路径时基准正确。
link_layout() {
  if [[ ! -e "$BUNDLE_DIR/data/images" ]]; then
    if [[ -d "$BUNDLE_DIR/datasets/images" ]]; then
      mkdir -p "$BUNDLE_DIR/data" 2>/dev/null || true
      if ln -sfn "$BUNDLE_DIR/datasets/images" "$BUNDLE_DIR/data/images" 2>/dev/null; then
        echo "  图像路径：软链 data/images -> datasets/images"
      elif cp -r "$BUNDLE_DIR/datasets/images" "$BUNDLE_DIR/data/images" 2>/dev/null; then
        echo "  图像路径：软链不可用，已复制 data/images（约 105MB）"
      else
        echo "  [warn] 无法准备 data/images，vision 任务可能因图像缺失失败"
      fi
    else
      echo "  [warn] 未找到 datasets/images，vision 任务可能因图像缺失失败"
    fi
  fi
  cd "$BUNDLE_DIR" 2>/dev/null || true
}

latest_ckpt() {
  find "$OUTPUT_DIR" -maxdepth 3 -type d -name 'checkpoint-*' 2>/dev/null \
    | sort -t- -k2 -n | tail -1
}

# ---------------------------------------------------------------- 预检
precheck() {
  say "环境预检"
  have swift || die "未找到 swift 命令：请先执行 install_offline.sh 或激活已装 ms-swift 的环境"
  echo "  swift      : $(command -v swift)"
  echo "  CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES  NPROC_PER_NODE=${NPROC_PER_NODE:-1}"
  [[ -f "$MODEL_PATH/config.json" ]] || die "缺基座模型（需含 config.json）：$MODEL_PATH"
  echo "  基座模型   : $MODEL_PATH"
  local f
  for f in "$DATA_DIR/mix/train.jsonl" "$DATA_DIR/mix/val.jsonl"; do
    [[ -f "$f" ]] || die "缺数据集：$f（请在联网机跑 build_sft_dataset.py 后重新打包）"
    local n; n=$(wc -l < "$f")
    [[ "$n" -gt 0 ]] || die "数据集为空：$f"
    echo "  数据集     : $f  ($n 条)"
  done
  [[ -f "$CFG_DIR/train_lora_qwen25vl7b.sh" ]] || die "缺训练配置：$CFG_DIR/train_lora_qwen25vl7b.sh"
  echo "  训练配置   : $CFG_DIR/train_lora_qwen25vl7b.sh"
  # 图像路径可解析性抽检：vision 样本里是相对路径，迁移后极易踩空
  local vf="$DATA_DIR/vision/val.jsonl"
  if [[ -f "$vf" ]]; then
    if have python; then
      python - "$vf" <<'PY' || die "vision 样本的图像路径不可解析（见上方提示）"
import json, sys, os
p = sys.argv[1]
with open(p, encoding="utf-8") as f:
    row = json.loads(f.readline())
imgs = row.get("images") or []
print(f"  图像抽检   : {p} 首条 images={imgs}")
if not imgs:
    sys.exit(0)
ok = 0
for rel in imgs:
    if os.path.isabs(rel):
        good = os.path.exists(rel)
    else:
        good = os.path.exists(rel) or os.path.exists(os.path.join(os.getcwd(), rel))
    print(f"             {'OK ' if good else 'MISS'} {rel}  (cwd={os.getcwd()})")
    ok += good
sys.exit(0 if ok == len(imgs) else 7)
PY
    fi
  fi
  if have python; then
    python - <<'PY' || true
import importlib.util as u
for m in ("torch", "swift", "transformers", "peft"):
    s = u.find_spec(m)
    if s:
        mod = __import__(m)
        print(f"  {m:<13}: {getattr(mod, '__version__', '?')}")
try:
    import torch
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            print(f"  GPU{i}        : {p.name}  {p.total_memory/1024**3:.1f} GB")
    else:
        print("  GPU         : 不可见（torch.cuda.is_available() = False）")
except Exception as e:
    print(f"  GPU 探测失败: {type(e).__name__}: {e}")
PY
  fi
}

# ---------------------------------------------------------------- ① 训练
stage_train() {
  say "① LoRA SFT 训练"
  if [[ "$SMOKE" == "1" ]]; then
    export MAX_STEPS=20 SAVE_STEPS=20 LOG_STEPS=1 EPOCHS=1
    echo "  [smoke] 冒烟模式：MAX_STEPS=20，仅验证链路，产物不可用于交付"
  fi
  case "${NPROC_PER_NODE:-1}" in
    1) ;; 
    *) have torchrun || die "多卡训练需要 torchrun（未找到）" ;;
  esac
  # shellcheck source=/dev/null
  source "$CFG_DIR/train_lora_qwen25vl7b.sh" 2>&1 | tee "$LOG_DIR/train_$(date +%m%d_%H%M).log"
  echo "  训练结束，日志：$LOG_DIR"
}

# ---------------------------------------------------------------- ② 合并 LoRA
stage_merge() {
  say "② 合并 LoRA → $MERGED_DIR"
  local adapter; adapter="$(latest_ckpt)"
  [[ -n "$adapter" ]] || die "未找到 checkpoint：$OUTPUT_DIR（先跑 --stage train）"
  echo "  adapter = $adapter"
  swift export \
    --adapters "$adapter" \
    --merge_lora true \
    --safe_serialization true \
    --output_dir "$MERGED_DIR" 2>&1 | tee "$LOG_DIR/merge_$(date +%m%d_%H%M).log"
  echo "  合并产物：$MERGED_DIR（$(du -sh "$MERGED_DIR" | cut -f1)）"
}

# ---------------------------------------------------------------- ③ 4-bit 量化
stage_quant() {
  say "③ 4-bit AWQ 量化（→ 本地 6GB 显存部署）"
  [[ -d "$MERGED_DIR" ]] || die "缺合并权重：$MERGED_DIR（先跑 --stage merge）"
  local EXPORT_SH="$CFG_DIR/export_4bit_awq.sh"
  [[ -f "$EXPORT_SH" ]] || die "缺量化脚本：$EXPORT_SH"
  # shellcheck source=/dev/null
  bash "$EXPORT_SH" --model "$MERGED_DIR" --data "$DATA_DIR" --out "$AWQ_DIR" \
    2>&1 | tee "$LOG_DIR/awq_$(date +%m%d_%H%M).log"
}

# ---------------------------------------------------------------- ④ GGUF（可选）
stage_gguf() {
  say "④ GGUF Q4_K_M 导出（Ollama / llama.cpp 部署路径）"
  [[ -d "$MERGED_DIR" ]] || die "缺合并权重：$MERGED_DIR（先跑 --stage merge）"
  local SRC="${LLAMACPP_SRC:-$BUNDLE_DIR/source/llama.cpp}"
  [[ -d "$SRC" ]] || die "缺 llama.cpp 源码：$SRC（联网机 git clone 后重打包）"
  local OUT16="$BUNDLE_DIR/outputs/qwen25vl7b_sft-f16.gguf"
  local OUTQ4="$BUNDLE_DIR/outputs/qwen25vl7b_sft-Q4_K_M.gguf"
  python "$SRC/convert_hf_to_gguf.py" "$MERGED_DIR" --outfile "$OUT16" --output-type f16
  [[ -x "$SRC/build/bin/llama-quantize" ]] \
    || die "缺 llama-quantize：cd $SRC && cmake -B build -DGGML_CUDA=OFF && cmake --build build -j"
  "$SRC/build/bin/llama-quantize" "$OUT16" "$OUTQ4" Q4_K_M
  echo "  产物：$OUTQ4（$(du -h "$OUTQ4" | cut -f1)）"
  echo "  部署：创建 Modelfile（FROM $OUTQ4）后 ollama create qwen25vl7b-sft"
}

case "$STAGE" in
  precheck) link_layout; precheck ;;
  train)    link_layout; precheck; stage_train ;;
  merge)    link_layout; stage_merge ;;
  quant)    link_layout; stage_quant ;;
  gguf)     link_layout; stage_gguf ;;
  all)      link_layout; precheck; stage_train; stage_merge; stage_quant ;;
  *) echo "未知 --stage：$STAGE（可选 precheck|train|merge|quant|gguf|all）"; exit 2 ;;
esac
say "完成：stage=$STAGE"
