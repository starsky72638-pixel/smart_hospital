#!/usr/bin/env bash
# Qwen2.5-VL-7B-Instruct 多任务 LoRA SFT 训练参数（被 remote_train.sh source）
#
# 任务混合：主诉分诊路由（纯文本）+ 专科文本问诊（纯文本）+ 多模态图像判读（图文）
# 数据格式：Qwen-VL ChatML（{"messages":[...], "images":[...]}），由 build_sft_dataset.py 产出
#
# 显存参考（LoRA + bf16 + 冻结 ViT，实测区间）
#   max_length=2048, max_pixels≈1.0M, bs=1, grad_accum=8
#   - 80GB 卡：bs=2~4 可行，可 $((DP)) 卡 DataParallel/DeepSpeed ZeRO-2
#   - 40GB 卡：bs=1 + gradient_checkpointing 必需
#   - 24GB 卡：需 QLoRA（--quantization_bit 4）或降低 max_pixels

# ---- 必需路径（由 remote_train.sh 注入默认值，可用环境变量覆盖）----
: "${BUNDLE_DIR:?BUNDLE_DIR 未设置}"
MODEL_PATH="${MODEL_PATH:-$BUNDLE_DIR/model/Qwen2.5-VL-7B-Instruct}"
DATA_DIR="${DATA_DIR:-$BUNDLE_DIR/datasets/sft}"
OUTPUT_DIR="${OUTPUT_DIR:-$BUNDLE_DIR/outputs/sft_lora}"

# ---- 训练规模 ----
EPOCHS="${EPOCHS:-2}"
LR="${LR:-1e-4}"
BS="${BS:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
LORA_RANK="${LORA_RANK:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
MAX_LENGTH="${MAX_LENGTH:-2048}"
MAX_PIXELS="${MAX_PIXELS:-1003520}"      # ≈1280×784，Qwen2.5-VL 官方默认 1M 像素档
MIN_PIXELS="${MIN_PIXELS:-200704}"       # ≈448×448
ATTN_IMPL="${ATTN_IMPL:-sdpa}"           # 无 flash-attn 时用 sdpa（离线更稳）
GRAD_CKPT="${GRAD_CKPT:-true}"
SAVE_STEPS="${SAVE_STEPS:-200}"
LOG_STEPS="${LOG_STEPS:-5}"
NPROC="${NPROC_PER_NODE:-1}"

# ---- 数据集（混合集：三类任务按 vision:triage:consult = 2:4:4 抽样）----
TRAIN_JSONL="${TRAIN_JSONL:-$DATA_DIR/mix/train.jsonl}"
VAL_JSONL="${VAL_JSONL:-$DATA_DIR/mix/val.jsonl}"

# ---- ms-swift 兼容：不同版本 LoRA 开关名不同（train_type / tuner_type）----
TRAIN_TYPE_FLAG="--train_type"
if ! swift sft --help 2>/dev/null | grep -q -- "--train_type"; then
  TRAIN_TYPE_FLAG="--tuner_type"
fi
echo "[cfg] LoRA 开关：$TRAIN_TYPE_FLAG | ATTN_IMPL=$ATTN_IMPL | NPROC=$NPROC"

swift sft \
  --model "$MODEL_PATH" \
  --model_type qwen2_5_vl \
  --template qwen2_5_vl \
  "$TRAIN_TYPE_FLAG" lora \
  --lora_rank "$LORA_RANK" \
  --lora_alpha "$LORA_ALPHA" \
  --lora_dropout 0.05 \
  --target_modules all-linear \
  --freeze_vit true \
  --freeze_aligner true \
  --dataset "$TRAIN_JSONL" \
  --val_dataset "$VAL_JSONL" \
  --torch_dtype bfloat16 \
  --num_train_epochs "$EPOCHS" \
  --learning_rate "$LR" \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.05 \
  --per_device_train_batch_size "$BS" \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps "$GRAD_ACCUM" \
  --gradient_checkpointing "$GRAD_CKPT" \
  --max_length "$MAX_LENGTH" \
  --max_pixels "$MAX_PIXELS" \
  --min_pixels "$MIN_PIXELS" \
  --attn_impl "$ATTN_IMPL" \
  --save_steps "$SAVE_STEPS" \
  --save_total_limit 3 \
  --logging_steps "$LOG_STEPS" \
  --eval_strategy steps \
  --eval_steps "$SAVE_STEPS" \
  --dataloader_num_workers 4 \
  --dataset_num_proc 8 \
  --output_dir "$OUTPUT_DIR" \
  --report_to tensorboard \
  --seed 42
