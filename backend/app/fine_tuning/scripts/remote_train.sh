#!/usr/bin/env bash
# 兼容转发：权威实现已收敛到 train.sh（单一实现，避免两份脚本各自演化）。
# 保留本文件是为了让既有调用方（打包清单、运维习惯）继续可用。
# 用法与参数完全一致，见 train.sh 头部注释。
#
# 修复记录：原实现写死 `$(dirname)/../train.sh`，只在**仓库布局**
# （fine_tuning/scripts/remote_train.sh → fine_tuning/train.sh）成立。
# 而在 **bundle 布局** 下本脚本有两份拷贝：
#     bundle/remote_train.sh                → 需要 bundle/train.sh
#     bundle/code/scripts/remote_train.sh   → 需要 bundle/train.sh（不是 code/train.sh）
# 写死相对路径会指向不存在的文件。现改为按候选路径**探测**，两种布局都能命中。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

find_train() {
  local d
  for d in "$HERE" "$HERE/.." "$HERE/../.." "$HERE/../../.." "${BUNDLE_DIR:-}" "$PWD"; do
    [[ -n "$d" && -f "$d/train.sh" ]] && { printf '%s\n' "$d/train.sh"; return 0; }
  done
  return 1
}

TRAIN_SH="$(find_train || true)"
if [[ -z "$TRAIN_SH" ]]; then
  printf '[FATAL] 未找到 train.sh（已探测 HERE=%s 及其上三级、BUNDLE_DIR、$PWD）\n' "$HERE" >&2
  exit 3
fi

exec bash "$TRAIN_SH" "$@"
