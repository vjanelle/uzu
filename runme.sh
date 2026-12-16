#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
if [[ ! -x target/debug/cli ]]; then
  cargo build -p cli
fi

models="$HOME/.cache/uzu/models"
chat="$models/trymirai/Qwen4-35B-A3B-M"
export MIRAI_LOG_REFUSAL_PAYLOADS="${MIRAI_LOG_REFUSAL_PAYLOADS:-1}"
exec ./target/debug/cli server \
  --model "$chat" \
  --permission-model "${MIRAI_PERMISSION_MODEL:-$chat}" \
  --port 18085 --host 0.0.0.0 \
  --measure-energy "$@"
