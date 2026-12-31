#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
source .env
export MIRAI_WEB_SEARCH_PROVIDER BRAVE_SEARCH_API_KEY MIRAI_SERVER_API_KEY

cargo build --release -p cli

models="$HOME/.cache/uzu/models"
chat="$models/trymirai/Qwen4-35B-A3B-M"

# Use installed adapters unless the caller supplied a path for that model.
for harness in pi hermes; do
  adapter="$HOME/.cache/uzu/adapters/qwen4-$harness"
  [[ -d "$adapter" ]] || continue
  flag="--$harness-lora"
  for arg in "$@"; do
    [[ "$arg" == "$flag" || "$arg" == "$flag="* ]] && continue 2
  done
  set -- "$flag" "$adapter" "$@"
done

export MIRAI_LOG_REFUSAL_PAYLOADS="${MIRAI_LOG_REFUSAL_PAYLOADS:-1}"
exec ./target/release/cli server \
  --model "$chat" \
  --permission-model "${MIRAI_PERMISSION_MODEL:-$chat}" \
  --port 18085 --host 127.0.0.1 \
  --measure-energy "$@"
