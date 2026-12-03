#!/usr/bin/env bash
set -euo pipefail

model="${1:-llama3.1:8b}"
url="${OLLAMA_URL:-http://127.0.0.1:11434}"

command -v curl >/dev/null 2>&1 || {
  printf 'curl is required for this test\n' >&2
  exit 1
}

printf 'Checking Ollama API at %s...\n' "$url"
curl --fail --silent --show-error "$url/api/tags" >/dev/null

printf 'Requesting a short generation from %s...\n' "$model"
curl --fail --silent --show-error "$url/api/generate" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$model\",\"prompt\":\"Reply with exactly: GPU test complete\",\"stream\":false}"
printf '\n\nLoaded models and GPU/CPU placement:\n'
docker compose exec ollama ollama ps

cat <<'EOF'

For GPU offload, ollama ps should report 100% GPU for a model that fits the
selected offload configuration. Also inspect logs for ROCm/GPU discovery errors.
EOF
