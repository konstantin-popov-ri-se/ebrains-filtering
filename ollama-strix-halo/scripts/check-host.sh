#!/usr/bin/env bash
set -euo pipefail

failures=0

require_command() {
  if ! command -v "$1" >/dev/null 2>&1; then
    printf 'MISSING: command %s\n' "$1" >&2
    failures=$((failures + 1))
  fi
}

require_device() {
  if [[ ! -e "$1" ]]; then
    printf 'MISSING: AMD device %s\n' "$1" >&2
    failures=$((failures + 1))
  elif [[ ! -r "$1" || ! -w "$1" ]]; then
    printf 'PERMISSION: current user cannot read/write %s\n' "$1" >&2
    ls -l "$1" >&2
    failures=$((failures + 1))
  else
    printf 'OK: %s\n' "$1"
  fi
}

printf 'CPU: '
if command -v lscpu >/dev/null 2>&1; then
  lscpu | awk -F: '/Model name/ {sub(/^[ \t]+/, "", $2); print $2; exit}'
else
  printf 'unknown (lscpu unavailable)\n'
fi

require_command docker
require_device /dev/kfd

# There can be multiple card/render nodes; Compose passes the whole directory.
if [[ ! -d /dev/dri ]]; then
  printf 'MISSING: /dev/dri directory\n' >&2
  failures=$((failures + 1))
elif ! compgen -G '/dev/dri/renderD*' >/dev/null; then
  printf 'MISSING: no /dev/dri/renderD* device\n' >&2
  failures=$((failures + 1))
else
  ls -l /dev/dri/renderD*
fi

if command -v docker >/dev/null 2>&1; then
  if ! docker info >/dev/null 2>&1; then
    printf 'DOCKER: daemon unavailable or current user lacks permission\n' >&2
    failures=$((failures + 1))
  elif ! docker compose version >/dev/null 2>&1; then
    printf 'MISSING: Docker Compose v2 plugin\n' >&2
    failures=$((failures + 1))
  else
    printf 'OK: Docker daemon and Compose v2\n'
  fi
fi

if (( failures > 0 )); then
  cat >&2 <<'EOF'

Resolve the items above before starting Ollama. On Ubuntu, AMD compute requires
working amdgpu kernel drivers/firmware and access to render and video groups.
Install Docker Engine and the Compose plugin from Docker's supported repository;
docker.io and docker-compose-v2 from Ubuntu are alternatives when maintained.
EOF
  exit 1
fi

printf '\nHost prerequisites look usable. GPU utilization will be verified after inference.\n'
