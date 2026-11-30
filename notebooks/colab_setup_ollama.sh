#!/usr/bin/env bash
# Idempotent Ollama setup for a Colab GPU runtime. Run from the notebook:
#   !bash notebooks/colab_setup_ollama.sh <drive_cache_dir> <model> [<model> ...]
#
# Every step checks before acting, so re-running it is cheap:
#   1. Ollama binary: already on PATH -> use it; else restore it from the Drive cache; else install
#      it with the official script ONCE and save the installed files to the Drive cache.
#   2. Ollama server: already answering -> use it; else start it in the background.
#   3. Each model: already on the local disk -> use it; else restore it from the Drive cache; else
#      pull it ONCE and save it to the Drive cache.
# Models are served from the local disk (/content), not from Drive: Drive is only the cache.
set -euo pipefail

CACHE="${1:?usage: colab_setup_ollama.sh <drive_cache_dir> <model> [model...]}"
shift
MODELS=("$@")
BIN_CACHE="$CACHE/ollama_install"          # ollama binary and its GPU libraries
MODEL_CACHE="$CACHE/ollama_models"         # pulled model blobs and manifests
LOCAL_MODELS="/content/ollama_models"
URL="http://127.0.0.1:11434"

mkdir -p "$BIN_CACHE" "$MODEL_CACHE" "$LOCAL_MODELS"
export OLLAMA_MODELS="$LOCAL_MODELS"
export OLLAMA_HOST="127.0.0.1:11434"       # local only: never exposed outside this runtime
export OLLAMA_MAX_LOADED_MODELS=2          # text + vision model both stay in GPU memory
export OLLAMA_KEEP_ALIVE=30m

say() { echo "[setup] $*"; }

# ------------------------------------------------------------------ 1. binary
# Tesseract (free OCR) for the overlay-clock cross-check; installed only if missing.
if ! command -v tesseract >/dev/null 2>&1; then
  say "installing tesseract-ocr (first run of this runtime only)"
  apt-get -qq update >/dev/null && apt-get -qq install -y tesseract-ocr >/dev/null
fi

if command -v ollama >/dev/null 2>&1; then
  say "ollama already installed: $(ollama --version 2>/dev/null | head -1)"
elif [ -x "$BIN_CACHE/bin/ollama" ]; then
  say "restoring ollama from the Drive cache (no download)"
  cp "$BIN_CACHE/bin/ollama" /usr/local/bin/ollama
  if [ -d "$BIN_CACHE/lib/ollama" ]; then
    mkdir -p /usr/local/lib && cp -r "$BIN_CACHE/lib/ollama" /usr/local/lib/
  fi
  chmod +x /usr/local/bin/ollama
else
  say "first time: installing ollama with the official script"
  if ! command -v zstd >/dev/null 2>&1; then
    apt-get -qq update && apt-get -qq install -y zstd >/dev/null
  fi
  curl -fsSL https://ollama.com/install.sh | sh
  say "saving the installed files to the Drive cache for next time"
  mkdir -p "$BIN_CACHE/bin"
  cp "$(command -v ollama)" "$BIN_CACHE/bin/ollama"
  if [ -d /usr/local/lib/ollama ]; then
    mkdir -p "$BIN_CACHE/lib" && cp -r /usr/local/lib/ollama "$BIN_CACHE/lib/"
  fi
fi

# ------------------------------------------------------------------ 2. server
if curl -fs "$URL/api/version" >/dev/null 2>&1; then
  say "ollama server already running"
else
  say "starting ollama server (local only)"
  nohup ollama serve > /content/ollama.log 2>&1 &
  for _ in $(seq 1 60); do
    curl -fs "$URL/api/version" >/dev/null 2>&1 && break
    sleep 1
  done
  curl -fs "$URL/api/version" >/dev/null || { say "server did not start; see /content/ollama.log"; exit 1; }
fi

# ------------------------------------------------------------------ 3. models
have_local() { ollama list 2>/dev/null | awk 'NR>1 {print $1}' | grep -qx "$1"; }
for m in "${MODELS[@]}"; do
  [[ "$m" == *:* ]] || m="$m:latest"
  if have_local "$m"; then
    say "model $m already on local disk"
    continue
  fi
  name="${m%%:*}"; tag="${m##*:}"
  manifest_rel="manifests/registry.ollama.ai/library/$name/$tag"
  if [ -f "$MODEL_CACHE/$manifest_rel" ]; then
    say "restoring $m from the Drive cache (no download)"
    # copy the manifest and exactly the blobs it lists
    mkdir -p "$LOCAL_MODELS/$(dirname "$manifest_rel")" "$LOCAL_MODELS/blobs"
    cp "$MODEL_CACHE/$manifest_rel" "$LOCAL_MODELS/$manifest_rel"
    for d in $(grep -o 'sha256:[0-9a-f]*' "$MODEL_CACHE/$manifest_rel" | sort -u); do
      f="sha256-${d#sha256:}"
      [ -f "$LOCAL_MODELS/blobs/$f" ] || cp "$MODEL_CACHE/blobs/$f" "$LOCAL_MODELS/blobs/$f"
    done
    if have_local "$m"; then continue; fi
    say "cache for $m looks incomplete: pulling instead"
  fi
  say "first time: pulling $m (several GB, a few minutes)"
  ollama pull "$m"
  say "saving $m to the Drive cache for next time"
  mkdir -p "$MODEL_CACHE/$(dirname "$manifest_rel")" "$MODEL_CACHE/blobs"
  cp "$LOCAL_MODELS/$manifest_rel" "$MODEL_CACHE/$manifest_rel"
  for d in $(grep -o 'sha256:[0-9a-f]*' "$LOCAL_MODELS/$manifest_rel" | sort -u); do
    f="sha256-${d#sha256:}"
    [ -f "$MODEL_CACHE/blobs/$f" ] || cp "$LOCAL_MODELS/blobs/$f" "$MODEL_CACHE/blobs/$f"
  done
done

say "ready. models on this runtime:"
ollama list
