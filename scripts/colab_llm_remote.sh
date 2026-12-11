#!/usr/bin/env bash
# Runs ON the Colab runtime (sent by scripts/colab_llm.sh). Idempotent.
# Installs and starts Ollama (localhost only), pulls the models, generates a bearer token
# in /content/llm_token, and starts the token proxy (/content/proxy.py, uploaded by the
# caller) on 127.0.0.1:8000. With "tunnel" as the second argument it also starts a
# cloudflared quick tunnel and writes its URL to /content/tunnel_url (fallback path).
# Usage: bash colab_llm_remote.sh "<models, space separated>" [ssh|tunnel]
set -euo pipefail
MODELS="$1"
MODE="${2:-ssh}"
# colab ssh gives a minimal PATH; Ollama installs into /usr/local/bin.
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:${PATH:-}"
# Same server settings as notebooks/colab_llm_server.ipynb (scripts/build_colab_notebook.py).
export OLLAMA_HOST=127.0.0.1:11434 OLLAMA_KEEP_ALIVE=24h OLLAMA_CONTEXT_LENGTH=16384 \
    OLLAMA_NUM_PARALLEL=2
cd /content

up() { curl -s -o /dev/null -w '%{http_code}' "$1" 2>/dev/null || true; }
wait_for() {
    for _ in $(seq "$2"); do
        [ "$(up "$1")" != "000" ] && return 0
        sleep 1
    done
    echo "remote: $1 did not come up" >&2
    return 1
}

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if ! command -v ollama >/dev/null; then
    # The installer needs zstd to unpack and pciutils/lshw to find the GPU.
    apt-get -qq update >/dev/null && apt-get -qq install -y zstd pciutils lshw >/dev/null
    curl -fsSL https://ollama.com/install.sh | sh >/content/ollama_install.log 2>&1
fi
ollama --version
if [ "$(up http://127.0.0.1:11434/api/version)" = "000" ]; then
    # setsid + nohup: the server outlives this ssh or exec call.
    setsid nohup ollama serve >/content/ollama.log 2>&1 </dev/null &
    wait_for http://127.0.0.1:11434/api/version 120
fi
for model in $MODELS; do
    ollama pull "$model" >>/content/pull.log 2>&1
    echo "remote: pulled $model"
done

if [ ! -s /content/llm_token ]; then
    (umask 077 && python3 -c 'import secrets; print(secrets.token_urlsafe(32))' \
        >/content/llm_token)
fi
if [ "$(up http://127.0.0.1:8000/api/version)" = "000" ]; then
    LLM_REMOTE_TOKEN="$(cat /content/llm_token)" setsid nohup python3 /content/proxy.py \
        >/content/proxy.log 2>&1 </dev/null &
    wait_for http://127.0.0.1:8000/api/version 30
fi

# Warm the first model through the proxy so the first agent call is not a cold load.
# No model named (GPU fits only): nothing to warm or check.
first="${MODELS%% *}"
if [ -n "$first" ]; then
curl -sf -H "Authorization: Bearer $(cat /content/llm_token)" \
    -H "Content-Type: application/json" \
    -d "{\"model\": \"$first\", \"messages\": [{\"role\": \"user\", \"content\": \"hi\"}],
         \"stream\": false, \"keep_alive\": \"24h\"}" \
    http://127.0.0.1:8000/api/chat >/dev/null
echo "remote: $first loaded"
# The model must sit wholly in GPU memory. A GPU this Ollama build can't drive, or one
# too small, leaves layers on the CPU, which runs many times slower; stop instead.
curl -s http://127.0.0.1:11434/api/ps | python3 -c '
import json, sys
name = sys.argv[1]
found = [m for m in json.load(sys.stdin)["models"] if m["name"] == name]
vram, size = (found[0]["size_vram"], found[0]["size"]) if found else (0, 1)
if vram < size:
    sys.exit("remote: %s not wholly on the GPU (%d of %d bytes)" % (name, vram, size))
print("remote: %s wholly on the GPU (%.0f GiB)" % (name, vram / 2**30))
' "$first"
fi

if [ "$MODE" = "tunnel" ]; then
    if [ ! -x /content/cloudflared ]; then
        curl -fsSL -o /content/cloudflared \
            https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64
        chmod +x /content/cloudflared
    fi
    if ! pgrep -f "cloudflared tunnel" >/dev/null; then
        setsid nohup /content/cloudflared tunnel --no-autoupdate --url http://127.0.0.1:8000 \
            >/content/tunnel.log 2>&1 </dev/null &
    fi
    for _ in $(seq 60); do
        url="$(grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' /content/tunnel.log | head -1 || true)"
        [ -n "$url" ] && break
        sleep 1
    done
    [ -n "$url" ] || { echo "remote: no tunnel URL; see /content/tunnel.log" >&2; exit 1; }
    echo "$url" >/content/tunnel_url
    echo "remote: tunnel up"
fi
echo "remote: ready"
