#!/usr/bin/env bash
# Colab GPU LLM server driven from the VM with the official Colab CLI.
#
#   scripts/colab_llm.sh up        create or reuse the runtime, start Ollama and the token
#                                  proxy there, forward it to 127.0.0.1:11435, check it
#   scripts/colab_llm.sh env       print the exports for the agents (eval "$(... env)")
#   scripts/colab_llm.sh status    runtime status, compute units, forward and probe
#   scripts/colab_llm.sh watch [m] log a probe every m minutes (default 10) until it dies
#   scripts/colab_llm.sh down      stop the forward and the runtime (stops spending units)
#
# Settings (environment): COLAB_SESSION (ai-semi-llm), COLAB_GPU (fallback order,
# "A100 H100 L4": the first one Colab assigns is used; recorded in the log), COLAB_MODELS
# ("gpt-oss:20b"; later "qwen3:30b-a3b qwen3:4b"), COLAB_LOCAL_PORT (11435; 11434 is the
# VM's own Ollama), COLAB_SSH_KEY (~/.ssh/id_ed25519_colab), COLAB_VIA (ssh, or tunnel
# for the cloudflared fallback), COLAB_CLI (the colab binary: default .venv-colab/ in the
# repo, else `colab` on the PATH), COLAB_FORWARD_WAIT_S (900: a live forward took about
# 10 minutes, Nov 27). For tests: COLAB_LOG_DIR, COLAB_SKIP_CHECK=1 (skip the model check
# at the end of up). An up that fails after its runtime exists takes it down again and
# names the step that failed.
#
# Colab allows ONE ssh session per runtime, and the forward holds it. So `up` on a
# healthy runtime does no ssh at all, and any setup first stops the forward.
#
# Ollama and the proxy listen on localhost on Colab. With COLAB_VIA=ssh nothing is
# public: the forward runs over `colab ssh --proxy-mode`. The bearer token is generated
# on Colab and kept on the VM only in $XDG_RUNTIME_DIR/ai_semi_colab/ (mode 600, cleared
# at reboot), never in the repo. Logs without secrets go to results/colab_llm/.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"  # the repo, wherever it is
cd "$ROOT"
COLAB="$ROOT/.venv-colab/bin/colab"
[ -x "$COLAB" ] || COLAB="$(command -v colab || echo "$COLAB")"
COLAB="${COLAB_CLI:-$COLAB}"
SESSION="${COLAB_SESSION:-ai-semi-llm}"
GPUS="${COLAB_GPU:-A100 H100 L4}"
MODELS="${COLAB_MODELS-gpt-oss:20b}"  # "" = no model: the GPU fit only
LOCAL_PORT="${COLAB_LOCAL_PORT:-11435}"
KEY="${COLAB_SSH_KEY:-$HOME/.ssh/id_ed25519_colab}"
VIA="${COLAB_VIA:-ssh}"
FORWARD_WAIT_S="${COLAB_FORWARD_WAIT_S:-900}"  # by the clock
STEP=""  # up's step under way: create, setup, forward, check
STATE="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/ai_semi_colab"
# Results root as config.py finds it: AI_SEMI_RESULTS, then local.toml, then the repo
RESULTS="$(sed -n 's/^results *= *"\(.*\)".*/\1/p' "$ROOT/local.toml" 2>/dev/null)"
[[ -n "$RESULTS" && "$RESULTS" != /* ]] && RESULTS="$ROOT/$RESULTS"
LOG_DIR="${COLAB_LOG_DIR:-${AI_SEMI_RESULTS:-${RESULTS:-$ROOT/results}}/colab_llm}"
SSH_HOST=root@colab-runtime
mkdir -p "$LOG_DIR"
(umask 077 && mkdir -p "$STATE")

[[ "$MODELS" =~ ^[a-z0-9:._/\ -]*$ ]] || { echo "bad COLAB_MODELS: $MODELS" >&2; exit 2; }
[ -x "$COLAB" ] || { echo "Colab CLI missing: $COLAB (set COLAB_CLI; README)" >&2; exit 2; }

SSH_OPTS=(
    -o "ProxyCommand=$COLAB ssh --proxy-mode -s $SESSION -i $KEY.pub"
    # Host keys change with every runtime; the WebSocket is already OAuth-authenticated.
    -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR
    -o IdentitiesOnly=yes -i "$KEY"
)

log() { echo "[colab_llm $(date +%H:%M:%S)] $*"; }
rssh() { ssh "${SSH_OPTS[@]}" "$SSH_HOST" "$@"; }
session_missing() { "$COLAB" status -s "$SESSION" 2>&1 | grep -q "not found"; }
probe() { curl -s -o /dev/null -w '%{http_code}' --max-time 10 "$1" 2>/dev/null || true; }
forward_alive() {
    [ -s "$STATE/forward.pid" ] && kill -0 "$(cat "$STATE/forward.pid")" 2>/dev/null
}
token_header() { echo "Authorization: Bearer $(cat "$STATE/token")"; }
server_ok() {
    # Authenticated probe through the forward (or tunnel): HTTP 200 means serving.
    [ -s "$STATE/token" ] || return 1
    [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 10 -H "$(token_header)" \
        "$(local_url)/api/version" 2>/dev/null || true)" = 200 ]
}
proxy_source() { cat scripts/colab_proxy.py; }

forward_loop() {
    # Keep the port forward up while wanted; reconnect after any drop.
    while [ "$(cat "$STATE/want" 2>/dev/null)" = up ]; do
        if session_missing; then
            log "session $SESSION is gone; forward stops"
            echo down >"$STATE/want"
            break
        fi
        log "forward connecting 127.0.0.1:$LOCAL_PORT -> $SESSION:8000"
        ssh "${SSH_OPTS[@]}" -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 \
            -o ServerAliveCountMax=4 -L "127.0.0.1:$LOCAL_PORT:127.0.0.1:8000" \
            "$SSH_HOST" </dev/null || rc=$?
        log "forward ended (exit ${rc:-0})"
        unset rc
        sleep 5
    done
}

stop_forward() {
    # Frees the runtime's single ssh session (the supervisor and its ssh child).
    echo down >"$STATE/want"
    if forward_alive; then
        local pid
        pid="$(cat "$STATE/forward.pid")"
        kill -- "-$pid" 2>/dev/null || kill "$pid" 2>/dev/null || true
        for _ in $(seq 20); do
            kill -0 "$pid" 2>/dev/null || break
            sleep 0.5
        done
        log "forward stopped"
    fi
    : >"$STATE/forward.pid"
}

start_forward() {
    if forward_alive; then
        log "forward already running (pid $(cat "$STATE/forward.pid"))"
        return
    fi
    echo up >"$STATE/want"
    local flog
    flog="$LOG_DIR/forward_$(date +%Y%m%d-%H%M%S).log"
    setsid nohup "$0" _forward >>"$flog" 2>&1 </dev/null &
    echo $! >"$STATE/forward.pid"
    log "forward supervisor pid $! (log $flog)"
    local until=$(($(date +%s) + FORWARD_WAIT_S))
    while [ "$(date +%s)" -lt "$until" ]; do
        [ "$(probe "http://127.0.0.1:$LOCAL_PORT/api/version")" != "000" ] && return
        sleep 1
    done
    echo "forward did not come up in $FORWARD_WAIT_S s; see $flog" >&2
    exit 1
}

wait_ssh_free() {
    # Colab may take a few seconds to release the session the forward held.
    for _ in $(seq 12); do
        rssh true 2>/dev/null && return
        sleep 5
    done
    echo "the runtime's ssh session stays busy (HTTP 429?)" >&2
    exit 1
}

remote_setup_ssh() {
    wait_ssh_free
    log "uploading proxy and running setup over ssh (pulls can take minutes)"
    proxy_source | rssh 'cat > /content/proxy.py'
    rssh 'cat > /content/fit_job.py' <scripts/colab_fit_job.py  # gpu_fit
    rssh 'cat > /content/helpers.py' <src/ai_semi/methods/helpers.py
    rssh bash -s -- "$(printf '%q' "$MODELS")" ssh <scripts/colab_llm_remote.sh
    (umask 077 && rssh cat /content/llm_token >"$STATE/token")
}

remote_setup_tunnel() {
    # Fallback: everything through the kernel (colab exec), then a cloudflared tunnel.
    log "fallback: setup through colab exec, then a cloudflared tunnel"
    local proxy_b64 remote_b64 fit_b64 helpers_b64
    proxy_b64="$(proxy_source | base64 -w0)"
    fit_b64="$(base64 -w0 scripts/colab_fit_job.py)"
    helpers_b64="$(base64 -w0 src/ai_semi/methods/helpers.py)"
    remote_b64="$(base64 -w0 scripts/colab_llm_remote.sh)"
    "$COLAB" exec -s "$SESSION" --timeout 3600 <<EOF
import base64, subprocess
open("/content/proxy.py", "wb").write(base64.b64decode("$proxy_b64"))
open("/content/fit_job.py", "wb").write(base64.b64decode("$fit_b64"))
open("/content/helpers.py", "wb").write(base64.b64decode("$helpers_b64"))
open("/content/colab_llm_remote.sh", "wb").write(base64.b64decode("$remote_b64"))
done = subprocess.run(["bash", "/content/colab_llm_remote.sh", "$MODELS", "tunnel"],
                      capture_output=True, text=True)
print(done.stdout[-3000:], done.stderr[-3000:])
if done.returncode:
    raise SystemExit(done.returncode)
EOF
    (umask 077 && "$COLAB" download -s "$SESSION" /content/llm_token "$STATE/token" \
        >/dev/null)
    "$COLAB" download -s "$SESSION" /content/tunnel_url "$STATE/url" >/dev/null
}

create_runtime() {
    # Each `colab new` already retries 502/503/504 three times with backoff and
    # reconciles a half-made assignment, so a failure here leaves nothing running.
    local gpu out
    for gpu in $GPUS; do
        log "creating runtime $SESSION ($gpu)"
        if out="$("$COLAB" new -s "$SESSION" --gpu "$gpu" 2>&1)"; then
            echo "$gpu" >"$STATE/gpu"
            log "runtime $SESSION created on $gpu"
            return
        fi
        log "no $gpu: $(echo "$out" | grep -E 'Error|refused|rejected' | tail -1 | cut -c1-160)"
    done
    echo "no runtime from any of: $GPUS" >&2
    exit 1
}

local_url() {
    if [ "$VIA" = tunnel ]; then cat "$STATE/url"; else echo "http://127.0.0.1:$LOCAL_PORT"; fi
}

up_failed() {
    # A failed up leaves nothing spending: past create, its runtime and forward go down.
    local rc=$?
    if [ "$rc" != 0 ] && [ -n "$STEP" ] && [ "$STEP" != create ]; then
        cmd_down || true
        echo "up failed at $STEP (exit $rc); its runtime was taken down" >&2
    fi
}

cmd_up() {
    if [ "$VIA" = ssh ] && [ ! -f "$KEY" ]; then
        echo "no SSH key $KEY; create it once: ssh-keygen -t ed25519 -N '' -f $KEY" >&2
        exit 2
    fi
    trap up_failed EXIT
    local fresh=0
    STEP=create  # a failed create leaves nothing running (create_runtime)
    if session_missing; then
        create_runtime
        fresh=1
    else
        log "reusing runtime $SESSION ($(cat "$STATE/gpu" 2>/dev/null || echo "GPU unknown"))"
    fi
    if [ "$fresh" = 0 ] && [ "$(cat "$STATE/via" 2>/dev/null)" = "$VIA" ] && server_ok &&
        { [ "$VIA" = tunnel ] || forward_alive; }; then
        log "server already answering at $(local_url); no setup, no new ssh session"
    elif [ "$VIA" = ssh ]; then
        STEP=setup
        stop_forward
        remote_setup_ssh
        STEP=forward
        start_forward
    else
        STEP=setup
        remote_setup_tunnel
    fi
    echo "$VIA" >"$STATE/via"
    STEP=check
    if [ "${COLAB_SKIP_CHECK:-0}" != 1 ] && [ -n "$MODELS" ]; then  # first model served
        curl -sf --max-time 30 -H "$(token_header)" "$(local_url)/api/tags" |
            grep -qF "\"${MODELS%% *}\"" || { log "${MODELS%% *} not served"; exit 1; }
    fi
    log "up; for the agents: eval \"\$(scripts/colab_llm.sh env)\""
    STEP=""
}

cmd_env() {
    [ -s "$STATE/token" ] || { echo "no token: run scripts/colab_llm.sh up" >&2; exit 1; }
    VIA="$(cat "$STATE/via" 2>/dev/null || echo "$VIA")"
    echo "export LLM_BACKEND=remote LLM_REMOTE_URL=$(local_url) LLM_REMOTE_TOKEN=$(cat "$STATE/token")"
}

cmd_status() {
    "$COLAB" status -s "$SESSION" || true
    "$COLAB" usage || true
    if forward_alive; then
        log "forward pid $(cat "$STATE/forward.pid")"
    else
        log "forward not running"
    fi
    if [ -s "$STATE/token" ]; then
        VIA="$(cat "$STATE/via" 2>/dev/null || echo "$VIA")"
        local code
        code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 10 -H "$(token_header)" \
            "$(local_url)/api/version" || true)"
        log "probe $(local_url)/api/version: HTTP $code"
    fi
}

cmd_watch() {
    # How long the runtime survives with no browser tab.
    local minutes="${1:-10}" wlog started
    wlog="$LOG_DIR/survival_$(date +%Y%m%d-%H%M%S).log"
    started="$(date +%s)"
    log "watching every $minutes min; log $wlog"
    while true; do
        local code alive=yes
        code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 20 -H "$(token_header)" \
            "$(local_url)/api/version" || true)"
        session_missing && alive=no
        echo "$(date -Is) elapsed_min=$((($(date +%s) - started) / 60)) session=$alive" \
            "probe=$code" >>"$wlog"
        [ "$alive" = no ] && break
        sleep "$((minutes * 60))"
    done
}

cmd_down() {
    stop_forward
    "$COLAB" stop -s "$SESSION" || true
    : >"$STATE/token"
    log "down"
}

case "${1:-}" in
    up) cmd_up ;;
    env) cmd_env ;;
    status) cmd_status ;;
    watch) cmd_watch "${2:-10}" ;;
    down) cmd_down ;;
    _forward) forward_loop ;;
    *)
        sed -n '2,10p' "$0"
        exit 2
        ;;
esac
