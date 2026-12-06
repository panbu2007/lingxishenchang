#!/usr/bin/env bash
set -euo pipefail

uv=/home/pb/.local/bin/uv
venv=/home/pb/.cache/synapbox-qwen3-asr/.venv
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

# start_dev gives its WSL session a unique owner. A reused service has no matching PID file.
if [[ ${1:-} == --stop-owned ]]; then
    [[ ${2:-} =~ ^[0-9a-f]{32}$ ]] || exit 2
    pid_file="${venv%/*}/dev-$2.pid"
    [[ -s "$pid_file" ]] || exit 0
    read -r pid < "$pid_file"
    [[ $pid =~ ^[1-9][0-9]*$ ]] || exit 2
    # The Windows client can exit before Linux children. Verify ownership even if the shell has gone.
    for member in $(pgrep -s "$pid" || true); do
        if grep -Fzxq "SYNAPBOX_ASR_OWNER=$2" "/proc/$member/environ" 2>/dev/null; then
            pkill -INT -s "$pid" -f 'synapbox-qwen3-asr/.venv/bin/python (server[.]py|-c)' 2>/dev/null ||
                kill -TERM -- "-$pid" 2>/dev/null || true
            break
        fi
    done
    # The owned process keeps fd 8 until exit, including while uvicorn drains a request.
    if ! flock -w 15 "$pid_file" true; then
        echo "Timed out waiting for the owned ASR process to exit." >&2
        exit 1
    fi
    rm -f -- "$pid_file"
    exit 0
fi

serve=false
sync=false
for arg in "$@"; do
    case "$arg" in
        --serve) serve=true ;;
        --sync) sync=true ;;
        *) echo "Usage: bash setup_wsl.sh [--serve] [--sync]" >&2; exit 2 ;;
    esac
done

if "$serve"; then
    port=${QWEN_ASR_PORT:-8001}
    mkdir -p "${venv%/*}"
    exec 9>>"${venv%/*}/listen-$port.lock"
    if ! flock -n 9 || [[ -n "$(ss -H -ltn "sport = :$port")" ]]; then
        echo "ASR port $port is already in use or starting." >&2
        exit 1
    fi
    if [[ ${SYNAPBOX_ASR_OWNER:-} =~ ^[0-9a-f]{32}$ ]]; then
        exec 8>"${venv%/*}/dev-$SYNAPBOX_ASR_OWNER.pid"
        flock 8
        printf '%s\n' "$$" >&8
    fi
fi

if [[ ! -x "$venv/bin/python" ]]; then
    "$uv" venv --python 3.11 "$venv"
    sync=true
fi
args=(server.py)
if ! "$serve"; then args+=(--prepare); fi
if ! "$sync"; then
    # Keep the successful imports in the serving interpreter. Only the dependency probe can request a sync.
    status=0
    "$venv/bin/python" -c '
import runpy, sys
try:
    import torch, torchvision, qwen_asr, fastapi, uvicorn, multipart, av, numpy, modelscope
except Exception as exc:
    print(f"ASR dependency check failed: {exc}", file=sys.stderr)
    sys.exit(78)
print("ASR dependencies ready; skipping uv pip install.", flush=True)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
' "${args[@]}" || status=$?
    if (( status != 78 )); then exit "$status"; fi
fi

# The PyPI Linux wheels for this matched pair use CUDA 12.8 and support Ampere.
"$uv" pip install --python "$venv/bin/python" 'torch==2.8.0' 'torchvision==0.23.0' \
    'qwen-asr==0.0.6' fastapi uvicorn python-multipart av numpy modelscope
exec "$venv/bin/python" "${args[@]}"
