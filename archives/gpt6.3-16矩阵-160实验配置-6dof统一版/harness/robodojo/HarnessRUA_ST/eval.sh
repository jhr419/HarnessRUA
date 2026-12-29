#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 10 || $1 != RoboDojo || $4 != arx_x5 || $5 != joint ]]; then
    echo "Usage: eval.sh RoboDojo TASK CKPT arx_x5 joint SEED POLICY_GPU ENV_GPU POLICY_ENV EVAL_ENV" >&2
    exit 2
fi
slot="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ROBODOJO_ROOT="${ROBODOJO_ROOT:-$(cd "$slot/../../.." && pwd)}"
lab="$ROBODOJO_ROOT/XPolicyLab"
py="${ROBODOJO_PYTHON:-$ROBODOJO_ROOT/.venv/bin/python}"
if [[ ! -x "$py" ]]; then py="$(command -v python)"; fi
src="$(cd -P "$slot" && cd ../../src && pwd)"
export PYTHONPATH="$ROBODOJO_ROOT:$lab:$src${PYTHONPATH:+:$PYTHONPATH}"
export no_proxy="${no_proxy:-${NO_PROXY:-}},localhost,127.0.0.1"
export NO_PROXY="$no_proxy"
export EVAL_NUM=1 ROBODOJO_MAX_BASH_RETRIES=1 L4_INSPECT_ACTION_TYPE=joint
export ROBODOJO_RUN_ID="${ROBODOJO_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
unset ROBODOJO_ENABLE_METRIC_DEPTH
# A direct XPolicyLab launch also gets the standard Harness evidence writer.
# Only the worker with an assigned bundle starts a policy server and a client.
if [[ -z "${RUA_ROBODOJO_JOB:-}" ]]; then
    level_s=3
    level_t=1
    if [[ "$3" =~ ^S([0-3])_T([0-3])$ ]]; then
        level_s="${BASH_REMATCH[1]}"
        level_t="${BASH_REMATCH[2]}"
    fi
    export CUDA_VISIBLE_DEVICES="$8"
    exec "$py" -m harness_rua.cli --env robodojo --benchmark robodojo --robodojo-tasks "$2" \
        --scaffolding-level "$level_s" --tool-level "$level_t" --seed "$6" \
        --reasoning-effort "${HARNESS_RUA_REASONING_EFFORT:-medium}" \
        --output-dir "${HARNESS_RUA_OUTPUT_DIR:-$lab/eval_result/HarnessRUA_ST/$ROBODOJO_RUN_ID}"
fi
cd "$lab"
port="$(bash utils/get_free_port.sh)"
CUDA_VISIBLE_DEVICES="$7" "$py" setup_policy_server.py --config_path "$slot/deploy.yml" \
    --overrides "bench_name=$1" "task_name=$2" "ckpt_name=$3" "env_cfg_type=$4" \
    "action_type=$5" "seed=$6" "port=$port" "host=localhost" &
pid=$!
cleanup() {
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
bash utils/wait_for_policy_server.sh localhost "$port" "$pid" "Policy server" 120
export CUDA_VISIBLE_DEVICES="$8"
if [[ -e "$ROBODOJO_ROOT/.cuda-native/libcuda.so.1" ]]; then
    export LD_LIBRARY_PATH="$ROBODOJO_ROOT/.cuda-native${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
case "${EVAL_ENV_TYPE:-sim}" in
    debug)
        "$py" utils/debug_env_client.py --bench_name "$1" --task_name "$2" --env_cfg_type "$4" \
            --policy_name HarnessRUA_ST --protocol ws --host localhost --port "$port" \
            --eval_batch false --eval_episode_num 1
        ;;
    sim)
        # Match the official client's cwd and GPU flag. Its early argparse
        # pass interprets --device as an abbreviation of integer --device_id.
        cd "$ROBODOJO_ROOT"
        "$py" -u "$ROBODOJO_ROOT/src/eval_client/main.py" --task_name "$2" --env_cfg_type "$4" \
            --num_envs 1 --enable_cameras --headless \
            --kit_args " --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera" \
            --device_id 0 --policy_name HarnessRUA_ST --host localhost \
            --port "$port" --policy_server_url "ws://localhost:$port" --protocol ws \
            --additional_info "ckpt_name=$3,action_type=$5" --seed "$6"
        ;;
    *) echo "EVAL_ENV_TYPE must be sim or debug" >&2; exit 2 ;;
esac
