#!/usr/bin/env bash
set -eo pipefail
umask 077
source "$HOME/.local/state/rua-robodojo/rua-session.sh" >/dev/null 2>&1
export EVAL_ENV_TYPE=sim CODEX_HOME="$HOME/HarnessRUA/.auth/codex" CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1
unset OPENAI_API_KEY OPENAI_BASE_URL ROBODOJO_ENABLE_METRIC_DEPTH ROBODOJO_RUN_ID RUA_ROBODOJO_JOB
set -u
cd "$HOME/HarnessRUA-v05"
base="$PWD/outputs/robodojo_main_gpt63"
out="$PWD/outputs/robodojo_main_gpt63_locate3d"
test -s "$CODEX_HOME/auth.json"
test "$(realpath "$ROBODOJO_ROOT/XPolicyLab/policy/HarnessRUA_ST")" = "$PWD/harness/robodojo/HarnessRUA_ST"
test "$("$ROBODOJO_PYTHON" -c 'import os,harness_rua;print(os.path.realpath(harness_rua.__file__))')" = "$PWD/harness/src/harness_rua/__init__.py"
shard=shard_"$1"
stage="$2"
case "$shard" in
shard_a) tasks=stack_bowls,push_T,pack_objects_into_box,insert_tubes,plug_in_charger ;;
shard_b) tasks=hang_mugs,stack_blocks,deposit_coin,insert_key,build_tower ;;
*) exit 2 ;;
esac
retry=()
case "$stage" in
phase2a) levels=1,2,3 ;;
phase2b) levels=0 ;;
phase2a_retry) levels=1,2,3; retry=(--retry-crashes) ;;
phase2b_retry) levels=0; retry=(--retry-crashes) ;;
*) exit 2 ;;
esac
stamp=$(date -u +%Y%m%dT%H%M%SZ)
log="$out/logs/${stage}_${shard}_$stamp"
exec >> "$log.log" 2>&1
gpu_pid=
finish() {
  rc=$?
  if [[ -n "$gpu_pid" ]]; then kill "$gpu_pid" 2>/dev/null || true; fi
  date -u +%FT%TZ > "$log.end.utc"
  echo "$(date -u +%FT%TZ) exit=$rc"
  echo "$rc" > "$log.exit"
}
trap finish EXIT
date -u +%FT%TZ > "$log.start.utc"
echo "$stamp $shard $stage"
(cd "$out" && sha256sum --quiet -c FROZEN_MANIFEST.sha256 && sha256sum --quiet -c qa/ops.sha256)
(cd harness && sha256sum --quiet -c "$out/qa/5090.sha256" && sha256sum --quiet -c "$out/qa/support.sha256")
(cd "$ROBODOJO_ROOT" && sha256sum --quiet -c "$out/qa/native.sha256")
(cd "$base" && sha256sum --quiet -c "$out/qa/rgb_reference.sha256")
if [[ "$stage" == phase2b* ]]; then
  (cd "$out/stage2a_summary" && sha256sum --quiet -c SNAPSHOT.sha256)
fi
if [[ "$stage" == *_retry ]]; then
  mkdir "$out/qa/${stage}_${shard}.once"
fi
nvidia-smi -i 0 --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -l 2 > "$log.gpu.csv" &
gpu_pid=$!
"$ROBODOJO_PYTHON" -u harness/scripts/run_st_matrix.py --env robodojo --benchmark robodojo --geometry-tool triangulate --seed 0 --episodes-per-task 1 --num-workers 1 --llm-timeout-s 180 --llm-backend codex-cli --model gpt-6.3-astra --reasoning-effort medium --resume --robodojo-tasks "$tasks" --output-dir "$out/$shard" --s-levels 0,1,2,3 --t-levels "$levels" "${retry[@]}"

