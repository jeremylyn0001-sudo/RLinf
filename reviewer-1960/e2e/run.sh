#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
src=$(cd -- "${1:?usage: bash e2e/run.sh RLinf_INTEGRATION_DIR NEW_OUTPUT_DIR}" && pwd)
out="${2:?output directory is required}"
py="${RLINF_PYTHON:?set the RLinf training environment python}"
omni_py="${OMNI_PYTHON:?set the isolated Omni environment python}"
omni=$(cd -- "${OMNI_SOURCE:?set the pinned Omni checkout directory}" && pwd)
model=$(cd -- "${CHECKPOINT_DIR:?set the pinned checkpoint directory}" && pwd)
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:?set to the OpenPI cache containing big_vision/paligemma_tokenizer.model}"

test "$(git -C "$src" rev-parse HEAD)" = c554a1a7e8616b5070a3133a5823ea1713d607d9
git -C "$src" apply --reverse --check "$here/../recipe.patch"
test -r "$src/rlinf/workers/rollout/wte_http_client.py" -a -r "$src/rlinf/workers/rollout/vllm_omni/vllm_omni_rollout_worker.py"
test "$(git -C "$omni" rev-parse HEAD 2>/dev/null || cat "$omni/.upstream-pin")" = e8e1ab73170aac693c724889405a9b6624d7d22b
[[ $(nvidia-smi -L | wc -l) = 2 ]] || { echo "Expected exactly two visible NVIDIA GPUs" >&2; exit 2; }
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]] || { echo "GPUs are already in use" >&2; exit 2; }
[[ ! -v CUDA_VISIBLE_DEVICES || "$CUDA_VISIBLE_DEVICES" = 0,1 ]] || { echo "Use both local GPUs (unset or 0,1)" >&2; exit 2; }
test -r "$model/model.safetensors" -a -f "$model/physical-intelligence/libero/norm_stats.json" -a -f "$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model"

mkdir -- "$out"; out=$(cd -- "$out" && pwd)
[[ "$out/" != "$src/"* ]] || { echo "Output must be outside the source checkout" >&2; exit 2; }
repo="$out/source"; mkdir "$repo"
(cd "$src" && tar --exclude='./.venv*' --exclude='./.git' --exclude='./logs' -cf - .) | (cd "$repo" && tar -xf -)
"$py" "$here/instrument.py" "$repo"

export PYTHONPATH="$repo:$here:$here/..${PYTHONPATH:+:$PYTHONPATH}" RLINF_DUAL_AUDIT_DIR="$out"
export RAY_TMPDIR="$(mktemp -d /tmp/r96.XXXXXX)" EMBODIED_PATH="$repo/examples/embodiment" REPO_PATH="$repo" ROBOT_PLATFORM=LIBERO
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export NO_PROXY=127.0.0.1,localhost MUJOCO_GL=egl PYOPENGL_PLATFORM=egl CUDA_VISIBLE_DEVICES=0,1 JAX_PLATFORMS=cpu TOKENIZERS_PARALLELISM=false
export LIBERO_CONFIG_PATH="$out/libero-config"
unset RAY_ADDRESS
mkdir -- "$LIBERO_CONFIG_PATH" "$out/libero-datasets"
"$py" "$here/../probe_inputs.py" "$out/probe-inputs.npz"
"$py" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",8100)); s.close()'
"$py" "$here/assets-preflight.py" "$model" "$out/libero-datasets" > "$out/assets.log" 2>&1

cd "$repo"
args=(--config-name libero_goal_grpo_openpi_pi05_vllm_omni
  'cluster.component_placement={actor:"0",env\,rollout:"1"}'
  "actor.model.model_path=\"$model\"" "runner.logger.log_path=\"$out/results\""
  runner.max_steps=3 runner.save_interval=-1 runner.val_check_interval=-1 runner.logger.logger_backends=null
  algorithm.group_size=4 +algorithm.log_group_success_metrics=true
  env.train.total_num_envs=12 env.train.rollout_epoch=1 env.train.max_episode_steps=100 env.train.max_steps_per_rollout_epoch=100
  env.train.video_cfg.save_video=false env.eval.total_num_envs=4
  actor.micro_batch_size=4 actor.global_batch_size=240 actor.model.openpi.torch_compile=false)
entry="$EMBODIED_PATH/train_embodied_agent.py"
"$py" "$entry" "${args[@]}" --cfg job --resolve > "$out/resolved.yaml"
[[ "${E2E_PRECHECK_ONLY:-0}" = 1 ]] && { echo DUAL_E2E_PRECHECK_OK; exit 0; }

sed 's/: 50$/: 10/; s/num_inference_steps: 10/num_inference_steps: 5/' "$omni/vllm_omni/deploy/pi05.yaml" > "$out/deploy.yaml"
CUDA_VISIBLE_DEVICES=1 PYTHONPATH="$omni" OMP_NUM_THREADS=4 VLLM_OMNI_PI05_COMPILE=0 VLLM_ALLOW_INSECURE_SERIALIZATION=1   VLLM_SERVER_DEV_MODE=0 XDG_CACHE_HOME="$out/cache" VLLM_CACHE_ROOT="$out/vllm-cache"   "$omni_py" -m vllm_omni.entrypoints.cli.main serve "$model" --omni --host 127.0.0.1 --port 8100   --deploy-config "$out/deploy.yaml" --weight-transfer-config '{"backend":"ipc"}' > "$out/server.log" 2>&1 &
server=$!
stop() { kill -TERM "$server" 2>/dev/null || return 0; for ((i=0; i<20; i++)); do kill -0 "$server" 2>/dev/null || { wait "$server" || :; return; }; sleep 1; done; echo "Omni process $server still running" >&2; }
trap stop EXIT
start=$(date +%s)
until curl --noproxy '*' -fs --max-time 3 http://127.0.0.1:8100/v1/rl/capabilities > "$out/capabilities.json"; do
  if ! kill -0 "$server" 2>/dev/null || (( $(date +%s) - start >= 300 )); then tail -40 "$out/server.log" >&2; exit 1; fi
  sleep 3
done
"$py" -c "import json, sys; c=json.load(open(sys.argv[1])); assert c['train_trace'] and c['weight_reload'] and c['weight_version']=='0', c" "$out/capabilities.json"
timeout --kill-after=30 1000 "$py" -u "$entry" "${args[@]}" 2>&1 | tee "$out/train.log"
"$py" "$here/judge.py" "$out"
