#!/usr/bin/env bash
set -euo pipefail
bundle=$(cd -- "$(dirname -- "$0")" && pwd)
usage="Usage: bash reproduce.sh config|cpu|gpu RLinf_DIR NEW_OUTPUT_DIR"
[[ ${1:-} = --help ]] && { echo "$usage"; exit 0; }
mode="${1:?$usage}"
repo=$(cd -- "${2:?RLinf directory is required}" && pwd)
out="${3:?new output directory is required}"
mkdir -- "$out"; out=$(cd -- "$out" && pwd)
python="${RLINF_PYTHON:-python}"
cd "$repo"
export EMBODIED_PATH="$repo/examples/embodiment" PYTHONPATH="$repo:$bundle${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
config=libero_goal_grpo_openpi_pi05_vllm_omni

case "$mode" in
  config|cpu)
    export CUDA_VISIBLE_DEVICES=''
    model="$out/example checkpoint"
    if [[ "$mode" = cpu ]]; then
      "$python" -m pytest -p no:cacheprovider -q tests/unit_tests/test_fsdp.py -k libero_goal_omni_grpo | tee "$out/cpu.log"
      entry=("$EMBODIED_PATH/train_embodied_agent.py")
    else
      entry=(-c "import hydra; hydra.main(version_base='1.1', config_path=None)(lambda _: None)()")
    fi
    cli=("${entry[@]}" --config-path "$EMBODIED_PATH/config" --config-name "$config" --cfg job --resolve "actor.model.model_path=\"$model\"")
    "$python" "${cli[@]}" > "$out/resolved.yaml"
    [[ "$mode" = config ]] && "$python" "${cli[@]}" 'cluster.component_placement={actor:"0",env\,rollout:"1"}' > "$out/resolved-dual.yaml"
    "$python" - "$out" "$model" <<'PY'
import sys
from pathlib import Path
import yaml

out, path = Path(sys.argv[1]), sys.argv[2]
for name, actor, rollout in (("resolved.yaml", "0-1", "2"), ("resolved-dual.yaml", "0", "1")):
    f = out / name
    if not f.exists():
        continue
    cfg = yaml.safe_load(f.read_text())
    m = cfg["actor"]["model"]
    assert m["model_path"] == path and m["openpi_data"]["norm_stats_path"] == path + "/physical-intelligence/libero/norm_stats.json"
    assert cfg["rollout"]["model"] == m and cfg["rollout"]["rollout_backend"] == "vllm_omni"
    assert cfg["cluster"]["component_placement"] == {"actor": actor, "env,rollout": rollout}
    assert cfg["weight_syncer"]["type"] == "bucket"
    print("CONFIG_OK", name)
PY
    ;;
  gpu)
    serving="${OMNI_PYTHON:?set OMNI_PYTHON to the serving environment python}"
    omni=$(cd -- "${OMNI_SOURCE:?set OMNI_SOURCE to the pinned Omni checkout}" && pwd)
    model=$(cd -- "${CHECKPOINT_DIR:?set CHECKPOINT_DIR to the pinned HF snapshot}" && pwd)
    test -f "$model/model.safetensors"
    test "$(git -C "$omni" rev-parse HEAD 2>/dev/null || cat "$omni/.upstream-pin")" = e8e1ab73170aac693c724889405a9b6624d7d22b
    export CUDA_VISIBLE_DEVICES="${SMOKE_GPU:-0}" NO_PROXY=127.0.0.1,localhost VLLM_OMNI_PI05_COMPILE=0 OMP_NUM_THREADS=4
    [[ "$CUDA_VISIBLE_DEVICES" != *,* ]]
    port="${SMOKE_PORT:-8100}"
    "$python" -c "import socket, sys; s=socket.socket(); s.bind(('127.0.0.1', int(sys.argv[1]))); s.close()" "$port"
    "$python" -c "import torch; assert torch.cuda.device_count()==1; print(torch.__version__, torch.cuda.get_device_name(0))" | tee "$out/native-env.log"
    PYTHONPATH="$omni" "$serving" -c "import torch, vllm; from vllm_omni.diffusion.models.pi.pi05.modeling_pi05 import Pi05ForActionPrediction; assert torch.__version__.split('+')[0]=='2.14.0' and vllm.__version__=='0.34.0' and torch.cuda.device_count()==1; print('SERVING_IMPORT_OK', torch.__version__, vllm.__version__, Pi05ForActionPrediction.__name__)" | tee "$out/serving-env.log"
    mkdir "$out/gpu"
    sed 's/: 50$/: 10/; s/num_inference_steps: 10/num_inference_steps: 5/' "$omni/vllm_omni/deploy/pi05.yaml" > "$out/deploy.yaml"
    timeout 240 "$python" "$bundle/sample-native.py" "$repo" "$out/gpu" "$model/model.safetensors" | tee "$out/native.log"
    export XDG_CACHE_HOME="$out/cache" VLLM_CACHE_ROOT="$out/cache/vllm"
    start=$(date +%s)
    PYTHONPATH="$omni" "$serving" -m vllm_omni.entrypoints.cli.main serve "$model"       --omni --host 127.0.0.1 --port "$port" --deploy-config "$out/deploy.yaml" > "$out/server.log" 2>&1 &
    server=$!
    stop() { kill -TERM "$server" 2>/dev/null || return 0; for ((i=0; i<45; i++)); do kill -0 "$server" 2>/dev/null || break; sleep 1; done; ! kill -0 "$server" 2>/dev/null; wait "$server" || :; }
    trap stop EXIT
    root="http://127.0.0.1:$port"
    until curl --noproxy '*' -fs --max-time 3 "$root/v1/rl/capabilities" > "$out/capabilities.json"; do
      if ! kill -0 "$server" 2>/dev/null || (( $(date +%s) - start >= 300 )); then tail -40 "$out/server.log" >&2; exit 1; fi
      sleep 3
    done
    timeout 420 "$python" "$bundle/omni-http.py" "$out/gpu" "$root" | tee "$out/http.log"
    stop; trap - EXIT
    timeout 280 "$python" "$bundle/omni-replay.py" "$out/gpu" "$model/model.safetensors" | tee "$out/replay.log"
    echo REPLAY_COMPLETE
    ;;
  *) echo "Unknown mode: $mode" >&2; exit 2 ;;
esac
