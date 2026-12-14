# LIBERO Goal π0.5: one-GPU replay check for RLinf #2052

This is an independent reproduction of the [RTX 6000 Ada report](https://github.com/RLinf/RLinf/pull/2052#issuecomment-7543805658), not a replay of the author's exact observations. A800-SXM4 80 GB, native PyTorch 2.11.0+cu130, Omni PyTorch 2.14.0+cu130, vLLM 0.34.0, TF32 override off. RLinf `d4ca2624adec55d125a800bfa2ada357bebb7b98`, Omni `e8e1ab73170aac693c724889405a9b6624d7d22b`. The recipe, `pi0.py` and `tasks/rl.py` match PR head `f771331` by blob ID.

## Results

Two rendered LIBERO Goal frames (task 0, initial states 0 and 1, seed 42), 64 fixed noise trajectories (seeds 1960 and 11279), five denoising steps, one stochastic position per batch, noise level 0.3. Each gap is the maximum absolute difference after summing the selected transition over 5 actions × 7 dimensions. For MB128 we repeated the same 64 rows twice, not 128 independent trajectories.

| SDE index | FP32 max gap, MB64 | Selective BF16 max gap, MB128 | Mean capped weight | Min capped weight |
|---:|---:|---:|---:|---:|
|0|4.59e-6|0.0573|0.9907|0.9443|
|1|5.81e-6|0.0741|0.9874|0.9294|
|2|1.56e-5|0.1182|0.9870|0.9127|
|3|2.40e-5|0.1887|0.9723|0.8671|
|4|4.46e-5|0.4686|0.9226|0.6259|

The unmodified actor's grad-enabled vs no-grad ratio was 1 before any update. The separate importance correction `min(1, exp(sum(actor_old) - sum(rollout)))` still downweighted 22/64 distinct noise rows by more than 10% at index 4. This is not PPO clipping. No reward, optimizer, IPC or convergence claim. The FP32 runbook uses `pytorch_numerics=True`; setting it to False at index 2 also gave a small FP32 gap (1.77e-5 at MB128). Selective BF16 uses the recipe's False setting. The batch-size comparison is not a pure dtype ablation.

At index 2 in fresh no-grad processes, peak PyTorch allocated memory was 32.78 GiB (FP32 MB64), 53.03 GiB (FP32 MB128) and 26.91 GiB (selective BF16 MB128). A 48 GiB allocator cap reproduced OOM at 40.51 GiB allocated, requesting 7.56 GiB. This is not a physical 48 GB card or a training memory estimate.

## Reproduce

Use the [environment and checkpoint guide](https://github.com/jeremylyn0001-sudo/RLinf/tree/0566e04feb772040632f6a30accea203bdc5ab15/reviewer-1960) and its [LIBERO assets and native dependencies](https://github.com/jeremylyn0001-sudo/RLinf/tree/0566e04feb772040632f6a30accea203bdc5ab15/reviewer-1960/e2e). Only one GPU is needed for these diagnostics. Use separate absolute paths for `RLINF_PYTHON`, `OMNI_PYTHON`, `RLINF_SOURCE` (d4ca262), `OMNI_SOURCE` (e8e1ab7), `CHECKPOINT_DIR` (RLinf-Pi05-LIBERO-SFT), `NATIVE_OVERLAY` and `OPENPI_DATA_HOME` (contains big_vision/paligemma_tokenizer.model). Use a fresh output directory. The scripts are cleaned-up versions of the probes, not a new training entry point.

```bash
# Start inside this directory. Keep the same shell for the remaining commands.
KIT=$PWD; work=$(mktemp -d); cd "$work"; echo "$work"
export CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl JAX_PLATFORMS=cpu LIBERO_CONFIG_PATH=$work/config
mkdir "$LIBERO_CONFIG_PATH"
export PYTHONPATH="$NATIVE_OVERLAY:$RLINF_SOURCE"
"$RLINF_PYTHON" "$KIT/frames.py" "$CHECKPOINT_DIR" "$work"
PYTHONPATH="$OMNI_SOURCE" "$OMNI_PYTHON" -m vllm_omni.entrypoints.cli.main serve "$CHECKPOINT_DIR" --omni --host 127.0.0.1 --port 18153 --deploy-config "$KIT/deploy.yaml" >server.log 2>&1 &
server=$!
# Wait for application startup in server.log, then run:
PYTHONPATH="$OMNI_SOURCE" "$OMNI_PYTHON" "$KIT/steps.py" . http://127.0.0.1:18153
kill -TERM "$server"; wait "$server" || true
# Wait for the GPU to be free before measuring each actor profile.
weights="$CHECKPOINT_DIR/model.safetensors"
for mode in fp32 bf; do
  "$RLINF_PYTHON" "$KIT/replay_steps.py" . "$weights" "$mode" 64
done
"$RLINF_PYTHON" "$KIT/traincheck.py" . "$weights" bf 128
for profile in fp32:64 bf:128 fp32:128; do
  "$RLINF_PYTHON" "$KIT/actor.py" . "$weights" "${profile%:*}" "${profile#*:}"
done
# Optional negative control on an 80 GB GPU; expected to raise CUDA OOM:
CAP_GIB=48 "$RLINF_PYTHON" "$KIT/actor.py" . "$weights" fp32 128
```

`outside` in the no-grad diagnostics counts raw actor/rollout ratios outside [0.8, 1.2], not PPO clipping. `traincheck.py` prints counts over the duplicated 128 rows; divide by two for the 64 distinct noise rows. Hardware, observation and kernel differences can change these numbers.
