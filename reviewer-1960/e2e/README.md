# Two-GPU LIBERO Goal End-to-End Check

[简体中文](README.zh-CN.md)

Runs one FSDP actor rank on GPU 0 and LIBERO Goal (EGL) + rollout worker + loopback Omni service on GPU 1 (tested on 2× A800-SXM4-80GB, driver `580.126.09`). Verifies the reward → actor update → WTE sync → updated-policy rollout path, not convergence or throughput.

## Setup

Complete the [source and serving setup](../README.md) (`OMNI_PYTHON`, `OMNI_SOURCE`, `CHECKPOINT_DIR`) and activate a native RLinf training env with LIBERO, OpenPI, MuJoCo, ImageIO, and NVIDIA EGL. Use Linux with two idle NVIDIA GPUs, a working EGL loader, and `curl`. Run from `reviewer-1960/`. The example below overlays a prepared Python 3.12 / PyTorch `2.11.0+cu130` environment; it does not build that environment from scratch. The overlay is installed with `--no-deps` to preserve the base PyTorch because `rlinf-openpi==0.1.1` declares `torch==2.7.1`.

```bash
export RLINF_PYTHON="$(command -v python)" NATIVE_OVERLAY="$PWD/.native-overlay"
test ! -e "$NATIVE_OVERLAY"
uv pip install --python "$RLINF_PYTHON" --target "$NATIVE_OVERLAY" --no-deps --index-url https://pypi.org/simple -r e2e/native-overlay-versions.txt
export PYTHONPATH="$NATIVE_OVERLAY${PYTHONPATH:+:$PYTHONPATH}"
```

Download the pinned tokenizer and LIBERO assets. Use a dedicated native environment: these commands back up and replace its LIBERO asset path.

```bash
bundle=$PWD; hf="$(dirname "$OMNI_PYTHON")/hf"
export RLINF_PYTHON="$(command -v python)" OPENPI_DATA_HOME="$bundle/openpi-cache"
"$hf" download RLinf/openpi_tokenizer big_vision/paligemma_tokenizer.model --revision befaa248e4f82954b625a421658f933dfd1a97a0 --local-dir "$OPENPI_DATA_HOME"
"$hf" download RLinf/LIBERO-assets --repo-type dataset --revision 3ba78404b48e8c70fa4ac9782d5aac8e5b46d55f --local-dir "$bundle/libero-assets"
libero_root=$("$RLINF_PYTHON" -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(next(iter(find_spec("libero").submodule_search_locations))) / "libero")')
[[ -e "$libero_root/assets" || -L "$libero_root/assets" ]] && { test ! -e "$libero_root/assets.before-e2e" && mv -- "$libero_root/assets" "$libero_root/assets.before-e2e"; }
ln -sT -- "$bundle/libero-assets" "$libero_root/assets"
```

## Run

```bash
E2E_PRECHECK_ONLY=1 bash e2e/run.sh rlinf-integration e2e-precheck   # expects DUAL_E2E_PRECHECK_OK
bash e2e/run.sh rlinf-integration e2e-results                         # expects DUAL_E2E_ACCEPTANCE_OK
```

`e2e/run.sh` copies `rlinf-integration` to a scratch tree, injects observation-only hooks (`e2e/instrument.py`), runs 3 rounds (12 envs, group size 4, 100 steps, original reward filter), and validates the causal chain via `e2e/judge.py`.

## Recorded result ([acceptance.json](acceptance.json))

These measurements are from the earlier two-A800 integration run. The precheck also needs both GPUs to render a LIBERO frame.

| Server version | Retained reward group | Actor grad norm | Changed beyond decay | Fixed-probe max abs delta |
|---|---|---:|---:|---:|
| `0` → `1` | `[0, 1, 1, 1]` | 4.5462 | 15,576 | 0.004322 |
| `1` → `2` | `[1, 0, 0, 1]` | 9.1095 | 15,142 | 0.005247 |

Omni loaded 208 tensors per sync, follow-up rollouts echoed the new versions, and same-version repeats agreed exactly. The two-GPU run read back the policy version.

## Three-GPU smoke test

On December 8, 2026, three A800-SXM4-80GB GPUs ran the streamlined recipe at the default placement. GPUs 0–1 hosted one actor rank each. GPU 2 hosted LIBERO and Omni. The smoke workload used 24 training environments, groups of four, a 100-step rollout horizon, a microbatch of four, a global batch of 480, and three rounds. The launcher placed Omni and the EGL precheck on GPU 2 and used the recipe's placement directly. All three rounds recorded nonzero gradients on both actor ranks.

| Policy version | Actor gradient norm | Sampled parameter values changed beyond weight decay | Fixed-input maximum action delta |
|---|---:|---:|---:|
| `0` → `1` | 2.64904 | 15,591 | 0.101621 |
| `1` → `2` | 3.01972 | 15,209 | 0.100672 |

Omni loaded 208 tensors per sync, and LIBERO rollouts reported policy versions `0`, `1`, and `2` at rollout step IDs `1`, `21`, and `41`. The workload validates the placement and the update-to-rollout path at smoke scale.
