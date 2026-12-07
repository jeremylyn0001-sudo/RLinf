# RLinf #1960: Reproduce LIBERO Goal Omni GRPO

[简体中文](README.zh-CN.md)

Behavior baseline: `bc60fc3777ec1fb3af8bcbb22a4f0f189b8049b3` on upstream RLinf `c554a1a7e8616b5070a3133a5823ea1713d607d9`. This bundle contains the patches, launch scripts, and recorded evidence for the synchronous π0.5 + LIBERO Goal + vLLM-Omni GRPO recipe.

| Dependency | Revision |
|---|---|
| RLinf WTE (#2000) | `abb2a9188bc693c17e4c7f064dd44c4a99b1407a` |
| RLinf Omni rollout worker (#2041) | `48f23a6b12ffccdf53b7f3f268511c0cb7b31cb3` |
| vLLM-Omni (#11466) | `e8e1ab73170aac693c724889405a9b6624d7d22b` |
| `RLinf/RLinf-Pi05-LIBERO-SFT` | `45ccfcc4e28634f1576ebf78cab0fbe2fd82432d` |

[`prepare.sh`](prepare.sh) checks [`patches.sha256`](patches.sha256) before applying `recipe.patch` (`feature`) or the two pinned upstream patches (`#2000` `13419ea8`, `#2041` `a1fe8118`) plus `recipe.patch` (`integration`).

## Verification summary

| Check | Verifies | Hardware | Result |
|---|---|---|---|
| `reproduce.sh config` | Quoted model path, actor/rollout `norm_stats_path`, default 3-GPU and 2-GPU placement | CPU (Hydra-only) | Passed (`CONFIG_OK`) |
| `reproduce.sh cpu` | GRPO grouping/filtering regression and training entry-point CLI resolution | CPU (RLinf env) | 2 passed; `CONFIG_OK` |
| [Two-GPU E2E](e2e/README.md) | Real LIBERO rewards, actor update, WTE version readback, updated-policy rollout | 2 GPUs | Earlier integration run passed ([acceptance.json](e2e/acceptance.json)) |

## CPU configuration and unit checks

Start on Linux with Bash, Git, GNU coreutils, Python 3.12 and `uv`. The config check does not need PyTorch, GPUs or model files. Use fresh output directories and run from `reviewer-1960/`:

```bash
git clone --depth 1 --branch codex/1960-repro-docs https://github.com/jeremylyn0001-sudo/RLinf.git rlinf-1960-review
cd rlinf-1960-review/reviewer-1960
```

```bash
bash prepare.sh integration rlinf-integration
uv venv --python 3.12 .venv-config
uv pip install --python .venv-config/bin/python -r config-requirements.txt
RLINF_PYTHON="$PWD/.venv-config/bin/python" bash reproduce.sh config rlinf-integration config-results
```

For the unit test, use an active RLinf test environment with PyTorch, pytest, Hydra and ImageIO. This command does not install that environment:

```bash
RLINF_PYTHON="$(command -v python)" bash reproduce.sh cpu rlinf-integration cpu-results
```

## GPU serving setup and checks

Use an isolated serving venv. Do not install vLLM 0.34.0 into the native RLinf environment. The 264 versions in [`omni-versions.txt`](omni-versions.txt) resolved in a fresh venv during an installation dry run; a complete fresh serving install was not tested. You need access to GitHub, PyPI and the Hugging Face artifacts.

```bash
bundle=$PWD
uv venv --python 3.12 .venv-omni
export OMNI_PYTHON="$bundle/.venv-omni/bin/python"
uv pip install --python "$OMNI_PYTHON" -r omni-versions.txt && uv pip check --python "$OMNI_PYTHON"
git init -q omni && git -C omni fetch --no-tags --depth 1 https://github.com/vllm-project/vllm-omni.git e8e1ab73170aac693c724889405a9b6624d7d22b && git -C omni switch --detach FETCH_HEAD
export OMNI_SOURCE="$bundle/omni" CHECKPOINT_DIR="$bundle/pi05-libero"
"$bundle/.venv-omni/bin/hf" download RLinf/RLinf-Pi05-LIBERO-SFT --revision 45ccfcc4e28634f1576ebf78cab0fbe2fd82432d   model.safetensors physical-intelligence/libero/norm_stats.json --local-dir "$CHECKPOINT_DIR"
```

- **Optional single-GPU HTTP/replay** (synthetic preprocessed inputs; recorded in [`smoke-result.json`](smoke-result.json)):
  `RLINF_PYTHON="$(command -v python)" SMOKE_GPU=0 bash reproduce.sh gpu rlinf-integration gpu-results`
- **Two-GPU real LIBERO training check**: see [e2e/README.md](e2e/README.md).

## Scope and caveats

- Single-GPU smoke uses synthetic preprocessed observations and does not validate LIBERO observations or runtime normalization.
- Default three-GPU placement (`actor: "0-1"`, `env,rollout: "2"`) and two actor ranks remain **untested** (pending verification).
- The single- and two-GPU results are from the earlier integration run. The streamlined launchers have not been rerun on GPU. The config and CPU regression checks were run on the streamlined recipe; all results are author-side evidence, not GitHub CI or independent reviewer reproduction.
