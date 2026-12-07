# RLinf #1960：复现 LIBERO Goal Omni GRPO

[English](README.md)

本包包含 π0.5 + LIBERO Goal + vLLM-Omni 同步 GRPO 配方的补丁、启动脚本和验收记录。行为基线为 `bc60fc3777ec1fb3af8bcbb22a4f0f189b8049b3`，对应 RLinf 上游提交 `c554a1a7e8616b5070a3133a5823ea1713d607d9`。

| 依赖 | 固定版本 |
|---|---|
| RLinf WTE（#2000） | `abb2a9188bc693c17e4c7f064dd44c4a99b1407a` |
| RLinf Omni rollout worker（#2041） | `48f23a6b12ffccdf53b7f3f268511c0cb7b31cb3` |
| vLLM-Omni（#11466） | `e8e1ab73170aac693c724889405a9b6624d7d22b` |
| `RLinf/RLinf-Pi05-LIBERO-SFT` | `45ccfcc4e28634f1576ebf78cab0fbe2fd82432d` |

[`prepare.sh`](prepare.sh) 先按 [`patches.sha256`](patches.sha256) 校验补丁。`feature` 模式只应用 `recipe.patch`，`integration` 模式还应用两份上游补丁（#2000 的 `13419ea8` 和 #2041 的 `a1fe8118`）。

## 验证结果

| 检查 | 覆盖内容 | 环境 | 结果 |
|---|---|---|---|
| `reproduce.sh config` | 含空格的模型路径、actor/rollout 归一化路径、默认三卡和双卡卡位 | CPU，仅需 Hydra 环境 | `CONFIG_OK` |
| `reproduce.sh cpu` | GRPO 分组与过滤回归、实际训练入口的配置解析 | CPU，RLinf 测试环境 | 两项通过，入口输出 `CONFIG_OK` |
| [双卡端到端验收](e2e/README.zh-CN.md) | 真实 LIBERO 奖励、actor 更新、WTE 版本读回与新策略采样 | 两张 GPU | 此前集成实验通过，见 [验收结果](e2e/acceptance.json) |

## CPU 配置与回归检查

使用 Linux、Bash、Git、GNU coreutils、Python 3.12 和 `uv`。配置检查无需 PyTorch、GPU 或模型文件。使用新的输出目录，从 `reviewer-1960/` 执行：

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

如需跑单元测试，请先激活装有 PyTorch、pytest、Hydra 和 ImageIO 的 RLinf 测试环境。以下命令不负责安装该环境：

```bash
RLINF_PYTHON="$(command -v python)" bash reproduce.sh cpu rlinf-integration cpu-results
```

## GPU 服务与验证

Omni 服务使用独立环境，不要在 RLinf 原生环境里安装 vLLM 0.34.0。[`omni-versions.txt`](omni-versions.txt) 固定了 264 个包的版本，已在空环境中完成安装预演的依赖解析，但未验证完整的干净安装。以下步骤需要访问 GitHub、PyPI 和 Hugging Face 上的模型与资产。

```bash
bundle=$PWD
uv venv --python 3.12 .venv-omni
export OMNI_PYTHON="$bundle/.venv-omni/bin/python"
uv pip install --python "$OMNI_PYTHON" -r omni-versions.txt && uv pip check --python "$OMNI_PYTHON"
git init -q omni && git -C omni fetch --no-tags --depth 1 https://github.com/vllm-project/vllm-omni.git e8e1ab73170aac693c724889405a9b6624d7d22b && git -C omni switch --detach FETCH_HEAD
export OMNI_SOURCE="$bundle/omni" CHECKPOINT_DIR="$bundle/pi05-libero"
"$bundle/.venv-omni/bin/hf" download RLinf/RLinf-Pi05-LIBERO-SFT --revision 45ccfcc4e28634f1576ebf78cab0fbe2fd82432d   model.safetensors physical-intelligence/libero/norm_stats.json --local-dir "$CHECKPOINT_DIR"
```

- **可选：单卡 HTTP 与 logprob 对拍。** 使用合成的预处理观测，测量见 [`smoke-result.json`](smoke-result.json)。运行 `RLINF_PYTHON="$(command -v python)" SMOKE_GPU=0 bash reproduce.sh gpu rlinf-integration gpu-results`。
- **双卡真实 LIBERO 训练。** 见[双卡运行手册](e2e/README.zh-CN.md)。

## 验证边界

- 单卡检查不验证 LIBERO 观测处理或运行时归一化。
- 默认三卡卡位（`actor: "0-1"`、`env,rollout: "2"`）已经解析，但尚未实测两个 actor rank 的三卡训练。
- 单卡和双卡 GPU 结果来自此前的集成实验，精简后的启动脚本尚未在 GPU 上重跑。在精简配方上做过配置解析和 CPU 回归。这些均为作者侧记录，不是 GitHub CI 或独立复现结果。
