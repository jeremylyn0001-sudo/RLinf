# LIBERO Goal 双卡端到端检查

[English](README.md)

GPU 0 运行一个 FSDP actor rank，GPU 1 运行 LIBERO Goal（EGL）、rollout worker 和仅监听回环地址的 Omni 服务。此前在两张 A800-SXM4-80GB、驱动 `580.126.09` 上运行。本检查验证「环境奖励 → actor 更新 → WTE 同步 → 新策略采样」，不评估收敛或吞吐。

## 准备环境

先完成[源代码与服务环境准备](../README.zh-CN.md)，并设置 `OMNI_PYTHON`、`OMNI_SOURCE` 和 `CHECKPOINT_DIR`。激活包含 LIBERO、OpenPI、MuJoCo 和 ImageIO 的 RLinf 原生环境。需要 Linux、两张空闲的 NVIDIA GPU、可用的 EGL 加载器和 `curl`。以下命令从 `reviewer-1960/` 执行，只给已有的 Python 3.12 / PyTorch `2.11.0+cu130` 环境补装依赖，不会从零创建基础环境。`rlinf-openpi==0.1.1` 声明依赖 `torch==2.7.1`，所以此处用 `--no-deps` 保留基础环境的 PyTorch。

```bash
export RLINF_PYTHON="$(command -v python)" NATIVE_OVERLAY="$PWD/.native-overlay"
test ! -e "$NATIVE_OVERLAY"
uv pip install --python "$RLINF_PYTHON" --target "$NATIVE_OVERLAY" --no-deps --index-url https://pypi.org/simple -r e2e/native-overlay-versions.txt
export PYTHONPATH="$NATIVE_OVERLAY${PYTHONPATH:+:$PYTHONPATH}"
```

下载固定版本的 tokenizer 和 LIBERO 资产。请使用独立的原生环境：以下命令会备份并替换该环境的 LIBERO 资产路径。

```bash
bundle=$PWD; hf="$(dirname "$OMNI_PYTHON")/hf"
export RLINF_PYTHON="$(command -v python)" OPENPI_DATA_HOME="$bundle/openpi-cache"
"$hf" download RLinf/openpi_tokenizer big_vision/paligemma_tokenizer.model --revision befaa248e4f82954b625a421658f933dfd1a97a0 --local-dir "$OPENPI_DATA_HOME"
"$hf" download RLinf/LIBERO-assets --repo-type dataset --revision 3ba78404b48e8c70fa4ac9782d5aac8e5b46d55f --local-dir "$bundle/libero-assets"
libero_root=$("$RLINF_PYTHON" -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(next(iter(find_spec("libero").submodule_search_locations))) / "libero")')
[[ -e "$libero_root/assets" || -L "$libero_root/assets" ]] && { test ! -e "$libero_root/assets.before-e2e" && mv -- "$libero_root/assets" "$libero_root/assets.before-e2e"; }
ln -sT -- "$bundle/libero-assets" "$libero_root/assets"
```

## 执行检查

```bash
E2E_PRECHECK_ONLY=1 bash e2e/run.sh rlinf-integration e2e-precheck   # expects DUAL_E2E_PRECHECK_OK
bash e2e/run.sh rlinf-integration e2e-results                         # expects DUAL_E2E_ACCEPTANCE_OK
```

`e2e/run.sh` 会把 `rlinf-integration` 复制到临时源码目录，通过 `e2e/instrument.py` 加入只记录观测值的检查点，再跑三轮训练：12 个环境、每组四条轨迹、100 步上限、沿用原奖励过滤。`e2e/judge.py` 根据日志检查更新与后续 rollout 的因果链路。

## 已记录结果（[acceptance.json](acceptance.json)）

以下数据来自此前的双 A800 集成实验。精简后的启动脚本尚未在 GPU 上重跑。预检查也需要两张卡，因为它会渲染一帧 LIBERO 画面。

| 服务策略版本 | 保留的奖励组 | Actor 梯度范数 | 超出纯权重衰减的变化数 | 固定输入最大动作差 |
|---|---|---:|---:|---:|
| `0` → `1` | `[0, 1, 1, 1]` | 4.5462 | 15,576 | 0.004322 |
| `1` → `2` | `[1, 0, 0, 1]` | 9.1095 | 15,142 | 0.005247 |

Omni 每次同步加载 208 个张量，后续 rollout 回报了新策略版本，固定输入在同版本下的重复输出完全一致。这里未读回服务端张量；结果只覆盖双卡配置，不覆盖默认三卡和两个 actor rank。
