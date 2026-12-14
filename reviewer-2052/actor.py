"""Recompute logprobs on the chain the real serving process returned."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from rlinf.models.embodiment.openpi.checkpoint import load_base_safetensors
from rlinf.models.embodiment.openpi.modules.utils import set_torch_compile
from rlinf.models.embodiment.openpi.pi0_config import Pi0Config
from rlinf.models.embodiment.openpi.tasks.rl import Pi0RL, Pi0RLConfig

root, weights = Path(sys.argv[1]), Path(sys.argv[2])
set_torch_compile(False)
if os.environ.get("CAP_GIB"):
    torch.cuda.set_per_process_memory_fraction(
        float(os.environ["CAP_GIB"])
        * 2**30
        / torch.cuda.get_device_properties(0).total_memory
    )
mode = sys.argv[3]
mb = int(sys.argv[4])
dtype = "bfloat16" if mode.startswith("bf") else "float32"
print("profile", mode, mb, torch.__version__, flush=True)
policy = Pi0RL(
    Pi0Config(
        dtype=dtype,
        pytorch_numerics=mode in ("fp32", "bf-pytorch"),
        pi05=True,
        action_horizon=10,
        discrete_state_input=False,
    ),
    num_steps=5,
    action_chunk=5,
    action_env_dim=7,
    rl_cfg=Pi0RLConfig(
        noise_method="flow_sde", noise_level=0.3, train_expert_only=True
    ),
)
load_base_safetensors(policy, weights)
policy.to_bfloat16_for_selected_params(dtype)
policy = policy.eval().to("cuda")
torch.set_float32_matmul_precision("highest")
torch.backends.cudnn.allow_tf32 = False

print(
    "parameter dtypes",
    {
        str(dt): sum(p.numel() for p in policy.parameters() if p.dtype == dt)
        for dt in [torch.float32, torch.bfloat16]
    },
    flush=True,
)
inputs = dict(np.load("inputs.npz"))


def measure(b, count, micro):
    data = np.load("step2.npz")
    indexes = np.arange(count) % b
    raw = inputs
    ix = indexes % 2
    fwd = {
        "chains": data["chains"][indexes],
        "denoise_inds": np.full((count, 5), 2, dtype=np.int64),
        "obs_state": raw["state"][ix],
        "tokenized_prompt": raw["tokens"][ix],
        "tokenized_prompt_mask": raw["token_mask"][ix],
    }
    for i, name in enumerate(("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")):
        fwd[f"obs_image__{name}"] = np.ascontiguousarray(
            raw["images"][ix, i].transpose(0, 2, 3, 1)
        )
        fwd[f"obs_image_mask__{name}"] = raw["camera_masks"][ix, i]
    ref = data["transition_logprobs"][indexes, 2, :5, :7]
    torch.cuda.reset_peak_memory_stats()
    ys = []
    with torch.no_grad():
        for i in range(0, count, micro):
            y = policy.default_forward(
                {k: torch.from_numpy(v[i : i + micro]).cuda() for k, v in fwd.items()},
                compute_values=False,
            )["logprobs"]
            ys.append(y.float().cpu().numpy())
    out = np.concatenate(ys)
    assert out.shape == ref.shape and np.isfinite(out).all()
    d = out - ref
    j = d.sum((1, 2))
    r = np.exp(j)
    result = dict(
        mode=mode,
        b=b,
        count=count,
        micro=micro,
        peak=torch.cuda.max_memory_allocated() / 2**30,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        entry=float(abs(d).max()),
        joint=float(abs(j).max()),
        p50=float(np.median(abs(j))),
        ratio=[float(r.min()), float(r.max())],
        outside=int(((r < 0.8) | (r > 1.2)).sum()),
    )
    print(json.dumps(result), flush=True)
    np.savez(f"{mode}-{count}-{micro}.npz", out=out, ref=ref)


measure(64, 128, mb)
