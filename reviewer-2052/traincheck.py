"""Recompute logprobs on the chain the real serving process returned."""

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
    data = np.load(f"step{idx}.npz")
    indexes = np.arange(count) % b
    raw = inputs
    ix = indexes % 2
    fwd = {
        "chains": data["chains"][indexes],
        "denoise_inds": np.full((count, 5), idx, dtype=np.int64),
        "obs_state": raw["state"][ix],
        "tokenized_prompt": raw["tokens"][ix],
        "tokenized_prompt_mask": raw["token_mask"][ix],
    }
    for i, name in enumerate(("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")):
        fwd[f"obs_image__{name}"] = np.ascontiguousarray(
            raw["images"][ix, i].transpose(0, 2, 3, 1)
        )
        fwd[f"obs_image_mask__{name}"] = raw["camera_masks"][ix, i]
    ref = data["transition_logprobs"][indexes, idx, :5, :7]
    batch = {k: torch.from_numpy(v).cuda() for k, v in fwd.items()}
    ref = torch.tensor(ref, device="cuda")
    policy.train()
    with torch.no_grad():
        old = policy.default_forward(batch, compute_values=False)["logprobs"]
    new = policy.default_forward(batch, compute_values=False)["logprobs"]
    r = (new.detach() - old).sum((1, 2)).exp()
    d = (old - ref).sum((1, 2))
    w = (old.sum((1, 2)) - ref.sum((1, 2))).exp().clamp(max=1)
    assert torch.isfinite(w).all() and torch.isfinite(r).all()
    print(
        "step",
        idx,
        "PPO min max",
        r.min().item(),
        r.max().item(),
        "gap",
        d.abs().max().item(),
        "IS mean min",
        w.mean().item(),
        w.min().item(),
        "down10%",
        int((w < 0.9).sum()),
        "down20%",
        int((w < 0.8).sum()),
        flush=True,
    )
    np.savez(f"train{idx}.npz", w=w.cpu().numpy(), d=d.cpu().numpy(), r=r.cpu().numpy())


for idx in [4, 3, 2, 1, 0]:
    measure(64, 128, 128)
