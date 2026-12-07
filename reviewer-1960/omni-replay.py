"""Recompute logprobs on the chain returned by the real serving process."""
import json, sys
from pathlib import Path
import numpy as np, torch
from rlinf.models.embodiment.openpi.checkpoint import load_base_safetensors
from rlinf.models.embodiment.openpi.modules.utils import set_torch_compile
from rlinf.models.embodiment.openpi.pi0_config import Pi0Config
from rlinf.models.embodiment.openpi.tasks.rl import Pi0RL, Pi0RLConfig

root, weights = Path(sys.argv[1]), Path(sys.argv[2])
set_torch_compile(False)
policy = Pi0RL(
    Pi0Config(dtype="float32", pytorch_numerics=True, pi05=True, action_horizon=10, discrete_state_input=False),
    num_steps=5, action_chunk=5, action_env_dim=7,
    rl_cfg=Pi0RLConfig(noise_method="flow_sde", noise_level=0.3, train_expert_only=True),
)
load_base_safetensors(policy, weights)
policy = policy.eval().to("cuda")
torch.set_float32_matmul_precision("highest")
torch.backends.cudnn.allow_tf32 = False
with np.load(root / "inputs.npz", allow_pickle=False) as f:
    inputs = {k: torch.from_numpy(f[k]).to("cuda") for k in f.files}
with np.load(root / "omni-trace.npz", allow_pickle=False) as f:
    chains, behavior = torch.from_numpy(f["chains"]).to("cuda"), torch.from_numpy(f["transition_logprobs"][:, 2, :5, :7]).to("cuda")
fwd = {"chains": chains, "denoise_inds": torch.full((2, 5), 2, dtype=torch.long, device="cuda"),
       "obs_state": inputs["state"], "tokenized_prompt": inputs["tokens"], "tokenized_prompt_mask": inputs["token_mask"]}
for i, name in enumerate(("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")):
    fwd[f"obs_image__{name}"], fwd[f"obs_image_mask__{name}"] = inputs["images"][:, i].permute(0, 2, 3, 1).contiguous(), inputs["camera_masks"][:, i]
with torch.inference_mode():
    replay = policy.default_forward(fwd, compute_values=False)["logprobs"]
assert behavior.shape == replay.shape == (2, 5, 7)
delta = replay - behavior
assert torch.isfinite(delta).all()
result = {"scope": "Omni HTTP behavior vs RLinf actor replay; synthetic preprocessed observations, FP32, before update",
          "shape": list(delta.shape), "mean_abs": float(delta.abs().mean()), "max_abs": float(delta.abs().max()),
          "joint_abs_per_sample": delta.sum(dim=(-2, -1)).abs().cpu().tolist()}
(root / "omni-replay.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result))
