"""Sample native RLinf Pi0.5 actions on fixed preprocessed inputs."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from probe_inputs import write_inputs
from rlinf.models.embodiment.openpi import get_model
from rlinf.models.embodiment.openpi.modules.model import Observation

CAMERAS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
repo, out_dir, checkpoint = (Path(a).resolve() for a in sys.argv[1:4])
inputs_path = out_dir / "inputs.npz"
write_inputs(inputs_path)

cfg = OmegaConf.load(repo / "examples/embodiment/config/model/pi0_5.yaml")
cfg.model_path, cfg.num_steps = str(checkpoint.parent), 3
cfg.openpi.update({
    "task": "sft", "action_horizon": 10, "discrete_state_input": False,
    "torch_compile": False, "pytorch_numerics": True,
})
model = get_model(cfg, torch_dtype=torch.float32).eval().to("cuda")
torch.set_float32_matmul_precision("highest")
torch.backends.cudnn.allow_tf32 = False

with np.load(inputs_path, allow_pickle=False) as f:
    vals = {k: torch.from_numpy(f[k]).to("cuda") for k in f.files}


def predict(v):
    obs = Observation(
        images={n: x.permute(0, 2, 3, 1).contiguous() for n, x in zip(CAMERAS, v["images"].unbind(1), strict=True)},
        image_masks=dict(zip(CAMERAS, v["camera_masks"].unbind(1), strict=True)),
        state=v["state"], tokenized_prompt=v["tokens"], tokenized_prompt_mask=v["token_mask"],
    )
    return model.sample_actions(obs, noise=v["noise"], num_steps=3)


with torch.inference_mode():
    singles = torch.cat([predict({k: v[i : i + 1] for k, v in vals.items()}) for i in range(2)]).cpu().numpy()
    batch = predict(vals).cpu().numpy()
    swapped = predict({k: v.flip(0) for k, v in vals.items()}).cpu().numpy()

for arr in (singles, batch, swapped):
    assert arr.shape == (2, 10, 32) and arr.dtype == np.float32 and np.isfinite(arr).all()
np.savez(out_dir / "native-actions.npz", singles=singles, batch=batch, swapped=swapped)
print(json.dumps({
    "synthetic_preprocessed_inputs": True,
    "shape": list(batch.shape),
    "single_vs_batch_max_abs": float(np.max(np.abs(singles - batch))),
    "reorder_max_abs": float(np.max(np.abs(batch - swapped[::-1]))),
}))
