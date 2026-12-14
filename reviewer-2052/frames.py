"""Write LIBERO config and verify assets, OpenPI transforms, and EGL rendering."""

import os
import sys
from importlib.util import find_spec
from pathlib import Path

import yaml

model, datasets_dir = Path(sys.argv[1]), sys.argv[2]
spec = find_spec("libero")
if spec is None or not spec.submodule_search_locations:
    raise SystemExit("Install LIBERO in the isolated RLinf training environment.")
lib = Path(next(iter(spec.submodule_search_locations))) / "libero"
assets = (lib / "assets").resolve()
for item in (
    assets / "scenes/libero_tabletop_base_style.xml",
    lib / "bddl_files/libero_goal",
    lib / "init_files/libero_goal",
):
    if not item.exists():
        raise SystemExit(f"Missing LIBERO installation/asset: {item}")
conf = {
    "assets": str(assets),
    "benchmark_root": str(lib),
    "bddl_files": str(lib / "bddl_files"),
    "init_states": str(lib / "init_files"),
    "datasets": datasets_dir,
}
(Path(os.environ["LIBERO_CONFIG_PATH"]) / "config.yaml").write_text(
    yaml.safe_dump(conf)
)

from libero.libero import benchmark, get_libero_path  # noqa: E402
from libero.libero.envs import OffScreenRenderEnv  # noqa: E402
from openpi.shared import download  # noqa: E402
from rlinf.models.embodiment.openpi.transforms.pipeline import build_openpi_transforms  # noqa: E402

inputs, outputs = build_openpi_transforms(
    str(model),
    "pi05_libero",
    {"norm_stats_path": str(model / "physical-intelligence/libero/norm_stats.json")},
)
assert (
    inputs
    and outputs
    and (download.get_cache_dir() / "big_vision/paligemma_tokenizer.model").is_file()
)
suite = benchmark.get_benchmark_dict()["libero_goal"]()
task = suite.get_task(0)
env = OffScreenRenderEnv(
    bddl_file_name=str(
        Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    ),
    camera_heights=224,
    camera_widths=224,
    render_gpu_device_id=0,
)

import numpy as np
from openpi.transforms import compose
from robosuite.utils.transform_utils import quat2axisangle

frames = []
try:
    env.seed(42)
    env.reset()
    for i in [0, 1]:
        o = env.set_init_state(suite.get_task_init_states(0)[i])
        d = {
            "observation/image": o["agentview_image"][::-1, ::-1].copy(),
            "observation/wrist_image": o["robot0_eye_in_hand_image"][::-1, ::-1].copy(),
            "observation/state": np.concatenate(
                [
                    o["robot0_eef_pos"],
                    quat2axisangle(o["robot0_eef_quat"]),
                    o["robot0_gripper_qpos"],
                ]
            ).astype(np.float32),
            "prompt": task.language,
        }
        frames.append(compose(inputs)(d))
finally:
    env.close()
keys = ["base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"]
images = np.array([[f["image"][k] for k in keys] for f in frames])
print(images.shape, images.dtype, frames[0].keys())
assert images.dtype == np.uint8
np.savez(
    "inputs.npz",
    images=(images.astype(np.float32) / 127.5 - 1).transpose(0, 1, 4, 2, 3),
    camera_masks=np.array([[f["image_mask"][k] for k in keys] for f in frames]),
    state=np.stack([f["state"] for f in frames]).astype(np.float32),
    tokens=np.stack([f["tokenized_prompt"] for f in frames]).astype(np.int64),
    token_mask=np.stack([f["tokenized_prompt_mask"] for f in frames]).astype(bool),
)
print("FRAMES OK", task.language)
