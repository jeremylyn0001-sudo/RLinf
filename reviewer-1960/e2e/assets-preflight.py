"""Write LIBERO config and verify assets, OpenPI transforms, and EGL rendering."""

from importlib.util import find_spec
import os
from pathlib import Path
import sys
import yaml

model, datasets_dir = Path(sys.argv[1]), sys.argv[2]
spec = find_spec("libero")
if spec is None or not spec.submodule_search_locations:
    raise SystemExit("Install LIBERO in the isolated RLinf training environment.")
lib = Path(next(iter(spec.submodule_search_locations))) / "libero"
assets = (lib / "assets").resolve()
for item in (assets / "scenes/libero_tabletop_base_style.xml", lib / "bddl_files/libero_goal", lib / "init_files/libero_goal"):
    if not item.exists():
        raise SystemExit(f"Missing LIBERO installation/asset: {item}")
conf = {"assets": str(assets), "benchmark_root": str(lib), "bddl_files": str(lib / "bddl_files"), "init_states": str(lib / "init_files"), "datasets": datasets_dir}
(Path(os.environ["LIBERO_CONFIG_PATH"]) / "config.yaml").write_text(yaml.safe_dump(conf))

from libero.libero import benchmark, get_libero_path  # noqa: E402
from libero.libero.envs import OffScreenRenderEnv  # noqa: E402
from openpi.shared import download  # noqa: E402
from rlinf.models.embodiment.openpi.transforms.pipeline import build_openpi_transforms  # noqa: E402

inputs, outputs = build_openpi_transforms(str(model), "pi05_libero", {"norm_stats_path": str(model / "physical-intelligence/libero/norm_stats.json")})
assert inputs and outputs and (download.get_cache_dir() / "big_vision/paligemma_tokenizer.model").is_file()
suite = benchmark.get_benchmark_dict()["libero_goal"]()
task = suite.get_task(0)
env = OffScreenRenderEnv(bddl_file_name=str(Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file), camera_heights=128, camera_widths=128, render_gpu_device_id=1)
try:
    env.seed(42); env.reset()
    assert env.set_init_state(suite.get_task_init_states(0)[0])["agentview_image"].shape == (128, 128, 3)
finally:
    env.close()
print("LIBERO_EGL_AND_NORM_OK", suite.n_tasks)
