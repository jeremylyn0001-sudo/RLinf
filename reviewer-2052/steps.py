"""Verify the pinned Omni batch API using the already generated fixed inputs."""

import json
import sys
from pathlib import Path
from urllib.request import Request, urlopen

import msgpack
import numpy as np

root, url = Path(sys.argv[1]), sys.argv[2].rstrip("/")
with np.load(root / "inputs.npz", allow_pickle=False) as file:
    inputs = {k: np.ascontiguousarray(v[np.arange(64) % 2]) for k, v in file.items()}
    inputs["noise"] = np.random.default_rng(1960).standard_normal(
        (64, 10, 32), dtype=np.float32
    )
with urlopen(url + "/v1/rl/capabilities", timeout=10) as response:
    caps = json.load(response)
assert caps["schema_version"] == "rlinf-rollout/v1" and caps["train_trace"]
version = str(caps["weight_version"])
step_noises = np.random.default_rng(11279).standard_normal(
    (5, 64, 10, 32), dtype=np.float32
)


def pack(value):
    if not isinstance(value, np.ndarray):
        raise TypeError(type(value))
    return {
        "__tensor__": True,
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "data": value.tobytes(),
    }


def unpack(value):
    if value.get("__tensor__"):
        return (
            np.frombuffer(value["data"], dtype=np.dtype(value["dtype"]))
            .reshape(value["shape"])
            .copy()
        )
    return value


def run(step, order, trace=False, requested_version=version):
    order = np.asarray(order)
    data = {
        "images": list(inputs["images"][order].transpose(1, 0, 2, 3, 4)),
        "image_masks": list(inputs["camera_masks"][order].T),
        "lang_tokens": inputs["tokens"][order],
        "lang_masks": inputs["token_mask"][order],
        "noise": inputs["noise"][order],
    }
    if trace:
        # Match the RLinf worker's single stochastic denoise step (one index per batch).
        ts = np.linspace(1, 0, 6, dtype=np.float32)
        sigmas = np.zeros((len(order), 5), dtype=np.float32)
        sigmas[:, idx] = 0.3 * np.sqrt(ts[idx] / (1 - ts[max(idx, 1)]))
        data.update(sigmas=sigmas, step_noises=step_noises[:, order])
    ids = [f"case-{i}" for i in order]
    request_id = f"pi05-gpu-smoke-{step}"
    body = {
        "mode": "policy_inference",
        "request_id": request_id,
        "step_id": step,
        "expected_policy_version": requested_version,
        "num_inference_steps": 5 if trace else 3,
        "return_trajectory_latents": trace,
        "batched_response": True,
        "item_ids": ids,
        "preprocessed_inputs": data,
    }
    req = Request(
        url + "/v1/realtime/batch_step",
        data=msgpack.packb(body, default=pack, use_bin_type=True),
        headers={
            "Content-Type": "application/msgpack",
            "Accept": "application/msgpack",
        },
    )
    with urlopen(req, timeout=180) as resp:
        result = msgpack.unpackb(resp.read(), raw=False, object_hook=unpack)
    assert result["request_id"] == request_id and result["committed_step_id"] == step
    assert result["item_ids"] == ids and str(result["actual_policy_version"]) == version
    assert result["status"] == "ok"
    shapes = {"model_actions": (len(order), 10, 32)}
    if trace:
        shapes.update(
            chains=(len(order), 6, 10, 32), transition_logprobs=(len(order), 5, 10, 32)
        )
    for key, shape in shapes.items():
        value = np.asarray(result[key])
        assert value.shape == shape and np.isfinite(value).all(), (
            key,
            value.shape,
            shape,
        )

    return result


for idx in [0, 1, 2, 3, 4]:
    r = run(idx + 1, list(range(64)), True)
    np.savez(
        f"step{idx}.npz",
        **{k: r[k] for k in ("model_actions", "chains", "transition_logprobs")},
    )
    print("Saved", idx)
