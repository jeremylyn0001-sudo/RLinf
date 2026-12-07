"""Verify the pinned Omni batch API via upstream VllmOmniHTTPClient."""

import json
import sys
from pathlib import Path

import numpy as np

from probe_inputs import load_omni_inputs
from rlinf.workers.rollout.vllm_omni import VllmOmniHTTPClient

root, client = Path(sys.argv[1]), VllmOmniHTTPClient(sys.argv[2], timeout=180.0)
caps = client.get_capabilities()
assert caps["schema_version"] == "rlinf-rollout/v1" and caps["train_trace"]
version = str(caps["weight_version"])
step_noises = np.random.default_rng(11279).standard_normal((5, 2, 10, 32), dtype=np.float32)


def run(step, order, trace=False, expected_version=version):
    data = load_omni_inputs(root / "inputs.npz", order)
    if trace:
        ts = np.linspace(1, 0, 6, dtype=np.float32)
        sigmas = np.zeros((len(order), 5), dtype=np.float32)
        sigmas[:, 2] = 0.3 * np.sqrt(ts[2] / (1 - ts[2]))
        data.update(sigmas=sigmas, step_noises=step_noises[:, order])
    ids, req_id = [f"case-{i}" for i in order], f"pi05-gpu-smoke-{step}"
    res = client.batch_step({
        "mode": "policy_inference", "request_id": req_id, "step_id": step,
        "expected_policy_version": expected_version,
        "num_inference_steps": 5 if trace else 3,
        "return_trajectory_latents": trace, "batched_response": True,
        "item_ids": ids, "preprocessed_inputs": data,
    })
    assert res["request_id"] == req_id and res["committed_step_id"] == step
    assert res["item_ids"] == ids and str(res["actual_policy_version"]) == version
    assert res["status"] == "ok"
    shapes = {"model_actions": (len(order), 10, 32)}
    if trace:
        shapes.update(chains=(len(order), 6, 10, 32), transition_logprobs=(len(order), 5, 10, 32))
    for key, shape in shapes.items():
        arr = np.asarray(res[key])
        assert arr.shape == shape and np.isfinite(arr).all(), (key, arr.shape, shape)
    print("PASSED_HTTP", step, ids, trace, shapes, flush=True)
    return res


def max_delta(a, b):
    return float(np.max(np.abs(a - b)))


single = np.concatenate([run(1, [0])["model_actions"], run(2, [1])["model_actions"]])
batch = run(3, [0, 1])["model_actions"]
reverse = run(4, [1, 0])["model_actions"][::-1]
trace, trace_rev = run(5, [0, 1], True), run(6, [1, 0], True)
try:
    run(7, [0], expected_version="unknown-for-validation")
    raise AssertionError("expected HTTP 409")
except RuntimeError as err:
    assert "HTTP 409" in str(err), err
with np.load(root / "native-actions.npz", allow_pickle=False) as native:
    native_delta = max_delta(native["batch"], batch)
np.savez(root / "omni-trace.npz", **{k: trace[k] for k in ("model_actions", "chains", "transition_logprobs")})
metrics = {
    "server_version": version, "bad_version_status": 409,
    "single_batch_action_max_abs": max_delta(single, batch),
    "reordered_action_max_abs": max_delta(reverse, batch),
    "native_vs_omni_ode_action_max_abs": native_delta,
    "reordered_sde_chain_max_abs": max_delta(trace["chains"], trace_rev["chains"][::-1]),
    "reordered_sde_logprob_max_abs": max_delta(trace["transition_logprobs"], trace_rev["transition_logprobs"][::-1]),
}
(root / "omni-http.json").write_text(json.dumps(metrics, indent=2) + "\n")
print(json.dumps(metrics))
