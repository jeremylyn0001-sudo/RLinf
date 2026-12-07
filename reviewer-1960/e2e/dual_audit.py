"""Observation-only evidence hooks for the two-GPU RLinf/Omni smoke run."""

import json
import os
import time
import uuid
from pathlib import Path

import numpy as np
import torch
from torch.distributed.tensor import DTensor

from probe_inputs import load_omni_inputs

_local = lambda t: t.to_local() if isinstance(t, DTensor) else t  # noqa: E731


def _event(kind, **data):
    path = Path(os.environ["RLINF_DUAL_AUDIT_DIR"]) / f"{kind}.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time_ns": time.monotonic_ns(), **data}) + "\n")


def get_sample(actor):
    names = {id(p): n for n, p in actor.model.named_parameters()}
    samples = []
    for gi, group in enumerate(actor.optimizer.param_groups):
        decay = 1.0 - float(group["lr"]) * float(group.get("weight_decay", 0.0))
        for pi, p in enumerate(group["params"]):
            if not p.requires_grad or p.grad is None:
                continue
            raw, grad = _local(p).detach().flatten(), _local(p.grad).detach().flatten()
            if raw.numel() == 0:
                continue
            pos = torch.linspace(0, raw.numel() - 1, steps=min(raw.numel(), 4096), device=raw.device, dtype=torch.float64).long()
            key = names.get(id(p), f"optimizer_group{gi}.param{pi}")
            samples.append((key, p, pos, raw.index_select(0, pos).float().cpu(), grad.index_select(0, pos).float().cpu(), decay))
            if len(samples) == 12:
                return samples
    assert samples, "No trainable optimizer parameter with a gradient"
    return samples


def actor_step(_actor, before, grad_norm):
    rows = []
    for name, param, pos, old, grad_sample, decay in before:
        local = _local(param)
        cur = local.detach().flatten().index_select(0, pos).float().cpu()
        diff = (cur - old).abs()
        assert torch.isfinite(diff).all()
        decay_only = (old * decay).to(local.dtype).float()
        from_grad = (grad_sample != 0) & ((cur - decay_only).abs() > 1e-8)
        rows.append(dict(
            tensor=name, tested=diff.numel(), changed=int(torch.count_nonzero(diff)),
            max_abs=float(diff.max()), sampled_grad_max=float(grad_sample.abs().max()),
            changed_beyond_decay=int(torch.count_nonzero(from_grad)),
        ))
    _event(
        "actor", grad_norm=float(grad_norm),
        changed=sum(x["changed"] for x in rows),
        changed_beyond_decay=sum(x["changed_beyond_decay"] for x in rows),
        samples=rows,
    )


def rollout_batch(worker, response):
    actual = str(response["actual_policy_version"])
    assert actual == str(worker.version), (actual, worker.version)
    if getattr(worker, "_dual_audit_version", None) != actual:
        worker._dual_audit_version = actual
        _event("rollout", version=actual, step=response["committed_step_id"], batch_size=len(response["model_actions"]))


def weight_sync(worker):
    root = Path(os.environ["RLINF_DUAL_AUDIT_DIR"])
    version = worker._client.get_weight_version()
    assert version == str(worker.version) and worker._weight_target.loaded_count > 0
    data = load_omni_inputs(root / "probe-inputs.npz", [0])
    results = []
    for _ in range(2):
        reply = worker._client.batch_step({
            "mode": "policy_inference", "request_id": str(uuid.uuid4()),
            "expected_policy_version": version, "num_inference_steps": 5,
            "return_trajectory_latents": False, "batched_response": True,
            "preprocessed_inputs": data,
        })
        actions = np.asarray(reply["model_actions"])
        assert str(reply["actual_policy_version"]) == version and actions.shape == (1, 10, 32) and np.isfinite(actions).all()
        results.append(actions)
    np.save(root / f"probe-{version}.npy", np.stack(results))
    _event("sync", version=version, loaded=worker._weight_target.loaded_count, same_version_delta=float(np.abs(results[0] - results[1]).max()))


def reward_groups(matrix, keep):
    _event("rewards", groups=matrix.detach().cpu().float().tolist(), kept=keep.detach().cpu().tolist())
