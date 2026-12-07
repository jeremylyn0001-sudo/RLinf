"""Verify the causal reward -> actor update -> weight sync -> rollout chain."""

import json
import math
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
read = lambda k: [json.loads(line) for line in (root / f"{k}.jsonl").read_text().splitlines()] if (root / f"{k}.jsonl").is_file() else []  # noqa: E731
sync, batches, updates, rewards = (read(k) for k in ("sync", "rollout", "actor", "rewards"))
by_version = {row["version"]: row for row in batches}
evidence = []

for before, after in zip(sync, sync[1:]):
    v0, v1 = before["version"], after["version"]
    b0, b1 = by_version.get(v0), by_version.get(v1)
    if b0 is None or b1 is None:
        continue
    assert before["time_ns"] < b0["time_ns"] < after["time_ns"] < b1["time_ns"]
    reward = next(
        (r for r in rewards if b0["time_ns"] < r["time_ns"] < after["time_ns"]
         and any(k and 0 in g and 1 in g for g, k in zip(r["groups"], r["kept"], strict=True))),
        None,
    )
    actor = next(
        (r for r in updates if reward and reward["time_ns"] < r["time_ns"] < after["time_ns"]
         and math.isfinite(r["grad_norm"]) and r["grad_norm"] > 0 and r["changed_beyond_decay"] > 0),
        None,
    )
    old, new = (np.load(root / f"probe-{v}.npy", allow_pickle=False) for v in (v0, v1))
    same = max(before["same_version_delta"], after["same_version_delta"])
    across = float(np.abs(old[0] - new[0]).max())
    evidence.append({
        "passed": bool(actor and reward and across > max(same, 1e-6) and int(v1) > int(v0) and before["loaded"] > 0 and after["loaded"] > 0),
        "server_readback_and_actual_rollout_versions": [v0, v1],
        "rollout_step_ids": [b0["step"], b1["step"]],
        "weight_upload_tensor_counts": [before["loaded"], after["loaded"]],
        "real_reward_groups": reward["groups"] if reward else None,
        "groups_kept": reward["kept"] if reward else None,
        "actor_update": None if not actor else {
            "grad_norm": actor["grad_norm"],
            "tested_parameter_values": sum(x["tested"] for x in actor["samples"]),
            "changed_beyond_weight_decay_with_gradient": actor["changed_beyond_decay"],
            "max_sampled_parameter_abs_delta": max(x["max_abs"] for x in actor["samples"]),
        },
        "same_version_fixed_probe_max_abs": same,
        "before_after_fixed_probe_max_abs": across,
        "server_tensor_readback": False,
    })

result = {"passed": any(row["passed"] for row in evidence), "checked_transitions": evidence, "observed_reward_groups": rewards}
(root / "acceptance.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
if not result["passed"]:
    raise SystemExit("E2E acceptance did not observe a mixed-reward gradient update followed by a new-version rollout with a reproducible output change")
print("DUAL_E2E_ACCEPTANCE_OK")
