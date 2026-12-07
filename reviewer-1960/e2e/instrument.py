"""Inject observation-only hooks into the scratch checkout for two-GPU E2E."""
from pathlib import Path
import sys

root = Path(sys.argv[1])
PATCHES = {
    "rlinf/workers/actor/embodied_fsdp_actor_worker.py": [
        ("                grad_norm, lr_list = self.optimizer_step()\n",
         "                from dual_audit import actor_step, get_sample\n"
         "                sample = get_sample(self)\n"
         "                grad_norm, lr_list = self.optimizer_step()\n"
         "                actor_step(self, sample, grad_norm)\n"),
        ("            # extend mask dimension\n            reward_filter_mask = reward_filter_mask.repeat_interleave(",
         "            from dual_audit import reward_groups\n"
         "            reward_groups(reward_matrix, reward_filter_mask)\n"
         "            # extend mask dimension\n            reward_filter_mask = reward_filter_mask.repeat_interleave("),
    ],
    "rlinf/workers/rollout/vllm_omni/vllm_omni_rollout_worker.py": [
        ("        model_actions = torch.from_numpy(\n",
         '        if mode == "train":\n            from dual_audit import rollout_batch\n            rollout_batch(self, resp)\n'
         "        model_actions = torch.from_numpy(\n"),
        ('        self.log_info(\n            f"vLLM-Omni WTE weight sync applied:',
         "        from dual_audit import weight_sync\n        weight_sync(self)\n"
         '        self.log_info(\n            f"vLLM-Omni WTE weight sync applied:'),
    ],
}
for rel, pairs in PATCHES.items():
    p = root / rel
    s = p.read_text()
    for old, new in pairs:
        if s.count(old) != 1:
            raise ValueError(f"unexpected upstream code in {p}: {old!r}")
        s = s.replace(old, new)
    p.write_text(s)
