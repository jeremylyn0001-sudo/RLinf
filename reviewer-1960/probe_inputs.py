"""Generate and load fixed model-space inputs for HTTP and version probes."""
import sys
import numpy as np

def write_inputs(path):
    rng = np.random.default_rng(1960)
    tokens = np.zeros((2, 200), dtype=np.int64)
    tokens[:, :4] = [[2, 101, 201, 102], [2, 101, 202, 102]]
    token_mask = np.zeros_like(tokens, dtype=bool)
    token_mask[:, :4] = True
    np.savez(
        path, images=rng.uniform(-1, 1, (2, 3, 3, 224, 224)).astype(np.float32),
        noise=rng.standard_normal((2, 10, 32), dtype=np.float32),
        tokens=tokens, token_mask=token_mask,
        camera_masks=[[True, True, False], [True, False, True]],
        state=np.zeros((2, 32), dtype=np.float32),
    )

def load_omni_inputs(path, order=(0, 1)):
    idx = np.asarray(order)
    with np.load(path, allow_pickle=False) as f:
        return {
            "images": list(f["images"][idx].transpose(1, 0, 2, 3, 4)),
            "image_masks": list(f["camera_masks"][idx].T),
            "lang_tokens": f["tokens"][idx], "lang_masks": f["token_mask"][idx], "noise": f["noise"][idx],
        }

if __name__ == "__main__":
    write_inputs(sys.argv[1])
