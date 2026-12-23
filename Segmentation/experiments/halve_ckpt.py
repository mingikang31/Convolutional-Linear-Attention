"""Store a checkpoint's float32 weights as float16, in place (atomic): half the disk. evaluate.py loads it as before
(load_state_dict converts back to float32). Used by common.sh with HALF_CKPT=1, after the evaluation."""
import os
import sys

import torch

path = sys.argv[1]
ckpt = torch.load(path, map_location="cpu", weights_only=False)
ckpt["model"] = {k: v.half() if v.dtype == torch.float32 else v for k, v in ckpt["model"].items()}
if not all(torch.isfinite(v).all() for v in ckpt["model"].values() if v.is_floating_point()):
    sys.exit("a weight does not fit in float16")
torch.save(ckpt, path + ".tmp")
os.replace(path + ".tmp", path)
