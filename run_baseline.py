import json
import numpy as np

from Baseline_Perception.Main_perception import run_perception
from Baseline_Reasoning.Main_reasoning import run_reasoning

QUERY_IMAGE = "/Users/user/Downloads/pug.jpeg" #we can use any image
MEMORY_PATH = "memory.npz"

# distributional prototype config
# ll_threshold: log-likelihood floor for rejection (needs to be tuned)
# ll_margin: minimum gap between top-1 and top-2 log-likelihood scores
# alpha: blend weight for per-class vs shared variance (lower = safer for small K)
# variance_floor: minimum variance to prevent numerical blowup
config = {
    "ll_threshold": -5000.0,
    "ll_margin": 1.0,
    "alpha": 0.3,
    "variance_floor": 1e-4,
}

dets, embs = run_perception(image_path=QUERY_IMAGE, device="cpu", conf_thresh=0.25, max_detections=20)
results = run_reasoning(embeddings=embs, memory_path=MEMORY_PATH, config=config)

# align results to detections by index
for i in range(min(len(dets), len(results))):
    dets[i]["pred_label"] = results[i]["label"]
    dets[i]["pred_unknown"] = results[i]["unknown"]
    dets[i]["pred_sim"] = results[i]["similarity"]

with open("dfod_output.json", "w") as f:
    json.dump(dets, f, indent=2)

print("Saved dfod_output.json")
print(dets[:3])
