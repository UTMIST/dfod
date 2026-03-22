import json
import numpy as np

from Baseline_Perception.Main_perception import run_perception
from Baseline_Reasoning.Main_reasoning import run_reasoning

QUERY_IMAGE = "C:\\Users\\danel\\Documents\\2025-26\\UTMIST\\Pug_portrait.jpg" #we can use any image
MEMORY_PATH = "memory.npz"

config = {
    "tau": 0.4,       # start here, tune later
    "margin": 0.05,
    "temperature": 1.0
}

dets, embs = run_perception(image_path=QUERY_IMAGE, device="cpu", conf_thresh=0.25, max_detections=20)
results = run_reasoning(embeddings=embs, memory_path=MEMORY_PATH, config=config)

# Align results to detections by index
for i in range(min(len(dets), len(results))):
    dets[i]["pred_label"] = results[i]["label"]
    dets[i]["pred_unknown"] = results[i]["unknown"]
    dets[i]["pred_sim"] = results[i]["similarity"]

with open("dfod_output.json", "w") as f:
    json.dump(dets, f, indent=2)

print("Saved dfod_output.json")
print(dets[:3])