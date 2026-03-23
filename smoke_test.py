import json
import numpy as np
from Baseline_Perception.Main_perception import run_perception

IMAGE_PATH = "C:\\Users\\danel\\Documents\\2025-26\\UTMIST\\Pug_portrait.jpg" #any img can be used.

dets, embs = run_perception(image_path=IMAGE_PATH, device="cpu", conf_thresh=0.25, max_detections=20)

with open("boxes.json", "w") as f:
    json.dump(dets, f, indent=2)

np.save("embeddings.npy", embs)

print("Saved boxes.json and embeddings.npy")
print("N:", len(dets), "D:", embs.shape[1] if embs.ndim == 2 else None)