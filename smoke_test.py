import json
import os

import numpy as np

from Baseline_Perception.Main_perception import run_perception


IMAGE_PATH = os.environ.get("DFOD_SMOKE_IMAGE", "support/Pug/001_9895.jpg")

detections, embeddings = run_perception(
    image_path=IMAGE_PATH,
    device="cpu",
    conf_thresh=0.25,
    max_detections=20,
)

with open("boxes.json", "w", encoding="utf-8") as handle:
    json.dump(detections, handle, indent=2)

np.save("embeddings.npy", embeddings)

print("Saved boxes.json and embeddings.npy")
print("N:", len(detections), "D:", embeddings.shape[1] if embeddings.ndim == 2 else None)

