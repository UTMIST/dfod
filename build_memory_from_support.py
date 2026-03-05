import os
import glob
import numpy as np

from Baseline_Perception.Main_perception import run_perception
from Baseline_Reasoning.serialization import save_memory

SUPPORT_DIR = "support"
OUT_PATH = "memory.npz"

def build_class_support_embeddings(class_dir: str) -> np.ndarray:
    # For each support image, run perception and grab the top-1 detection embedding.
    # Baseline assumption: each support image contains ONE main object of that class.
    embs = []
    img_paths = sorted(glob.glob(os.path.join(class_dir, "*.jpg"))) + sorted(glob.glob(os.path.join(class_dir, "*.png")))
    if len(img_paths) == 0:
        raise ValueError(f"No images found in {class_dir}")

    for p in img_paths:
        dets, E = run_perception(image_path=p, device="cpu", conf_thresh=0.25, max_detections=10)

        if E.shape[0] == 0:
            print(f"[warn] No detections for support image: {p}")
            continue

        # pick top detection by confidence
        best_i = max(range(len(dets)), key=lambda i: dets[i]["conf"])
        embs.append(E[best_i])

    if len(embs) == 0:
        raise ValueError(f"No valid embeddings collected for {class_dir}")

    X = np.stack(embs, axis=0).astype(np.float32)
    # Ensure L2-normalized
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X

def main():
    memory = {}

    for class_name in sorted(os.listdir(SUPPORT_DIR)):
        class_path = os.path.join(SUPPORT_DIR, class_name)
        if not os.path.isdir(class_path):
            continue

        X = build_class_support_embeddings(class_path)
        memory[class_name] = X
        print(f"Class {class_name}: collected {X.shape[0]} supports")

    save_memory(memory, OUT_PATH)
    print("Saved memory to", OUT_PATH)

if __name__ == "__main__":
    main()