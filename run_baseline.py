import json

from Baseline_Perception.Main_perception import run_perception
from Baseline_Reasoning.Main_reasoning import run_reasoning_detailed
from Baseline_Reasoning.serialization import load_memory, save_memory
from Baseline_Reasoning.prototype_update import (
    select_pseudo_updates,
    apply_memory_updates,
)

QUERY_IMAGE = "/Users/user/Downloads/pug.jpeg" #we can use any image
MEMORY_PATH = "memory.npz"
UPDATED_MEMORY_PATH = "memory_updated.npz"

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
    # Static classification thresholds
    "tau": 0.4,
    "margin": 0.05,
    "temperature": 1.0,

    # Dynamic update thresholds
    "tau_update_min": 0.75,
    "margin_update_min": 0.15,
    "update_percentile": 90,
    "margin_percentile": 75,
    "det_conf_update": 0.70,

    # Drift guards
    "max_updates_per_image": 3,
    "max_memory_per_class": 20,
    "memory_keep_policy": "recent",
}


# align results to detections by index
for i in range(min(len(dets), len(results))):
    dets[i]["pred_label"] = results[i]["label"]
    dets[i]["pred_unknown"] = results[i]["unknown"]
    dets[i]["pred_sim"] = results[i]["similarity"]
def main():
    # 1) Run perception
    dets, embs = run_perception(
        image_path=QUERY_IMAGE,
        device="cpu",
        conf_thresh=0.25,
        max_detections=20,
    )

    # 2) Run reasoning (detailed version so we also get internal decisions)
    results, decisions, sims, class_names = run_reasoning_detailed(
        embeddings=embs,
        memory_path=MEMORY_PATH,
        config=config,
    )

    # 3) Align visible results back to detections
    for i in range(min(len(dets), len(results))):
        dets[i]["pred_label"] = results[i]["label"]
        dets[i]["pred_unknown"] = results[i]["unknown"]
        dets[i]["pred_sim"] = results[i]["similarity"]

    # 4) Select accepted pseudo-updates using dynamic update thresholds
    accepted_updates = select_pseudo_updates(
        detections=dets,
        embeddings=embs,
        decisions=decisions,
        config=config,
    )

    print(f"Accepted pseudo-updates: {len(accepted_updates)}")

    # 5) Update memory only if we accepted anything
    if len(accepted_updates) > 0:
        memory = load_memory(MEMORY_PATH)

        updated_memory = apply_memory_updates(
            memory=memory,
            accepted_updates=accepted_updates,
            config=config,
        )

        save_memory(updated_memory, UPDATED_MEMORY_PATH)
        print(f"Saved updated memory to {UPDATED_MEMORY_PATH}")
    else:
        print("No updates accepted. Memory unchanged.")

    # 6) Save visible output JSON
    with open("dfod_output.json", "w") as f:
        json.dump(dets, f, indent=2)

    print("Saved dfod_output.json")
    print(dets[:3])


print("Saved dfod_output.json")
print(dets[:3])
if __name__ == "__main__":
    main()
