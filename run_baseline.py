import json
import os

from dfod_runtime import DEFAULT_RUNTIME_CONFIG, run_dfod_inference


QUERY_IMAGE = os.environ.get("DFOD_QUERY_IMAGE", "support/dog/001.jpg")
MEMORY_PATH = os.environ.get("DFOD_MEMORY_PATH", "memory.npz")
UPDATED_MEMORY_PATH = os.environ.get("DFOD_UPDATED_MEMORY_PATH", "memory_updated.npz")
DEFAULT_CALIBRATION_PATH = "calibration.npz" if os.path.exists("calibration.npz") else ""
CALIBRATION_PATH = os.environ.get("DFOD_CALIBRATION_PATH", DEFAULT_CALIBRATION_PATH) or None


def main():
    run_result = run_dfod_inference(
        image_path=QUERY_IMAGE,
        memory_path=MEMORY_PATH,
        device="cpu",
        conf_thresh=0.25,
        max_detections=20,
        config={
            **DEFAULT_RUNTIME_CONFIG,
            "calibration": {
                "enabled": bool(CALIBRATION_PATH),
                "calibration_path": CALIBRATION_PATH,
            },
        },
        updated_memory_path=UPDATED_MEMORY_PATH,
    )
    detections = list(run_result["detections"])
    accepted_updates = list(run_result["accepted_updates"])
    print(f"Accepted pseudo-updates: {len(accepted_updates)}")

    if accepted_updates:
        print(f"Saved updated memory to {UPDATED_MEMORY_PATH}")
    else:
        print("No updates accepted. Memory unchanged.")

    with open("dfod_output.json", "w", encoding="utf-8") as handle:
        json.dump(detections, handle, indent=2)

    print("Saved dfod_output.json")
    print(detections[:3])


if __name__ == "__main__":
    main()
