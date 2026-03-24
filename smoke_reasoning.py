import numpy as np

from Baseline_Reasoning.Main_reasoning import run_reasoning


embeddings = np.load("embeddings.npy")
config = {
    "reasoning": {
        "metrics": ["mahalanobis", "cosine"],
        "primary_metric": "mahalanobis",
        "enable_metric_fusion": True,
        "score_threshold": -5000.0,
        "margin_threshold": 0.5,
    }
}
output = run_reasoning(embeddings=embeddings, memory_path="memory.npz", config=config)
print(output)

