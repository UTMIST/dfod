# smoke_reasoning.py
import numpy as np
from Baseline_Reasoning.Main_reasoning import run_reasoning

embs = np.load("embeddings.npy")

config = {"tau": 0.5, "margin": 0.1, "temperature": 1.0}
out = run_reasoning(embeddings=embs, memory_path="memory.npz", config=config)
print(out)