# make_memory.py
import numpy as np
from Baseline_Reasoning.serialization import save_memory

D = 2048

def rand_unit(K):
    X = np.random.randn(K, D).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X

memory = {"mug": rand_unit(5), "bottle": rand_unit(5)}
save_memory(memory, "memory.npz")
print("saved memory.npz")