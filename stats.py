"""Scientific Statistics Engine in pure Python (NumPy/SciPy optional)."""
from __future__ import annotations
import math
import random
from typing import Dict, List, Tuple

def mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0

def variance(xs: List[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)

def std_dev(xs: List[float]) -> float:
    return math.sqrt(variance(xs))

def cohens_d(a: List[float], b: List[float]) -> float:
    if len(a) < 2 or len(b) < 2:
        return 0.0
    pooled = math.sqrt(((len(a) - 1) * variance(a) + (len(b) - 1) * variance(b)) / (len(a) + len(b) - 2))
    return (mean(b) - mean(a)) / pooled if pooled > 1e-12 else 0.0

def paired_bootstrap_test(a: List[float], b: List[float], iterations: int = 1000, seed: int = 42) -> Dict[str, object]:
    n = min(len(a), len(b))
    if n == 0:
        return {"mean_diff": 0.0, "p_value": 1.0, "ci_95": (0.0, 0.0)}
    diffs = [b[i] - a[i] for i in range(n)]
    obs = mean(diffs)
    rng = random.Random(seed)
    boots: List[float] = []
    extreme = 0
    for _ in range(iterations):
        bm = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        boots.append(bm)
        if abs(bm - obs) >= abs(obs):
            extreme += 1
    boots.sort()
    return {
        "mean_diff": obs,
        "p_value": min(1.0, (extreme + 1) / (iterations + 1)),
        "ci_95": (boots[int(0.025 * iterations)], boots[min(iterations - 1, int(0.975 * iterations))]),
    }

def holm_bonferroni(p_values: List[float]) -> List[float]:
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    out = [0.0] * m
    prev = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, max(prev, p * (m - rank)))
        prev = val
        out[orig_idx] = val
    return out
