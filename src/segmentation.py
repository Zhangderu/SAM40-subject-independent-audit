"""Window indices and on-demand extraction; segmentation happens after split assignment."""
from __future__ import annotations
import numpy as np
from config import WINDOW_SAMPLES,STRIDE_SAMPLES

def window_bounds(n_samples: int) -> list[tuple[int,int]]:
    return [(start,start+WINDOW_SAMPLES) for start in range(0,n_samples-WINDOW_SAMPLES+1,STRIDE_SAMPLES)]

def extract_window(filtered_trial: np.ndarray, start_sample: int, end_sample: int) -> np.ndarray:
    x=filtered_trial[:,start_sample:end_sample]
    if x.shape[1] != WINDOW_SAMPLES: raise ValueError(f"Bad window shape {x.shape}")
    return x
