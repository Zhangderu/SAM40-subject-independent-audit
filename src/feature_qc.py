"""Feature-matrix quality summaries without scaling, selection, or deletion."""
from __future__ import annotations
import numpy as np

def duplicate_origins(x: np.ndarray) -> dict[int,int]:
    """Map exactly identical numerical columns to the first matching column."""
    seen={}; duplicates={}
    for j in range(x.shape[1]):
        # Hash is only a candidate; equality check prevents collision mislabelling.
        key=np.ascontiguousarray(x[:,j]).tobytes()
        if key in seen and np.array_equal(x[:,j],x[:,seen[key]]): duplicates[j]=seen[key]
        else: seen[key]=j
    return duplicates

def feature_qc_rows(x: np.ndarray, schema: list[dict]) -> list[dict]:
    dup=duplicate_origins(x); out=[]
    for j,s in enumerate(schema):
        a=x[:,j]; finite=a[np.isfinite(a)]; sd=float(np.std(finite)) if finite.size else float('nan')
        # Near-constant is intentionally an absolute numerical threshold, not a label-informed rule.
        impossible=bool(not finite.size or not np.all(np.isfinite(a)))
        out.append({**s,"nan_count":int(np.isnan(a).sum()),"inf_count":int(np.isinf(a).sum()),"min":float(np.min(finite)) if finite.size else '',"max":float(np.max(finite)) if finite.size else '',"mean":float(np.mean(finite)) if finite.size else '',"std":sd,"unique_count":int(np.unique(a).size),"constant_flag":bool(finite.size and np.all(a==a[0])),"near_constant_flag":bool(finite.size and sd<=1e-12),"impossible_value_flag":impossible,"extreme_magnitude_flag":bool(finite.size and np.max(np.abs(finite))>1e12),"duplicate_of_feature_index":dup.get(j,'')})
    return out
