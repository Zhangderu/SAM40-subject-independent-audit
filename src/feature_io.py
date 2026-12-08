"""Schemas, compact NPZ storage, and CSV helpers for representations."""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
from time_features import FEATURES

def write_csv(path: Path, rows: list[dict]):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else []); w.writeheader(); w.writerows(rows)

def time_schema() -> list[dict]:
    rows=[]; index=0
    for ch in range(1,33):
        for name,definition,unit in FEATURES:
            rows.append({"feature_index":index,"channel_index":ch,"channel_name_if_available":f"channel_{ch:02d}","feature_name":name,"definition":definition,"unit_or_scale":unit,"notes":"Channel names unavailable as a reliable mapping in local trial MAT files; generic channel IDs retained."})
            index+=1
    return rows

def save_feature_npz(path:Path, x:np.ndarray, window_ids:list[str]):
    np.savez_compressed(path,X=x,window_id=np.asarray(window_ids,dtype='U40'))
