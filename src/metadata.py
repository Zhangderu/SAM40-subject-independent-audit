"""Rating lookup and provenance-preserving row construction."""
from __future__ import annotations
import csv, math
from pathlib import Path
from config import AUDIT_OUTPUT_DIR,TASK_LABELS
from data_loader import TrialRecord,relative_source

def rating_lookup(path: Path = AUDIT_OUTPUT_DIR / "SAM40_RATING_AUDIT.csv") -> dict[tuple[int,str,int],float]:
    out={}
    with path.open(encoding="utf-8",newline="") as f:
        for row in csv.DictReader(f):
            key=(int(row["subject"]),row["task"],int(row["trial"]))
            if row["rating"].strip(): out[key]=float(row["rating"])
    return out

def metadata_row(record: TrialRecord, window_index: int, start: int, end: int, ratings: dict) -> dict:
    rating=ratings.get((record.subject_id,record.task,record.trial),float("nan"))
    task_token={"Mental Arithmetic":"MATHS","Mirror Image Recognition":"MIRROR","Relaxation":"RELAX","Stroop":"STROOP"}[record.task]
    return {"window_id":f"S{record.subject_id:02d}_{task_token}_T{record.trial}_W{window_index:02d}",
            "trial_id":record.trial_id,"subject_id":record.subject_id,"subject_code":record.subject_code,
            "task":record.task,"trial":record.trial,"window_index":window_index,
            "start_sample":start,"end_sample":end,"task_label":TASK_LABELS[record.task],
            "rating":"" if math.isnan(rating) else rating,"rating_available":not math.isnan(rating),
            "source_file":relative_source(record)}
