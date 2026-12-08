"""Read only the primary SAM40 raw MATLAB recordings, with provenance."""
from __future__ import annotations
import re
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from config import RAW_DATA_DIR, PROJECT_ROOT, N_CHANNELS, TRIAL_SAMPLES

_NAME = re.compile(r"^(Relax|Arithmetic|Mirror_image|Stroop)_sub_(\d+)_trial(\d+)\.mat$", re.I)
_TASKS = {"Relax": "Relaxation", "Arithmetic": "Mental Arithmetic", "Mirror_image": "Mirror Image Recognition", "Stroop": "Stroop"}

@dataclass(frozen=True)
class TrialRecord:
    subject_id: int
    task: str
    trial: int
    source_path: Path

    @property
    def subject_code(self) -> str:
        return f"S{self.subject_id:02d}"

    @property
    def trial_id(self) -> str:
        return f"{self.subject_code}_{self.task.upper().replace(' ', '_')}_T{self.trial}"

def discover_raw_trials() -> list[TrialRecord]:
    records=[]
    for path in sorted(RAW_DATA_DIR.glob("*.mat")):
        m=_NAME.match(path.name)
        if not m:
            raise ValueError(f"Unexpected raw_data filename: {path.name}")
        records.append(TrialRecord(int(m.group(2)), _TASKS[m.group(1)], int(m.group(3)), path))
    keys=[(r.subject_id,r.task,r.trial) for r in records]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate subject/task/trial identity in raw_data")
    return sorted(records, key=lambda r:(r.subject_id,r.task,r.trial))

def load_trial(record: TrialRecord) -> np.ndarray:
    """Load a trial as channels × samples. This function never writes Data/."""
    mat=loadmat(record.source_path, squeeze_me=True, struct_as_record=False)
    arrays=[v for k,v in mat.items() if not k.startswith("__") and isinstance(v,np.ndarray) and v.ndim==2 and np.issubdtype(v.dtype,np.number)]
    if len(arrays) != 1:
        raise ValueError(f"Expected exactly one 2-D numeric array in {record.source_path.name}; found {len(arrays)}")
    x=np.asarray(arrays[0],dtype=np.float64)
    if x.shape == (TRIAL_SAMPLES,N_CHANNELS): x=x.T
    if x.shape != (N_CHANNELS,TRIAL_SAMPLES):
        raise ValueError(f"Unexpected EEG shape {x.shape} in {record.source_path.name}")
    return x

def relative_source(record: TrialRecord) -> str:
    return record.source_path.relative_to(PROJECT_ROOT).as_posix()
