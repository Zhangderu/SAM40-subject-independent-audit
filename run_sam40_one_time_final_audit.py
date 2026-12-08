from pathlib import Path
from datetime import datetime
import json
import sys
import numpy as np
import pandas as pd
import scipy
import pywt
import sklearn

ROOT = Path(__file__).resolve().parent

FEATURES = {
    "Time": (
        "representation_outputs/time_domain/SAM40_TIME_FEATURES.npz",
        576
    ),
    "Frequency": (
        "representation_outputs/frequency_domain/SAM40_FREQ_FEATURES.npz",
        512
    ),
    "Time-Frequency": (
        "representation_outputs/time_frequency/SAM40_TF_RELATIVE_FEATURES.npz",
        640
    )
}

checks = []
details = {}

def record(name, passed, message):
    checks.append({
        "name": name,
        "status": "PASS" if passed else "FAIL",
        "message": str(message)
    })
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {message}")

def locate(filename):
    candidates = list(ROOT.rglob(filename))
    candidates = [
        p for p in candidates
        if not any(
            part in {".venv", ".nature_figure_venv",
                     "__pycache__", ".git"}
            for part in p.parts
        )
    ]

    if not candidates:
        return None

    candidates.sort(key=lambda p: (len(p.relative_to(ROOT).parts), str(p)))
    return candidates[0]

print("=" * 72)
print("SAM40 ONE-TIME FINAL RESTORATION AUDIT")
print("=" * 72)
print("Root:", ROOT)
print("Python:", sys.version.split()[0])
print("GPU: NOT USED")
print("Model training: NOT USED")
print("Source modification: PROHIBITED")

# --------------------------------------------------
# 1. Environment
# --------------------------------------------------

import numpy
import pandas

record(
    "Python version",
    sys.version_info[:2] == (3, 12),
    sys.version.split()[0]
)

record(
    "Core dependencies",
    True,
    f"NumPy={numpy.__version__}, "
    f"SciPy={scipy.__version__}, "
    f"Pandas={pandas.__version__}, "
    f"PyWavelets={pywt.__version__}, "
    f"Scikit-learn={sklearn.__version__}"
)

# --------------------------------------------------
# 2. Raw files
# --------------------------------------------------

raw_dir = ROOT / "Data/raw_data"
raw_files = sorted(raw_dir.glob("*.mat"))

record(
    "Raw MAT file count",
    len(raw_files) == 480,
    f"{len(raw_files)}/480"
)

raw_names = [p.name for p in raw_files]

record(
    "Raw filename uniqueness",
    len(raw_names) == len(set(raw_names)),
    f"{len(set(raw_names))} unique filenames"
)

# --------------------------------------------------
# 3. Metadata
# --------------------------------------------------

metadata_path = locate("SAM40_WINDOW_METADATA.csv")

metadata = None

if metadata_path is not None:
    metadata = pd.read_csv(metadata_path)

    required = {
        "window_id", "trial_id", "subject_code",
        "task", "trial", "window_index",
        "rating", "rating_available", "source_file"
    }

    missing = required - set(metadata.columns)

    record(
        "Metadata required columns",
        not missing,
        f"Missing columns: {sorted(missing)}"
    )

    if not missing:
        record(
            "Metadata window count",
            len(metadata) == 5280
            and metadata.window_id.nunique() == 5280,
            f"Rows={len(metadata)}, "
            f"unique windows={metadata.window_id.nunique()}"
        )

        record(
            "Metadata Trial count",
            metadata.trial_id.nunique() == 480,
            metadata.trial_id.nunique()
        )

        record(
            "Metadata subject count",
            metadata.subject_code.nunique() == 40,
            metadata.subject_code.nunique()
        )

        record(
            "Metadata task count",
            metadata.task.nunique() == 4,
            sorted(metadata.task.dropna().unique().tolist())
        )

        trial_windows = metadata.groupby("trial_id").size()

        record(
            "Windows per Trial",
            len(trial_windows) == 480
            and bool((trial_windows == 11).all()),
            f"Min={trial_windows.min()}, "
            f"Max={trial_windows.max()}"
        )

        trial_rating = metadata.groupby("trial_id").agg(
            available=("rating_available", "first"),
            rating_nunique=("rating", "nunique"),
            available_nunique=("rating_available", "nunique")
        )

        rated_count = int(trial_rating.available.sum())

        record(
            "Rating coverage",
            rated_count == 360
            and len(trial_rating) - rated_count == 120,
            f"Rated={rated_count}, "
            f"Unrated={480-rated_count}"
        )

        record(
            "Trial rating consistency",
            bool((trial_rating.rating_nunique <= 1).all())
            and bool((trial_rating.available_nunique == 1).all()),
            "Rating and availability are consistent within each Trial"
        )

        source_files = metadata.source_file.dropna().unique()

        missing_sources = []

        for source in source_files:
            normalized = str(source).replace("\\", "/")
            path = ROOT / normalized

            if not path.is_file():
                missing_sources.append(normalized)

        record(
            "Metadata-to-Raw correspondence",
            len(missing_sources) == 0
            and len(source_files) == 480,
            f"Sources={len(source_files)}, "
            f"Missing={len(missing_sources)}"
        )

else:
    record("Metadata file", False, "SAM40_WINDOW_METADATA.csv missing")

# --------------------------------------------------
# 4. Independent rating audit
# --------------------------------------------------

rating_path = locate("SAM40_RATING_AUDIT.csv")

if rating_path is not None:
    ratings = pd.read_csv(rating_path)

    required_rating = {"subject", "task", "trial", "rating"}

    missing = required_rating - set(ratings.columns)

    if not missing:
        record(
            "Independent rating audit",
            len(ratings) == 480
            and ratings[["subject", "task", "trial"]]
                .drop_duplicates().shape[0] == 480
            and ratings.rating.notna().sum() == 360,
            f"Rows={len(ratings)}, "
            f"Rated={ratings.rating.notna().sum()}"
        )
    else:
        record(
            "Independent rating audit",
            False,
            f"Missing columns: {sorted(missing)}"
        )
else:
    record("Independent rating audit", False, "Rating audit missing")

# --------------------------------------------------
# 5. Three feature representations
# --------------------------------------------------

feature_ids = {}

for name, (relative_path, expected_dim) in FEATURES.items():

    path = ROOT / relative_path

    if not path.is_file():
        record(name + " feature file", False, "File missing")
        continue

    try:
        with np.load(path, allow_pickle=False) as data:

            if not {"X", "window_id"}.issubset(data.files):
                record(name + " NPZ schema", False, data.files)
                continue

            X = data["X"]
            ids = data["window_id"].copy()

            shape_ok = X.shape == (5280, expected_dim)
            finite_ok = bool(np.isfinite(X).all())
            unique_ok = len(np.unique(ids)) == 5280

            record(
                name + " feature shape",
                shape_ok,
                f"{X.shape}, expected (5280, {expected_dim})"
            )

            record(
                name + " finite values",
                finite_ok,
                finite_ok
            )

            record(
                name + " Window ID uniqueness",
                unique_ok,
                f"{len(np.unique(ids))}/5280"
            )

            feature_ids[name] = ids

    except Exception as exc:
        record(name + " NPZ loading", False, repr(exc))

# --------------------------------------------------
# 6. Cross-representation mapping
# --------------------------------------------------

if len(feature_ids) == 3:

    reference = feature_ids["Time"]

    for name, ids in feature_ids.items():
        record(
            name + " Window ID alignment",
            np.array_equal(reference, ids),
            "Exactly matched" if np.array_equal(reference, ids)
            else "Mismatch detected"
        )

    if metadata is not None and "window_id" in metadata:
        metadata_ids = metadata.window_id.astype(str).to_numpy()

        record(
            "Feature-to-metadata alignment",
            np.array_equal(reference.astype(str), metadata_ids),
            "Exact order match"
        )

# --------------------------------------------------
# 7. Historical audit evidence (read-only)
# --------------------------------------------------

qc_dir = ROOT / "outputs/raw_signal_qc"

if qc_dir.exists():
    qc_runs = sorted(
        [p for p in qc_dir.iterdir() if p.is_dir()],
        key=lambda p: p.name
    )

    latest_qc = qc_runs[-1] if qc_runs else None

    qc_files = (
        list(latest_qc.rglob("*"))
        if latest_qc else []
    )

    qc_files = [p for p in qc_files if p.is_file()]

    details["historical_raw_qc"] = {
        "latest_directory": str(latest_qc) if latest_qc else None,
        "file_count": len(qc_files),
        "files": [str(p.relative_to(ROOT)) for p in qc_files]
    }

    record(
        "Historical Raw QC evidence",
        latest_qc is not None and len(qc_files) > 0,
        f"Latest={latest_qc}, files={len(qc_files)}"
    )
else:
    record(
        "Historical Raw QC evidence",
        False,
        "Historical QC directory missing"
    )

# Historical experiment outputs are inspected, never regenerated.
historical_dirs = [
    "outputs",
    "pipeline_outputs",
    "supplementary_experiments"
]

for dirname in historical_dirs:
    path = ROOT / dirname
    count = sum(1 for p in path.rglob("*") if p.is_file()) if path.exists() else 0

    details.setdefault("historical_outputs", {})[dirname] = {
        "exists": path.exists(),
        "file_count": count
    }

    print(f"[INFO] {dirname}: {count} existing files")

# --------------------------------------------------
# 8. Final report
# --------------------------------------------------

failed = [x for x in checks if x["status"] == "FAIL"]

status = "PASS" if not failed else "REVISE"

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

out_dir = ROOT / "outputs/final_restoration_audit" / timestamp
out_dir.mkdir(parents=True, exist_ok=False)

report = {
    "project": "SAM40",
    "audit_type": "One-time final restoration audit",
    "timestamp": timestamp,
    "overall_status": status,
    "python": sys.version,
    "gpu_used": False,
    "model_training": False,
    "source_data_modified": False,
    "checks_passed": len(checks) - len(failed),
    "checks_failed": len(failed),
    "checks": checks,
    "details": details
}

json_path = out_dir / "SAM40_FINAL_RESTORATION_AUDIT.json"
md_path = out_dir / "SAM40_FINAL_RESTORATION_AUDIT.md"

json_path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

lines = [
    "# SAM40 One-Time Final Restoration Audit",
    "",
    f"- Overall status: **{status}**",
    f"- Timestamp: {timestamp}",
    f"- Checks passed: {len(checks)-len(failed)}",
    f"- Checks failed: {len(failed)}",
    "- GPU used: No",
    "- Model training: No",
    "- Original source data modified: No",
    "",
    "## Check results",
    "",
    "| Check | Status | Result |",
    "|---|---|---|"
]

for item in checks:
    message = item["message"].replace("|", "/").replace("\n", " ")
    lines.append(
        f"| {item['name']} | {item['status']} | {message} |"
    )

lines += [
    "",
    "## Interpretation",
    "",
    "This audit verifies restoration integrity, file correspondence, "
    "feature structure and metadata consistency.",
    "",
    "It does not independently certify model-training leakage, "
    "statistical inference or permutation-test validity.",
    "",
    "Historical experiment outputs were inspected read-only."
]

md_path.write_text("\n".join(lines), encoding="utf-8")

print("\n" + "=" * 72)
print("FINAL AUDIT:", status)
print("Passed:", len(checks) - len(failed))
print("Failed:", len(failed))
print("Output:", out_dir)
print("Markdown:", md_path)
print("JSON:", json_path)
print("GPU used: False")
print("Training: False")
print("Source data modified: False")
print("=" * 72)

if failed:
    sys.exit(1)
