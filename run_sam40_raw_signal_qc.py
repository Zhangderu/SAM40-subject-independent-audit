
#!/usr/bin/env python3
# SAM40: 480-trial raw EEG quality audit
# CPU only; read-only input; never overwrite previous outputs.

from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import re
import json
import sys
import time

import numpy as np
import pandas as pd
import scipy
import scipy.io as sio
from scipy.signal import welch


# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "Data" / "raw_data"

FS = 128.0
N_CHANNELS = 32
N_SAMPLES = 3200

EXPECTED_FILES = 480
EXPECTED_SUBJECTS = 40
EXPECTED_TRIALS = 3
EXPECTED_TASKS = 4

MAT_VARIABLE = "Data"

BANDS = {
    "delta": (1, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 45),
}

NAME_PATTERN = re.compile(
    r"^(?P<task>.+?)_sub_(?P<subject>\d+)_trial(?P<trial>\d+)\.mat$",
    re.IGNORECASE
)


# ============================================================
# 2. Utilities
# ============================================================

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def parse_filename(path):
    m = NAME_PATTERN.match(path.name)

    if not m:
        return None

    return {
        "task": m.group("task"),
        "subject": int(m.group("subject")),
        "trial": int(m.group("trial")),
    }


def load_eeg(path):
    mat = sio.loadmat(path)

    variables = [
        k for k in mat
        if not k.startswith("__")
    ]

    if MAT_VARIABLE not in mat:
        raise ValueError(
            f"Missing Data variable. Found: {variables}"
        )

    x = np.asarray(mat[MAT_VARIABLE])

    if x.ndim != 2:
        raise ValueError(f"Not 2D: {x.shape}")

    if not np.issubdtype(x.dtype, np.number):
        raise ValueError(f"Non-numeric data: {x.dtype}")

    original_shape = x.shape
    transposed = False

    if x.shape == (N_SAMPLES, N_CHANNELS):
        x = x.T
        transposed = True

    elif x.shape != (N_CHANNELS, N_SAMPLES):
        raise ValueError(
            f"Unexpected shape: {x.shape}"
        )

    x = x.astype(np.float64)

    return x, {
        "variables": ";".join(variables),
        "original_shape": str(original_shape),
        "dtype": str(mat[MAT_VARIABLE].dtype),
        "transposed": transposed,
    }


def mad(x):
    m = np.median(x)
    return np.median(np.abs(x - m))


# ============================================================
# 3. Channel-level signal quality
# ============================================================

def channel_qc(x):

    finite = np.isfinite(x)
    y = x[finite]

    result = {
        "finite_count": len(y),
        "nan_count": int(np.isnan(x).sum()),
        "inf_count": int(np.isinf(x).sum()),
    }

    if len(y) == 0:
        return result

    result.update({
        "min": np.min(y),
        "max": np.max(y),
        "mean": np.mean(y),
        "median": np.median(y),
        "std": np.std(y),
        "rms": np.sqrt(np.mean(y ** 2)),
        "peak_to_peak": np.ptp(y),
        "mad": mad(y),
    })

    # Flat-line indicator
    diff = np.diff(x)

    valid_diff = np.isfinite(diff)

    if valid_diff.any():
        d = diff[valid_diff]

        result["zero_diff_ratio"] = np.mean(d == 0)

        # Robust first-difference outliers
        d_mad = mad(d)

        if d_mad > 0:
            threshold = 8 * 1.4826 * d_mad

            outliers = (
                np.abs(d - np.median(d)) > threshold
            )

            result["diff_outlier_count"] = int(outliers.sum())
            result["diff_outlier_rate"] = float(outliers.mean())
        else:
            result["diff_outlier_count"] = 0
            result["diff_outlier_rate"] = 0.0

    else:
        result["zero_diff_ratio"] = np.nan
        result["diff_outlier_count"] = 0
        result["diff_outlier_rate"] = np.nan

    # Welch PSD
    # Missing values are excluded and reported separately.
    if len(y) >= 64:

        nperseg = min(512, len(y))

        freqs, psd = welch(
            y,
            fs=FS,
            nperseg=nperseg,
            noverlap=nperseg // 2,
            window="hann",
            detrend="constant",
            scaling="density"
        )

        total_mask = (
            (freqs >= 1) & (freqs <= 45)
        )

        total_power = np.trapezoid(
            psd[total_mask],
            freqs[total_mask]
        )

        result["total_power_1_45"] = total_power

        for band, (lo, hi) in BANDS.items():

            mask = (
                (freqs >= lo) &
                (freqs < hi)
            )

            power = np.trapezoid(
                psd[mask],
                freqs[mask]
            )

            result[f"{band}_power"] = power

            result[f"{band}_relative"] = (
                power / total_power
                if total_power > 0
                else np.nan
            )

        # 50 Hz line-band proxy
        mask = (
            (freqs >= 49) &
            (freqs <= 51)
        )

        line_power = np.trapezoid(
            psd[mask],
            freqs[mask]
        )

        result["lineband_49_51_ratio"] = (
            line_power / total_power
            if total_power > 0
            else np.nan
        )

    else:
        result["total_power_1_45"] = np.nan

    return result


# ============================================================
# 4. Preflight: inspect all 480 files before analysis
# ============================================================

def main():

    if not RAW_DIR.is_dir():
        raise FileNotFoundError(RAW_DIR)

    files = sorted(RAW_DIR.glob("*.mat"))

    print("=" * 65)
    print("SAM40 RAW SIGNAL QC")
    print("=" * 65)

    print("Raw directory:", RAW_DIR)
    print("MAT files:", len(files))
    print("Python:", sys.version.split()[0])
    print("NumPy:", np.__version__)
    print("SciPy:", scipy.__version__)
    print("Sampling rate:", FS)
    print("GPU: NOT USED")

    if len(files) != EXPECTED_FILES:
        print(
            f"WARNING: Expected {EXPECTED_FILES}, "
            f"found {len(files)}"
        )

    parsed = []
    preflight = []

    for i, path in enumerate(files, 1):

        info = parse_filename(path)

        row = {
            "filename": path.name,
            "file_size": path.stat().st_size,
            "sha256": sha256(path),
            "status": "FAIL",
            "error": "",
        }

        if info is None:
            row["error"] = "Filename format not recognized"
            preflight.append(row)
            continue

        row.update(info)

        try:
            x, meta = load_eeg(path)

            row.update(meta)
            row["status"] = "PASS"

            parsed.append({
                "path": path,
                **info,
                "sha256": row["sha256"],
            })

        except Exception as e:
            row["error"] = str(e)

        preflight.append(row)

        if i % 40 == 0:
            print(f"Preflight: {i}/{len(files)}")

    tasks = sorted({
        x["task"] for x in parsed
    })

    subjects = sorted({
        x["subject"] for x in parsed
    })

    keys = [
        (x["task"], x["subject"], x["trial"])
        for x in parsed
    ]

    duplicates = [
        k for k, count in Counter(keys).items()
        if count > 1
    ]

    expected = {
        (task, sub, trial)
        for task in tasks
        for sub in range(1, 41)
        for trial in range(1, 4)
    }

    missing = expected - set(keys)

    print("\nPREFLIGHT SUMMARY")
    print("Valid files:", len(parsed))
    print("Failed files:", len(files) - len(parsed))
    print("Tasks:", tasks)
    print("Task count:", len(tasks))
    print("Subjects:", len(subjects))
    print("Duplicates:", len(duplicates))
    print("Missing combinations:", len(missing))

    if len(tasks) != EXPECTED_TASKS:
        print("WARNING: task count differs from expected 4")

    # ========================================================
    # 5. Create unique output directory
    # ========================================================

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output_root = ROOT / "outputs" / "raw_signal_qc"
    output_root.mkdir(parents=True, exist_ok=True)

    output_dir = output_root / stamp

    suffix = 1
    while output_dir.exists():
        output_dir = output_root / f"{stamp}_{suffix}"
        suffix += 1

    output_dir.mkdir()

    print("\nOutput:", output_dir)

    # ========================================================
    # 6. Batch QC
    # ========================================================

    trial_rows = []
    channel_rows = []

    started = time.time()

    for i, item in enumerate(parsed, 1):

        x, meta = load_eeg(item["path"])

        channel_metrics = []

        for ch in range(N_CHANNELS):

            metrics = channel_qc(x[ch])

            row = {
                "filename": item["path"].name,
                "task": item["task"],
                "subject": item["subject"],
                "trial": item["trial"],
                "channel_row": ch + 1,
                "sha256": item["sha256"],
                "amplitude_unit": "unknown",
                **metrics,
            }

            channel_rows.append(row)
            channel_metrics.append(metrics)

        # Trial summary
        trial = {
            "filename": item["path"].name,
            "task": item["task"],
            "subject": item["subject"],
            "trial": item["trial"],
            "sha256": item["sha256"],
            "shape": "32x3200",
            "sampling_rate_hz_assumed": FS,
            "duration_seconds": N_SAMPLES / FS,
            "finite_fraction": np.isfinite(x).mean(),
            "nan_count": int(np.isnan(x).sum()),
            "inf_count": int(np.isinf(x).sum()),
            "median_channel_rms": np.nanmedian([
                m.get("rms", np.nan)
                for m in channel_metrics
            ]),
            "median_channel_std": np.nanmedian([
                m.get("std", np.nan)
                for m in channel_metrics
            ]),
            "median_channel_ptp": np.nanmedian([
                m.get("peak_to_peak", np.nan)
                for m in channel_metrics
            ]),
            "median_alpha_relative": np.nanmedian([
                m.get("alpha_relative", np.nan)
                for m in channel_metrics
            ]),
            "median_beta_relative": np.nanmedian([
                m.get("beta_relative", np.nan)
                for m in channel_metrics
            ]),
            "median_theta_relative": np.nanmedian([
                m.get("theta_relative", np.nan)
                for m in channel_metrics
            ]),
            "median_gamma_relative": np.nanmedian([
                m.get("gamma_relative", np.nan)
                for m in channel_metrics
            ]),
            "max_zero_diff_ratio": np.nanmax([
                m.get("zero_diff_ratio", np.nan)
                for m in channel_metrics
            ]),
        }

        trial_rows.append(trial)

        if i % 40 == 0:
            print(
                f"QC: {i}/{len(parsed)} "
                f"({time.time()-started:.1f}s)"
            )

    # ========================================================
    # 7. Subject-level aggregation
    # ========================================================

    trial_df = pd.DataFrame(trial_rows)
    channel_df = pd.DataFrame(channel_rows)

    subject_rows = []

    for subject, group in trial_df.groupby("subject"):

        row = {
            "subject": subject,
            "valid_trials": len(group),
            "tasks": ";".join(sorted(group["task"].unique())),
        }

        for col in [
            "finite_fraction",
            "median_channel_rms",
            "median_channel_std",
            "median_channel_ptp",
            "median_alpha_relative",
            "median_beta_relative",
            "median_theta_relative",
            "median_gamma_relative",
        ]:
            row[f"median_{col}"] = group[col].median()

        subject_rows.append(row)

    subject_df = pd.DataFrame(subject_rows)

    # ========================================================
    # 8. Save exactly four deliverables
    # ========================================================

    trial_df.to_csv(
        output_dir / "RAW_SIGNAL_QC_TRIAL.csv",
        index=False,
        encoding="utf-8-sig"
    )

    channel_df.to_csv(
        output_dir / "RAW_SIGNAL_QC_CHANNEL.csv",
        index=False,
        encoding="utf-8-sig"
    )

    subject_df.to_csv(
        output_dir / "RAW_SIGNAL_QC_SUBJECT.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # 9. Audit report
    # ========================================================

    passed = sum(
        r["status"] == "PASS"
        for r in preflight
    )

    failed = len(preflight) - passed

    report = f"""# SAM40 Raw EEG Signal Quality Audit

## 1. Execution

- Timestamp: {datetime.now().isoformat()}
- Input: `{RAW_DIR}`
- Output: `{output_dir}`
- GPU: Not used
- Source data modified: No
- Python: {sys.version.split()[0]}
- NumPy: {np.__version__}
- SciPy: {scipy.__version__}

## 2. File inventory

- Discovered MAT files: {len(files)}
- Expected MAT files: {EXPECTED_FILES}
- Valid files: {passed}
- Failed files: {failed}
- Unique tasks: {len(tasks)} — {tasks}
- Unique subjects: {len(subjects)}
- Duplicate keys: {len(duplicates)}
- Missing combinations: {len(missing)}

## 3. MAT validation

Required variable: `{MAT_VARIABLE}`

Expected shape: `{N_CHANNELS}x{N_SAMPLES}`

Accepted transposed shape: `{N_SAMPLES}x{N_CHANNELS}`

Preflight failures:

{chr(10).join('- ' + r['filename'] + ': ' + r['error'] for r in preflight if r['status'] != 'PASS') or '- None'}

## 4. QC metrics

### Channel level

- Min / max / mean / median
- Standard deviation / RMS / peak-to-peak
- Median absolute deviation
- NaN / Inf counts
- Exact zero adjacent-difference ratio
- Robust first-difference outlier count and rate
- Welch PSD: delta, theta, alpha, beta, gamma
- Relative band power
- 49–51 Hz line-band ratio

### Trial level

- Data completeness
- Median channel RMS / SD / peak-to-peak
- Median relative band powers
- Maximum channel flat-difference ratio

### Subject level

- Number of valid trials
- Median trial-level quality metrics

## 5. Important limitations

1. Amplitude units have not been confirmed. Values remain in stored MAT units.
2. Sampling rate of {FS} Hz is an explicit dataset assumption, not read from each MAT.
3. No absolute amplitude threshold was used to classify bad channels.
4. QC metrics are screening indicators, not proof of EEG artifacts.
5. EMG/EOG source attribution is not possible from these metrics alone.
6. No channels or trials were removed, repaired, filtered, or interpolated.
7. For files containing missing samples, PSD uses finite samples only; interpret cautiously.

## 6. Output inventory

- RAW_SIGNAL_QC_TRIAL.csv
- RAW_SIGNAL_QC_CHANNEL.csv
- RAW_SIGNAL_QC_SUBJECT.csv
- RAW_SIGNAL_QC_REPORT.md

## 7. Completion

- Trial rows: {len(trial_df)}
- Channel rows: {len(channel_df)}
- Subject rows: {len(subject_df)}
- Preflight pass: {passed}
- Preflight fail: {failed}
"""

    (output_dir / "RAW_SIGNAL_QC_REPORT.md").write_text(
        report,
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("AUDIT COMPLETE")
    print("Valid MAT files:", passed)
    print("Trial rows:", len(trial_df))
    print("Channel rows:", len(channel_df))
    print("Subject rows:", len(subject_df))
    print("Output directory:", output_dir)
    print("GPU used: False")
    print("Source data modified: False")
    print("=" * 65)


if __name__ == "__main__":
    main()
