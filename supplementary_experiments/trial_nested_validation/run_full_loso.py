from pathlib import Path
import subprocess
import sys
import csv
import json

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]

SOURCE = BASE / "day7_trial_nested_dryrun.py"
TARGET = BASE / "day7_trial_nested_loso.py"
OUT = BASE / "full_loso"
LOG = OUT / "logs"

OUT.mkdir(parents=True, exist_ok=True)
LOG.mkdir(parents=True, exist_ok=True)

# Create an independent formal runner.
src = SOURCE.read_text(encoding="utf-8")

old = 'OUT_ROOT = ROOT / "supplementary_experiments/trial_nested_validation"'
new = 'OUT_ROOT = ROOT / "supplementary_experiments/trial_nested_validation/full_loso"'

if src.count(old) != 1:
    raise RuntimeError("Cannot uniquely locate output-root declaration")

src = src.replace(old, new)
src = src.replace(
    "DRY RUN PASS",
    "NESTED LOSO PASS"
)
src = src.replace(
    "# Primary selection: mean fold-level trial Macro-F1.",
    "# Primary selection: equal-weight subject-level OOF Trial Macro-F1."
)

TARGET.write_text(src, encoding="utf-8")

REPS = ["time", "frequency", "time_frequency"]
SETTINGS = ["raw", "pca64"]

def valid(folder, sid):
    try:
        status = json.loads(
            (folder / "status.json").read_text()
        )
        audit = json.loads(
            (folder / "audit.json").read_text()
        )

        if status["status"] != "COMPLETE":
            return False

        if audit["status"] != "PASS":
            return False

        if audit["outer_subject"] != sid:
            return False

        if audit["training_subjects"] != 39:
            return False

        if audit["outer_test_windows"] != 132:
            return False

        if audit["outer_test_trials"] != 12:
            return False

        if audit["inner_oof_trials_per_candidate"] != 468:
            return False

        if audit["outer_test_used_for_selection"]:
            return False

        required = {
            "inner_cv_fold_metrics.csv": 20,
            "inner_cv_candidate_summary.csv": 4,
            "outer_metrics.csv": 1,
            "outer_window_predictions.csv": 132,
            "outer_trial_predictions.csv": 12,
        }

        for name, expected in required.items():
            p = folder / name
            if not p.exists():
                return False

            with p.open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))

            if len(rows) != expected:
                return False

        with (folder / "inner_cv_candidate_summary.csv").open(
            encoding="utf-8", newline=""
        ) as f:
            candidates = list(csv.DictReader(f))

        if sum(r["selected"].lower() == "true"
               for r in candidates) != 1:
            return False

        return True

    except Exception:
        return False


def write_manifest():
    records = []

    for sid in range(1, 41):
        for rep in REPS:
            for setting in SETTINGS:
                tag = f"S{sid:02d}_{rep}_svm_{setting}"
                folder = OUT / tag

                if valid(folder, sid):
                    state = "COMPLETE"
                elif not folder.exists():
                    state = "NOT_RUN"
                else:
                    try:
                        state = json.loads(
                            (folder / "status.json").read_text()
                        ).get("status", "INCOMPLETE")
                    except Exception:
                        state = "INCOMPLETE"

                records.append({
                    "subject": f"S{sid:02d}",
                    "representation": rep,
                    "classifier": "svm",
                    "setting": setting,
                    "status": state
                })

    with (OUT / "RUN_MANIFEST.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(records[0].keys())
        )
        writer.writeheader()
        writer.writerows(records)

    return records


total = 40 * len(REPS) * len(SETTINGS)
completed = 0

print("=" * 60, flush=True)
print("SAM40 TRIAL-LEVEL NESTED LOSO", flush=True)
print("Total configurations:", total, flush=True)
print("Output:", OUT, flush=True)
print("=" * 60, flush=True)

for sid in range(1, 41):
    for rep in REPS:
        for setting in SETTINGS:

            tag = f"S{sid:02d}_{rep}_svm_{setting}"
            folder = OUT / tag

            if valid(folder, sid):
                completed += 1
                print(
                    f"SKIP [{completed}/{total}] {tag}",
                    flush=True
                )
                continue

            print(
                f"START [{completed+1}/{total}] {tag}",
                flush=True
            )

            log_path = LOG / f"{tag}.log"

            cmd = [
                sys.executable,
                str(TARGET),
                "--outer-subject", str(sid),
                "--representation", rep,
                "--setting", setting,
                "--overwrite"
            ]

            with log_path.open("w", encoding="utf-8") as log:
                result = subprocess.run(
                    cmd,
                    cwd=ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT
                )

            if result.returncode != 0 or not valid(folder, sid):
                print(f"\nFAILED: {tag}", flush=True)
                print("Log:", log_path, flush=True)

                if log_path.exists():
                    lines = log_path.read_text(
                        encoding="utf-8",
                        errors="replace"
                    ).splitlines()
                    print("\n".join(lines[-60:]), flush=True)

                write_manifest()
                sys.exit(1)

            completed += 1
            print(
                f"COMPLETE [{completed}/{total}] {tag}",
                flush=True
            )

            write_manifest()

records = write_manifest()

print("\n" + "=" * 60, flush=True)
print("FORMAL EXPERIMENT FINISHED", flush=True)
print("Completed:", sum(
    r["status"] == "COMPLETE" for r in records
), "/", total, flush=True)
print("Manifest:", OUT / "RUN_MANIFEST.csv", flush=True)
print("=" * 60, flush=True)

if not all(r["status"] == "COMPLETE" for r in records):
    sys.exit(1)
