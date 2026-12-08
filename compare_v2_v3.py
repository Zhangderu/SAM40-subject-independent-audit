from pathlib import Path
import pandas as pd
import numpy as np

V2 = Path("classification_outputs/day7_full_loso/partials")
V3 = Path("classification_outputs/day7_trial_inner_loso/partials")
OUT = Path("classification_outputs/day7_trial_inner_loso/paired_comparison")
OUT.mkdir(parents=True, exist_ok=True)

REPS = ["time", "frequency", "time_frequency"]
SETTINGS = ["raw", "pca64"]

metric_rows = []
prediction_rows = []

for sid in range(1, 41):
    for rep in REPS:
        for setting in SETTINGS:

            tag = f"S{sid:02d}_{rep}_svm_{setting}"

            v2m = pd.read_csv(V2 / f"{tag}_metrics.csv")
            v3m = pd.read_csv(V3 / f"{tag}_metrics.csv")

            assert len(v2m) == 1 and len(v3m) == 1

            a = v2m.iloc[0]
            b = v3m.iloc[0]

            row = {
                "subject": f"S{sid:02d}",
                "representation": rep,
                "setting": setting,
                "C_v2": float(a["selected_C"]),
                "C_v3": float(b["selected_C"]),
                "C_changed": not np.isclose(
                    float(a["selected_C"]),
                    float(b["selected_C"])
                )
            }

            for metric in [
                "trial_macro_f1",
                "trial_auroc",
                "trial_accuracy",
                "trial_balanced_accuracy"
            ]:
                x = float(a[metric])
                y = float(b[metric])

                row[f"{metric}_v2"] = x
                row[f"{metric}_v3"] = y
                row[f"{metric}_diff"] = y - x

            metric_rows.append(row)

            # Trial-level paired predictions
            p2 = pd.read_csv(
                V2 / f"{tag}_trial_predictions.csv"
            )
            p3 = pd.read_csv(
                V3 / f"{tag}_trial_predictions.csv"
            )

            keys = ["subject_id", "task", "trial", "trial_id"]

            assert len(p2) == 12 and len(p3) == 12
            assert not p2.duplicated(keys).any()
            assert not p3.duplicated(keys).any()

            merged = p2.merge(
                p3,
                on=keys,
                suffixes=("_v2", "_v3"),
                validate="one_to_one"
            )

            assert len(merged) == 12

            for _, r in merged.iterrows():
                assert r["true_label_v2"] == r["true_label_v3"]

                prediction_rows.append({
                    "subject": f"S{sid:02d}",
                    "representation": rep,
                    "setting": setting,
                    "task": r["task"],
                    "trial": r["trial"],
                    "trial_id": r["trial_id"],
                    "true_label": r["true_label_v2"],
                    "prediction_v2": r["predicted_label_v2"],
                    "prediction_v3": r["predicted_label_v3"],
                    "prediction_agreement":
                        r["predicted_label_v2"] ==
                        r["predicted_label_v3"],
                    "score_v2": r["aggregation_value_v2"],
                    "score_v3": r["aggregation_value_v3"],
                    "score_diff":
                        r["aggregation_value_v3"] -
                        r["aggregation_value_v2"]
                })

metrics = pd.DataFrame(metric_rows)
predictions = pd.DataFrame(prediction_rows)

assert len(metrics) == 240
assert len(predictions) == 2880

metrics.to_csv(
    OUT / "V2_V3_PAIRED_METRICS.csv", index=False
)
predictions.to_csv(
    OUT / "V2_V3_PAIRED_TRIAL_PREDICTIONS.csv", index=False
)

print("\n========== V2 vs V3 ==========")
print("Paired configurations:", len(metrics))
print("Paired Trial predictions:", len(predictions))

print("\n===== C SELECTION =====")
print(metrics.groupby(
    ["representation", "setting"]
)["C_changed"].agg(["sum", "count"]))

print("\n===== PERFORMANCE DIFFERENCES (V3 - V2) =====")
for metric in ["trial_macro_f1", "trial_auroc"]:
    print(f"\n{metric}")
    print(metrics.groupby(
        ["representation", "setting"]
    )[f"{metric}_diff"].agg(
        ["mean", "median", "std", "min", "max"]
    ).round(5))

print("\n===== PREDICTION AGREEMENT =====")
print(predictions.groupby(
    ["representation", "setting"]
)["prediction_agreement"].mean().round(4))

print("\n===== SCORE DIFFERENCE =====")
print(predictions.groupby(
    ["representation", "setting"]
)["score_diff"].agg(
    ["mean", "std", "min", "max"]
).round(6))

print("\nOUTPUT:", OUT)
print("COMPARISON COMPLETE")
