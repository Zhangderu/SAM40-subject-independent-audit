"""Explicit subject-first LOSO split construction and leakage checks."""
from __future__ import annotations
from collections import Counter

def assign_trials_for_fold(trials, test_subject: int):
    """Return trial records before any window extraction; use this in future LOSO training.

    This deliberately accepts TrialRecord objects rather than window rows so the
    split is fixed at subject/trial level before segmentation is invoked.
    """
    train=[r for r in trials if r.subject_id != test_subject]
    test=[r for r in trials if r.subject_id == test_subject]
    if {r.subject_id for r in train} & {r.subject_id for r in test}:
        raise AssertionError("Subject leakage while assigning trials")
    return train,test

def make_loso_audit(rows: list[dict]) -> list[dict]:
    subjects=sorted({int(r["subject_id"]) for r in rows}); out=[]
    for test in subjects:
        testrows=[r for r in rows if int(r["subject_id"])==test]
        trainrows=[r for r in rows if int(r["subject_id"])!=test]
        train_sub={int(r["subject_id"]) for r in trainrows}; test_sub={int(r["subject_id"]) for r in testrows}
        train_trials={r["trial_id"] for r in trainrows}; test_trials={r["trial_id"] for r in testrows}
        train_files={r["source_file"] for r in trainrows}; test_files={r["source_file"] for r in testrows}
        out.append({"fold":test,"test_subject":f"S{test:02d}","train_subjects":"|".join(f"S{x:02d}" for x in train_sub),
                    "n_train_subjects":len(train_sub),"n_test_subjects":len(test_sub),"train_windows":len(trainrows),"test_windows":len(testrows),
                    "subject_leakage":len(train_sub & test_sub),"trial_leakage":len(train_trials & test_trials),"source_file_leakage":len(train_files & test_files),
                    "window_leakage":len({r["window_id"] for r in trainrows}&{r["window_id"] for r in testrows}),
                    "status":"PASS" if not (train_sub&test_sub or train_trials&test_trials or train_files&test_files) else "FAIL"})
    return out
