"""
Revision M4: leakage-free re-evaluation of the TF-IDF + SVM baseline.

In run_all_v2.py the SVM is trained on a seeded 80 % split of the pool, but the
evaluation sample is drawn from the *whole* pool independently of that split,
so most evaluated rows were also training rows.

This script
  1. rebuilds each pool exactly as run_all_v2.py did (same loaders, filters, seed)
     and checks that the evaluation sample matches the stored per-row results;
  2. reproduces the original SVM and reports how many evaluated rows were in
     its training split, with accuracy on seen vs unseen rows;
  3. reports leakage-free accuracy:
       - holdout: rows of the evaluation sample that were NOT in the original 80 % split
       - cv5:     5-fold stratified out-of-fold predictions for every pool row,
                  scored on the same evaluation sample as the other models.

Pools are written to major-revision/analysis/svm/pools (the original
experiments/data/processed is not touched).

Usage: python svm_reeval.py
"""
from __future__ import annotations

import importlib.util
import json
import random
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments"
FINAL = ROOT / "results" / "final"
OUT = ROOT / "major-revision" / "analysis" / "svm"
SEED = 42

sys.argv = [sys.argv[0]]
spec = importlib.util.spec_from_file_location("run_all_v2", EXP / "run_all_v2.py")
m = importlib.util.module_from_spec(spec)
sys.modules["run_all_v2"] = m
spec.loader.exec_module(m)

# Same configuration as main() in run_all_v2.py (defaults: seed 42, min_len 10,
# n_gwangmyeong 0, n_chungnam_* 3000, domain filter on for Chungnam).
# Note: in the original code the "filtered" Gwangmyeong run uses domain_filter=False
# and the "full" run uses domain_filter=True.
CONFIGS = [
    ("gwangmyeong_filtered", "gwangmyeong_complaints.csv",       0,    False),
    ("gwangmyeong_full",     "gwangmyeong_complaints.csv",       0,    True),
    ("chungnam_electronic",  "chungnam_elec_complaints.csv",     3000, True),
    ("chungnam_sinmungo",    "chungnam_sinmungo_complaints.csv", 3000, True),
]


def make_svm() -> Pipeline:
    # identical to SVMBaseline in run_all_v2.py
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4),
                                  max_features=50_000, sublinear_tf=True)),
        ("clf", LinearSVC(max_iter=2000, C=1.0)),
    ])


def scores(y_true, y_pred) -> dict:
    return {"n": int(len(y_true)),
            "acc": round(float(accuracy_score(y_true, y_pred)), 4),
            "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
            "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4)}


def main() -> None:
    pools_dir = OUT / "pools"
    m.prepare_data(EXP / "data" / "raw", pools_dir)
    results = {}

    for name, fname, n_samp, dom in CONFIGS:
        pool = m.load_processed(pools_dir / fname, 10, dom)
        texts = pool["complaint_text"].tolist()
        labels = [m.norm(d) for d in pool["assigned_dept"].tolist()]
        sample = m.sample_pool(pool, n_samp, SEED)
        stored = pd.read_csv(FINAL / name / "results_with_judge.csv", encoding="utf-8-sig")

        # 1. sample identity check
        same_ids = sample["row_id"].astype(str).tolist() == stored["row_id"].astype(str).tolist()
        same_txt = all(str(a)[:100] == str(b)[:100] for a, b in
                       zip(sample["complaint_text"], stored["complaint_excerpt"]))
        pos = {rid: i for i, rid in enumerate(pool["row_id"].astype(str))}
        s_idx = [pos[r] for r in sample["row_id"].astype(str)]
        y_s = [labels[i] for i in s_idx]

        # 2. reproduce original split
        idx = list(range(len(pool)))
        random.Random(SEED).shuffle(idx)
        cut = int(len(pool) * 0.8)
        train = set(idx[:cut])
        orig = make_svm().fit([texts[i] for i in idx[:cut]], [labels[i] for i in idx[:cut]])
        p_orig = [m.norm(p) for p in orig.predict([texts[i] for i in s_idx])]
        reproduced = float(np.mean([a == str(b) for a, b in zip(p_orig, stored["tfidf_svm_norm"])]))
        seen = np.array([i in train for i in s_idx])
        y_arr, p_arr = np.array(y_s), np.array(p_orig)

        # 3a. holdout (unseen rows only)
        # 3b. 5-fold stratified CV, out-of-fold predictions
        oof = np.empty(len(pool), dtype=object)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        lab_arr = np.array(labels)
        for tr, te in skf.split(texts, lab_arr):
            mdl = make_svm().fit([texts[i] for i in tr], lab_arr[tr])
            oof[te] = mdl.predict([texts[i] for i in te])
        p_cv = [m.norm(oof[i]) for i in s_idx]

        results[name] = {
            "pool_n": len(pool), "eval_n": len(sample), "n_classes_pool": len(set(labels)),
            "sample_matches_stored_ids": same_ids, "sample_matches_stored_text": same_txt,
            "original_predictions_reproduced": round(reproduced, 4),
            "eval_rows_in_train_split": int(seen.sum()),
            "eval_rows_in_train_split_pct": round(float(seen.mean()), 4),
            "original_as_reported": scores(y_s, p_orig),
            "original_on_seen_rows": scores(y_arr[seen], p_arr[seen]),
            "holdout_unseen_rows": scores(y_arr[~seen], p_arr[~seen]),
            "cv5_out_of_fold_on_eval_sample": scores(y_s, p_cv),
            "majority_class_on_eval_sample": scores(y_s, [max(set(labels), key=labels.count)] * len(y_s)),
        }
        pd.DataFrame({"row_id": sample["row_id"], "gt_norm": y_s,
                      "svm_original": p_orig, "in_train_split": seen,
                      "svm_cv5_oof": p_cv}).to_csv(OUT / f"{name}_svm_predictions.csv",
                                                   index=False, encoding="utf-8-sig")
        print(name, json.dumps(results[name], ensure_ascii=False, indent=1), flush=True)

    (OUT / "svm_reeval_summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
