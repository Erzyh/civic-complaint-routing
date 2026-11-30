"""
TF-IDF + SVM baseline on the Plan B label scheme (official units / 2023 bureaus).

Same model as run_all_v2.SVMBaseline. Every pool row's label is mapped with the
same name-only rules as label_map_v2.py; unmapped rows are dropped. Out-of-fold
predictions from 5-fold stratified CV are scored on the same evaluation rows as
the other systems (label_map.csv), so no evaluated row is ever in its own
training fold. Output: analysis/v2/svm_v2_summary.json
"""
from __future__ import annotations

import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import StratifiedKFold

sys.argv = [sys.argv[0]]
import route_v2 as R          # noqa: E402
import label_map_v2 as L      # noqa: E402
import build_ontology as B    # noqa: E402
import svm_reeval as S        # noqa: E402  (make_svm, SEED)

warnings.filterwarnings("ignore")


def main() -> None:
    idx = R.load_index()
    cache = {}
    lm = pd.read_csv(R.MR / "ontology" / "label_map.csv", encoding="utf-8-sig")
    out = {}
    for corpus, (gov, pool_file) in R.CORPORA.items():
        ra = sys.modules["run_all_v2"]
        pool = ra.load_processed(R.POOLS / pool_file, 10, corpus != "gwangmyeong_filtered")
        labels = []
        for r in pool.to_dict("records"):
            if gov == "gwangmyeong":
                v = R.version_for(gov, R.ref_date(r), idx)
                if v not in cache:
                    cache[v] = R.load_units(v) if v else []
                labels.append(B.map_label(r["assigned_dept"], cache[v])[0] if v else "")
            else:
                labels.append(L.cn_group_of_label(r["assigned_dept"])[0])
        pool["y"] = labels
        pool = pool[pool.y != ""].reset_index(drop=True)
        y = pool["y"].to_numpy()
        # classes with a single example cannot be stratified; they stay in training folds only
        vc = pd.Series(y).value_counts()
        strat = np.where(pd.Series(y).map(vc).to_numpy() >= 5, y, "__rare__")
        oof = np.empty(len(pool), dtype=object)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=S.SEED).split(pool, strat):
            m = S.make_svm().fit(pool["complaint_text"].iloc[tr], y[tr])
            oof[te] = m.predict(pool["complaint_text"].iloc[te])
        pred = dict(zip(pool["row_id"], oof))
        ev = lm[(lm.corpus == corpus) & lm.eval_unit.notna() & (lm.eval_unit != "")]
        gt = ev["eval_unit"].to_numpy()
        p = np.array([pred.get(r, "") for r in ev["row_id"]])
        labs = sorted(set(gt))
        out[corpus] = {"pool_mapped": len(pool), "eval_n": len(ev), "missing_pred": int((p == "").sum()),
                       "acc_cv5": round(float((p == gt).mean()), 4),
                       "macro_f1_cv5": round(float(f1_score(gt, p, labels=labs, average="macro", zero_division=0)), 4),
                       "balanced_acc_cv5": round(float(recall_score(gt, p, labels=labs, average="macro", zero_division=0)), 4)}
        print(corpus, out[corpus], flush=True)
    (R.MR / "analysis" / "v2" / "svm_v2_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                                  encoding="utf-8")


if __name__ == "__main__":
    main()
