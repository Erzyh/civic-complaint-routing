"""
Revision M6: agreement between the human adjudication study and the LLM judges.

The 30 human-evaluation pairs (complaint, operational label, proposed label)
are taken exactly as shown to the raters (researcher key + blinded sheet),
judged by the same judge prompt used in rejudge.py, and compared with the
seven raters' decoded choices.

Outputs (major-revision/analysis/m6/):
  judge_<model>.jsonl        cached verdicts on the 30 pairs
  m6_cases.csv               per-case human votes, majority, judge verdicts, flags
  m6_summary.json / .md      counts, Fleiss kappa, human-vs-judge agreement

Usage: python m6_human_vs_judges.py
"""
from __future__ import annotations

import html
import importlib.util
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HE = ROOT / "results" / "human_evaluation"
OUT = ROOT / "major-revision" / "analysis" / "m6"
JUDGES = [("together", "meta-llama/Llama-3.3-70B-Instruct-Turbo"),
          ("together", "openai/gpt-oss-120b")]
GENERAL = "종합민원실"

sys.argv = [sys.argv[0]]
spec = importlib.util.spec_from_file_location("rejudge", HERE / "rejudge.py")
rj = importlib.util.module_from_spec(spec)
sys.modules["rejudge"] = rj
spec.loader.exec_module(rj)
spec2 = importlib.util.spec_from_file_location("run_all_v2", ROOT / "experiments" / "run_all_v2.py")
ra = importlib.util.module_from_spec(spec2)
sys.modules["run_all_v2"] = ra
spec2.loader.exec_module(ra)


def fleiss_kappa(counts: np.ndarray) -> float:
    """counts: (n_items, n_categories), each row sums to the number of raters."""
    n = counts.sum(axis=1)[0]
    p_j = counts.sum(axis=0) / counts.sum()
    P_i = ((counts ** 2).sum(axis=1) - n) / (n * (n - 1))
    P_bar, P_e = P_i.mean(), (p_j ** 2).sum()
    return float((P_bar - P_e) / (1 - P_e))


def load_cases() -> pd.DataFrame:
    key = pd.read_csv(HE / "human_eval_researcher_key_n30.csv", encoding="utf-8-sig")
    blind = pd.read_csv(HE / "human_eval_blinded_for_raters_n30.csv", encoding="utf-8-sig")
    form = pd.read_csv(HE / "민원 배정 타당성 동료평가 (학술연구)(응답) - 설문지 응답 시트1.csv",
                       encoding="utf-8-sig")
    case_cols = [c for c in form.columns if "사례" in c]
    assert len(case_cols) == 30 and len(form) == 7
    df = blind[["case_index", "row_id", "complaint_excerpt", "dept_label_A", "dept_label_B"]].merge(
        key[["case_index", "operational_dept_ground_truth_eval", "proposed_dept_proposed_pred_norm",
             "which_side_is_operational"]], on="case_index")
    df = df.rename(columns={"operational_dept_ground_truth_eval": "operational",
                            "proposed_dept_proposed_pred_norm": "proposed",
                            "which_side_is_operational": "op_side"})
    df["text"] = df["complaint_excerpt"].astype(str).map(lambda s: html.unescape(s).strip())
    votes = {"operational": [], "proposed": [], "indeterminate": []}
    for _, r in df.iterrows():
        col = next(c for c in case_cols if re.search(rf"사례 {r.case_index} / 30", c))
        c = Counter()
        for ans in form[col]:
            if ans.startswith("판정"):
                c["indeterminate"] += 1
            else:
                side = "A" if ans.startswith("A") else "B"
                c["operational" if side == r.op_side else "proposed"] += 1
        for k in votes:
            votes[k].append(c[k])
    for k, v in votes.items():
        df[f"votes_{k}"] = v
    return df


def majority(r) -> str:
    v = {"operational": r.votes_operational, "proposed": r.votes_proposed,
         "indeterminate": r.votes_indeterminate}
    top = max(v.values())
    winners = [k for k, x in v.items() if x == top]
    return winners[0] if len(winners) == 1 else "tie"


def judge_all(df: pd.DataFrame) -> pd.DataFrame:
    OUT.mkdir(parents=True, exist_ok=True)
    for backend, model in JUDGES:
        path = OUT / ("judge_" + re.sub(r"[^\w.-]", "_", model) + ".jsonl")
        cache = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                cache[rec["case_index"]] = rec
        with path.open("a", encoding="utf-8") as f:
            for r in df.itertuples():
                if r.case_index in cache and cache[r.case_index].get("parse_ok"):
                    continue
                res = rj.call_judge(backend, model, rj.build_prompt(r.text, r.operational, r.proposed))
                rec = {"case_index": int(r.case_index), "model": model, **res}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cache[r.case_index] = rec
        df[f"judge_{model.split('/')[-1]}"] = df["case_index"].map(lambda i: cache[i]["verdict"])
    return df


def main() -> None:
    df = load_cases()
    df["human_majority"] = df.apply(majority, axis=1)
    df["flag_same_family"] = df["operational"].map(ra.norm) == df["proposed"].map(ra.norm)
    df["flag_proposed_general"] = df["proposed"] == GENERAL
    df = judge_all(df)
    jcols = [c for c in df.columns if c.startswith("judge_")]
    df["judge_unanimous"] = df[jcols].apply(lambda r: all(v is True for v in r), axis=1)

    counts = df[["votes_operational", "votes_proposed", "votes_indeterminate"]].to_numpy()
    s = {
        "n_cases": len(df), "n_ratings": int(counts.sum()),
        "totals": {"operational": int(counts[:, 0].sum()), "proposed": int(counts[:, 1].sum()),
                   "indeterminate": int(counts[:, 2].sum())},
        "fleiss_kappa_3cat": round(fleiss_kappa(counts), 4),
        "human_majority_counts": df["human_majority"].value_counts().to_dict(),
        "flags": {"same_department_family_after_normalisation": int(df.flag_same_family.sum()),
                  "proposed_is_general_office": int(df.flag_proposed_general.sum())},
    }
    # agreement on cases with a clear human majority between operational and proposed
    clear = df["human_majority"].isin(["operational", "proposed"])
    h = (df.loc[clear, "human_majority"] == "proposed").astype(int)
    agree = {}
    for c in jcols + ["judge_unanimous"]:
        j = df.loc[clear, c].map(lambda v: 1 if v is True else 0)
        agree[c] = {"n": int(clear.sum()),
                    "percent_agreement": round(float((h == j).mean()), 4),
                    "cohen_kappa": round(float(cohen_kappa_score(h, j)), 4) if h.nunique() > 1 and j.nunique() > 1 else None,
                    "judge_says_proposed": int(j.sum()), "humans_say_proposed": int(h.sum()),
                    "both_proposed": int(((h == 1) & (j == 1)).sum()),
                    "both_operational": int(((h == 0) & (j == 0)).sum())}
    s["human_vs_judge_on_clear_majority"] = agree
    # human preference by subgroup
    sub = {}
    for name, mask in {"all": pd.Series(True, index=df.index),
                       "proposed_general_office": df.flag_proposed_general,
                       "same_family": df.flag_same_family,
                       "other": ~df.flag_proposed_general & ~df.flag_same_family}.items():
        c = counts[mask.to_numpy()]
        sub[name] = {"cases": int(mask.sum()), "operational": int(c[:, 0].sum()),
                     "proposed": int(c[:, 1].sum()), "indeterminate": int(c[:, 2].sum())}
    s["votes_by_subgroup"] = sub

    df.drop(columns=["complaint_excerpt"]).to_csv(OUT / "m6_cases.csv", index=False, encoding="utf-8-sig")
    (OUT / "m6_summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(s, ensure_ascii=False, indent=2))
    print(df[["case_index", "operational", "proposed", "votes_operational", "votes_proposed",
              "votes_indeterminate", "human_majority", *jcols]].to_string())


if __name__ == "__main__":
    main()
