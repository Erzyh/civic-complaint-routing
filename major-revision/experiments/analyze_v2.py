"""
Plan B scoring. Reads the frozen routes (analysis/v2/<corpus>_routes.csv), the
label map (ontology/label_map.csv) and, if present, judge verdicts
(analysis/v2/judgments/<model>.jsonl), and writes analysis/v2/v2_tables.md.

Scoring level: 광명 = unit, 충남 = 2023 실·국/기관 group (see label_map_v2.py).
Rows whose label is unmapped are excluded and counted. DEFER counts as wrong
in "all rows" accuracy and is reported separately as coverage.

Systems: S0 majority, S2 ontology only, S3 pure LLM, S4 ontology + LLM,
consensus tiers (S2 = S3, S2 = S4, S3 = S4).

Usage:
  python analyze_v2.py                 # Tier 1 (+ Tier 2 if judgments exist)
  python analyze_v2.py --make-judge-tasks   # write judge tasks for discordant predictions
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score, recall_score

HERE = Path(__file__).resolve().parent
sys.argv_saved = sys.argv
sys.argv = [sys.argv[0]]
import route_v2 as R            # noqa: E402
import label_map_v2 as L        # noqa: E402
sys.argv = sys.argv_saved

V2 = R.MR / "analysis" / "v2"
JUDGES = ["meta-llama/Llama-3.3-70B-Instruct-Turbo", "openai/gpt-oss-120b"]
B_BOOT, SEED = 2000, 42
SYSTEMS = ["s0", "s2", "s3", "s4"]   # s0 = majority unit of the scored labels


def to_eval(unit_id: str, gov: str) -> str:
    if not isinstance(unit_id, str) or unit_id in ("", R.DEFER):
        return R.DEFER
    return unit_id if gov == "gwangmyeong" else L.cn_group_of_unit(unit_id)


def unit_display(unit_id: str) -> str:
    if "|" in unit_id:
        p, n = unit_id.split("|", 1)
        return f"{n} ({p})"
    return unit_id


def load(corpus: str) -> pd.DataFrame:
    gov = R.CORPORA[corpus][0]
    routes = pd.read_csv(V2 / f"{corpus}_routes.csv", encoding="utf-8-sig")
    lm = pd.read_csv(R.MR / "ontology" / "label_map.csv", encoding="utf-8-sig")
    lm = lm[lm.corpus == corpus][["row_id", "raw", "eval_unit"]]
    df = routes.merge(lm, on="row_id", how="left")
    df["eval_unit"] = df["eval_unit"].fillna("")
    for s in SYSTEMS:
        if s in df:
            df[s + "_eval"] = [to_eval(u, gov) for u in df[s]]
    # majority baseline: most frequent evaluation unit among mapped labels (already an evaluation unit)
    maj = df.loc[df.eval_unit != "", "eval_unit"].mode()[0]
    df["s0"] = maj
    df["s0_eval"] = maj
    df["gov"] = gov
    return df


def verdicts(model: str) -> dict:
    p = V2 / "judgments" / (re.sub(r"[^\w.-]", "_", model) + ".jsonl")
    out = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            out[r["task_id"]] = r["verdict"]
    return out


def ci(x, rng):
    if len(x) == 0:
        return [None, None]
    idx = rng.integers(0, len(x), size=(B_BOOT, len(x)))
    m = x[idx].mean(axis=1)
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def make_judge_tasks() -> None:
    """Judge every (row, predicted unit) whose evaluation unit differs from the label's."""
    stored = {c: pd.read_csv(R.FINAL / c / "results_with_judge.csv", encoding="utf-8-sig",
                             usecols=["row_id", "complaint_excerpt"]) for c in R.CORPORA}
    rows = []
    for c in R.CORPORA:
        df = load(c).merge(stored[c], on="row_id")
        df = df[df.eval_unit != ""]
        for r in df.itertuples():
            for s in SYSTEMS:
                u, e = getattr(r, s, None), getattr(r, s + "_eval", None)
                if isinstance(u, str) and u != R.DEFER and e != r.eval_unit:
                    rows.append({"corpus": c, "row_id": r.row_id, "gt": r.raw,
                                 "cand": unit_display(u), "text": r.complaint_excerpt})
    t = pd.DataFrame(rows).drop_duplicates(["corpus", "row_id", "cand"])
    t["task_id"] = t["corpus"] + "|" + t["row_id"] + "|" + t["cand"]
    t.to_csv(V2 / "judge_tasks.csv", index=False, encoding="utf-8-sig")
    print("judge tasks:", len(t), t.groupby("corpus").size().to_dict())


UNITS_BY_ID = {}


def _load_units_by_id() -> None:
    for v in R.load_index():
        UNITS_BY_ID[v["file"]] = {u["id"]: u for u in R.load_units(v["file"])}


def main() -> None:
    _load_units_by_id()
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-judge-tasks", action="store_true")
    args = ap.parse_args()
    if args.make_judge_tasks:
        return make_judge_tasks()

    rng = np.random.default_rng(SEED)
    va, vb = (verdicts(m) for m in JUDGES)
    have_judges = bool(va) and bool(vb)
    L_ = ["# Plan B results", "",
          f"Judges: {', '.join(JUDGES)} ({'present' if have_judges else 'not yet run — Tier 1 only'})", ""]
    summary = {}
    for c in R.CORPORA:
        df = load(c)
        n_all = len(df)
        df = df[df.eval_unit != ""].copy()
        gt = df["eval_unit"].to_numpy()
        maj = pd.Series(gt).mode()[0]
        res = {"n_rows": n_all, "n_scored": len(df), "majority_unit": maj,
               "majority_acc": round(float((gt == maj).mean()), 4), "systems": {}}
        correct = {}
        for s in SYSTEMS:
            if s + "_eval" not in df:
                continue
            pred = df[s + "_eval"].to_numpy()
            match = pred == gt
            adj = match.copy()
            if have_judges:
                for i, r in enumerate(df.itertuples()):
                    if not match[i] and pred[i] != R.DEFER:
                        k = f"{c}|{r.row_id}|{unit_display(getattr(r, s))}"
                        adj[i] = va.get(k) is True and vb.get(k) is True
            correct[s] = adj
            ans = pred != R.DEFER
            labels = sorted(set(gt))
            res["systems"][s] = {
                                 "macro_f1": round(float(f1_score(gt, pred, labels=labels, average="macro", zero_division=0)), 4),
                                 "weighted_f1": round(float(f1_score(gt, pred, labels=labels, average="weighted", zero_division=0)), 4),
                                 "balanced_acc": round(float(recall_score(gt, pred, labels=labels, average="macro", zero_division=0)), 4),
                                 "n_units_ever_correct": int(len(set(gt[match]))),"coverage": round(float(ans.mean()), 4),
                                 "string_acc": round(float(match.mean()), 4),
                                 "string_acc_ci": ci(match.astype(float), rng),
                                 "adjusted_acc": round(float(adj.mean()), 4) if have_judges else None,
                                 "adjusted_ci": ci(adj.astype(float), rng) if have_judges else None,
                                 "acc_on_answered": round(float(match[ans].mean()), 4) if ans.any() else None}
        pairs = {}
        for a, b in (("s4", "s3"), ("s4", "s2"), ("s4", "s0"), ("s3", "s2")):
            if a in correct and b in correct:
                x, y = correct[a], correct[b]
                b01, b10 = int((x & ~y).sum()), int((~x & y).sum())
                d = x.astype(float) - y.astype(float)
                pairs[f"{a}_vs_{b}"] = {"a_only": b01, "b_only": b10,
                                        "p_exact": float(binomtest(b01, b01 + b10).pvalue) if b01 + b10 else 1.0,
                                        "diff": round(float(d.mean()), 4), "diff_ci": ci(d, rng)}
        res["paired"] = pairs
        top_units = pd.Series(gt).value_counts().head(10)
        res["per_unit_recall"] = {u: {"n": int(n), **{s: round(float((df[s + "_eval"].to_numpy()[gt == u] == u).mean()), 3)
                                                     for s in SYSTEMS if s + "_eval" in df}}
                                  for u, n in top_units.items()}
        if "s4_eval" in df:
            wrong = df[(df["s4_eval"] != df["eval_unit"])]
            conf = wrong.groupby(["eval_unit", "s4_eval"]).size().sort_values(ascending=False).head(8)
            res["s4_top_confusions"] = {f"{a} -> {b}": int(n) for (a, b), n in conf.items()}
            if "s4_clause" in df:
                ok = 0; tot = 0
                for r in df.itertuples():
                    if isinstance(r.s4, str) and r.s4 != R.DEFER:
                        tot += 1
                        try:
                            ok += 1 <= int(float(r.s4_clause)) <= len(UNITS_BY_ID[r.ver][r.s4]["clauses"])
                        except (ValueError, TypeError, KeyError):
                            pass
                res["s4_clause_valid_rate"] = round(ok / tot, 4) if tot else None
        cons = {}
        for a, b in (("s2", "s3"), ("s2", "s4"), ("s3", "s4")):
            if a + "_eval" in df and b + "_eval" in df:
                agree = (df[a + "_eval"] == df[b + "_eval"]).to_numpy() & (df[a + "_eval"] != R.DEFER).to_numpy()
                cons[f"{a}={b}"] = {"coverage": round(float(agree.mean()), 4),
                                    "acc": round(float(correct[a][agree].mean()), 4) if agree.any() else None,
                                    "acc_ci": ci(correct[a][agree].astype(float), rng) if agree.any() else None}
        res["consensus"] = cons
        summary[c] = res

        L_ += [f"## {c} (scored {res['n_scored']}/{res['n_rows']}; majority {maj}: {res['majority_acc']}; {len(set(gt))} label units)", "",
               "| System | Coverage | String acc [CI] | Adjusted acc [CI] | Macro F1 | Weighted F1 | Balanced acc | Units ever correct |",
               "|---|---|---|---|---|---|---|---|"]
        for s, v in res["systems"].items():
            L_.append(f"| {s} | {v['coverage']:.1%} | {v['string_acc']} {v['string_acc_ci']} | "
                      f"{v['adjusted_acc']} {v['adjusted_ci']} | {v['macro_f1']} | {v['weighted_f1']} | "
                      f"{v['balanced_acc']} | {v['n_units_ever_correct']} |")
        L_ += ["", "| Top label units | n | " + " | ".join(k for k in SYSTEMS) + " |", "|---|---|" + "---|" * len(SYSTEMS)]
        for u, v in res["per_unit_recall"].items():
            L_.append(f"| {u} | {v['n']} | " + " | ".join(str(v.get(k, '')) for k in SYSTEMS) + " |")
        if "s4_top_confusions" in res:
            L_ += ["", f"S4 clause citation valid: {res.get('s4_clause_valid_rate')}", "", "| S4 top confusions (label -> predicted) | n |", "|---|---|"]
            L_ += [f"| {k} | {v} |" for k, v in res["s4_top_confusions"].items()]
        L_ += ["", "| Pair | A only | B only | p | Diff [CI] |", "|---|---|---|---|---|"]
        for k, v in pairs.items():
            L_.append(f"| {k} | {v['a_only']} | {v['b_only']} | {v['p_exact']:.2e} | {v['diff']:+.4f} {v['diff_ci']} |")
        L_ += ["", "| Consensus | Coverage | Acc [CI] |", "|---|---|---|"]
        for k, v in cons.items():
            L_.append(f"| {k} | {v['coverage']:.1%} | {v['acc']} {v['acc_ci']} |")
        L_.append("")
    (V2 / "v2_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (V2 / "v2_tables.md").write_text("\n".join(L_), encoding="utf-8")
    print("\n".join(L_))


if __name__ == "__main__":
    main()
