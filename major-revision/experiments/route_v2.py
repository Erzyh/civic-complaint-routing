"""
Plan B routers on the statute-grounded ontology (see ontology/PROTOCOL.md).

  S2  ontology only  : char n-gram TF-IDF similarity between the complaint
                       (text + stored Visible_Clue) and each unit's 분장사무
                       clauses; top unit, or "DEFER" if the best score is 0
  S3  pure LLM       : LLM picks a unit from the unit-name list only
  S4  ontology + LLM : LLM picks among the top-K S2 candidates, shown with their
                       verbatim 분장사무 clauses, and cites the clause it used

Inputs
  ontology/ontology_<gov>.json   {"units": [{"id","name","parent","clauses":[...]}]}
  analysis/svm/pools/*.csv       full complaint texts (same pools as the original runs)
  results/final/<corpus>/results_with_judge.csv   row ids, stored Visible_Clue
Outputs
  analysis/v2/<corpus>_routes.csv   (S2, S3, S4 predictions; no labels are read here)

Labels are NOT read by this script, so routing can be frozen before scoring.

Usage
  python route_v2.py --systems s2                 # CPU only
  python route_v2.py --systems s3,s4 --workers 8  # Together API
  python route_v2.py --systems s3,s4 --limit 5    # smoke test
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MR = ROOT / "major-revision"
FINAL = ROOT / "results" / "final"
POOLS = MR / "analysis" / "svm" / "pools"
OUT = MR / "analysis" / "v2"
ROUTER_MODEL = "Qwen/Qwen3.5-9B"   # open-weight, serverless on Together
THINKING = False                    # same setting for S3 and S4
TOP_K = 5
MAX_TEXT = 1500
DEFER = "DEFER"

CORPORA = {  # corpus -> (government, pool file)
    "gwangmyeong_filtered": ("gwangmyeong", "gwangmyeong_complaints.csv"),
    "gwangmyeong_full":     ("gwangmyeong", "gwangmyeong_complaints.csv"),
    "chungnam_electronic":  ("chungnam", "chungnam_elec_complaints.csv"),
    "chungnam_sinmungo":    ("chungnam", "chungnam_sinmungo_complaints.csv"),
}

spec = importlib.util.spec_from_file_location("rejudge", HERE / "rejudge.py")
rj = importlib.util.module_from_spec(spec)
sys.modules["rejudge"] = rj
spec.loader.exec_module(rj)

SYSTEM = "한국 지방자치단체 민원 배정 담당자. JSON만 출력."


def load_index() -> list:
    """ontology/versions/index.json: [{"file","gov","from","to"}] (dates inclusive, ISO)."""
    return json.loads((MR / "ontology" / "versions" / "index.json").read_text(encoding="utf-8"))


def load_units(ver_file: str) -> list:
    return json.loads((MR / "ontology" / "versions" / ver_file).read_text(encoding="utf-8"))["units"]


def ref_date(row) -> str:
    """Date used to pick the rule version in force: received date (광명) or 1 July of the sheet year (충남)."""
    if isinstance(row.get("received_at"), str) and re.match(r"20\d\d-\d\d-\d\d", row["received_at"]):
        return row["received_at"][:10]
    y = re.match(r"(20\d\d)", str(row.get("source_sheet", "")))
    return f"{y.group(1)}-07-01" if y else ""


def version_for(gov: str, date: str, index: list) -> str:
    for v in index:
        if v["gov"] == gov and v["from"] <= date <= v["to"]:
            return v["file"]
    return ""


def full_texts(corpus: str) -> pd.DataFrame:
    """Stored rows (row_id, Visible_Clue) joined with full complaint text from the pool."""
    gov, pool_file = CORPORA[corpus]
    stored = pd.read_csv(FINAL / corpus / "results_with_judge.csv", encoding="utf-8-sig",
                         usecols=["row_id", "visible_clue_json"])
    pool = pd.read_csv(POOLS / pool_file, encoding="utf-8-sig")
    pool["complaint_text"] = pool["complaint_text"].fillna("").astype(str)
    # row ids in the stored results are "<index after load_processed>_<source>"; rebuild them the same way
    ra_spec = importlib.util.spec_from_file_location("run_all_v2", ROOT / "experiments" / "run_all_v2.py")
    ra = sys.modules.get("run_all_v2")
    if ra is None:
        ra = importlib.util.module_from_spec(ra_spec)
        sys.modules["run_all_v2"] = ra
        saved, sys.argv = sys.argv, [sys.argv[0]]
        ra_spec.loader.exec_module(ra)
        sys.argv = saved
    dom = corpus != "gwangmyeong_filtered"   # same filter flags as run_all_v2.main()
    loaded = ra.load_processed(POOLS / pool_file, 10, dom)
    keep = ["row_id", "complaint_text"] + [c for c in ("received_at", "source_sheet") if c in loaded.columns]
    df = stored.merge(loaded[keep], on="row_id", how="left")
    assert df["complaint_text"].notna().all(), f"{corpus}: missing texts"
    return df


def clues(x) -> str:
    try:
        v = json.loads(x) if isinstance(x, str) else []
        return " ".join(map(str, v)) if isinstance(v, list) else ""
    except Exception:
        return ""


_KIWI = None


def nouns(text: str) -> list:
    """Content morphemes (nouns, roots, foreign words) via Kiwi; used for both clauses and complaints."""
    global _KIWI
    if _KIWI is None:
        from kiwipiepy import Kiwi
        _KIWI = Kiwi()
    return [t.form for t in _KIWI.tokenize(text) if t.tag in ("NNG", "NNP", "XR", "SL") and len(t.form) > 1]


class OntologyRetriever:
    """BM25 over each unit's statutory clauses (unit name + all 분장사무 items)."""
    def __init__(self, units: list):
        from rank_bm25 import BM25Okapi
        self.units = units
        self.bm25 = BM25Okapi([nouns(u["name"] + " " + " ".join(u["clauses"])) for u in units])

    def scores(self, text: str) -> np.ndarray:
        q = nouns(text)
        return np.asarray(self.bm25.get_scores(q)) if q else np.zeros(len(self.units))


def unit_list(units: list) -> str:
    return "\n".join(f"- {u['name']}" + (f" ({u['parent']})" if u.get("parent") else "") for u in units)


def parse_first_json(raw: str):
    """First JSON object in the reply (models sometimes add text or a second object after it)."""
    raw = re.sub(r"<think>[\s\S]*?</think>", "", raw or "")
    dec = json.JSONDecoder()
    for m in re.finditer(r"\{", raw):
        try:
            obj, _ = dec.raw_decode(raw[m.start():])
            if isinstance(obj, dict):
                return obj
        except ValueError:
            continue
    # truncated object (e.g. missing closing brace): recover the fields by pattern
    u = re.search(r'"unit"\s*:\s*"([^"]+)"', raw)
    if u:
        c = re.search(r'"clause"\s*:\s*"?(\d+)', raw)
        r = re.search(r'"reason"\s*:\s*"([^"]*)', raw)
        return {"unit": u.group(1), "clause": int(c.group(1)) if c else "",
                "reason": r.group(1) if r else "", "_recovered": True}
    return None


def ask(prompt: str) -> dict:
    """One Together call with the router model. Returns parsed JSON; on failure {"_error": ...}
    so that failed calls are visible (and can be retried) instead of silently becoming DEFER."""
    err = ""
    for _ in range(3):
        try:
            raw, usage = _req(prompt)
            data = parse_first_json(raw)
            if isinstance(data, dict):
                data["_usage"] = usage
                return data
            err = "parse_fail: " + raw[-200:]
        except PermissionError as e:
            return {"_error": str(e)[:200]}
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:150]}"
    return {"_error": err}


def _req(prompt: str):
    import requests, os, time
    key = os.environ.get("TOGETHER_API_KEY") or rj._env_file_key()
    for attempt in range(5):
        r = requests.post(rj.TOGETHER, headers={"Authorization": f"Bearer {key}"}, json={
            "model": ROUTER_MODEL, "temperature": 0.0, "seed": 42,
            "max_tokens": 12000 if THINKING else 600,
            "chat_template_kwargs": {"enable_thinking": THINKING},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        }, timeout=600)
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(min(60, 2 * 2 ** attempt))
            continue
        if r.status_code >= 400:
            raise PermissionError(r.text[:300])
        j = r.json()
        u = j.get("usage") or {}
        return j["choices"][0]["message"]["content"] or "", {"in": u.get("prompt_tokens"), "out": u.get("completion_tokens")}
    raise RuntimeError("rate limited")


def pick(name: str, units: list) -> str:
    """Map the LLM's answer to a unit id. Exact display name first, then longest contained name."""
    name = re.sub(r"\s+", " ", str(name or "")).strip()
    disp = {display(u): u["id"] for u in units}
    if name in disp:
        return disp[name]
    hits = [u for u in units if u["name"] == name]
    if len(hits) == 1:
        return hits[0]["id"]
    for d in sorted(disp, key=len, reverse=True):
        if d in name:
            return disp[d]
    for u in sorted(units, key=lambda u: len(u["name"]), reverse=True):
        if u["name"] in name and sum(x["name"] == u["name"] for x in units) == 1:
            return u["id"]
    # ignore parenthesised parts and spaces, e.g. "충청남도 감사위원회 (충청남도 감사위원회)"
    bare = lambda x: re.sub(r"\(.*?\)|\s", "", x)
    hits = [u for u in units if bare(u["name"]) and bare(u["name"]) == bare(name)]
    if len(hits) == 1:
        return hits[0]["id"]
    hits = [u for u in units if bare(u["name"]) and bare(u["name"]) in bare(name)]
    if len(hits) == 1:
        return hits[0]["id"]
    return DEFER


def display(u: dict) -> str:
    return f"{u['name']} ({u['parent']})" if u.get("parent") else u["name"]


def prompt_s3(text: str, units: list) -> str:
    return (f"아래 민원을 처리할 부서를 부서 목록에서 하나만 고르시오.\n\n"
            f"[부서 목록]\n{unit_list(units)}\n\n[민원]\n{text[:MAX_TEXT]}\n\n"
            '부서명은 목록에 적힌 표기(괄호 안 상위기관 포함)를 그대로 쓰시오. JSON 한 줄만 출력: {"unit": "도로과 (안전건설교통국)"} 형식')


def prompt_s4(text: str, cands: list) -> str:
    blocks = []
    for i, u in enumerate(cands, 1):
        cl = "\n".join(f"  ({j}) {c}" for j, c in enumerate(u["clauses"], 1))
        blocks.append(f"[후보 {i}] {u['name']}" + (f" ({u['parent']})" if u.get("parent") else "") + f"\n{cl}")
    return (f"아래 민원을 처리할 부서를 후보 중 하나로 고르시오. 각 후보에는 자치법규(행정기구 조례 시행규칙)의 "
            f"분장사무 조항이 원문 그대로 붙어 있다. 조항에 근거해 판단하고, 근거 조항 번호를 밝히시오.\n\n"
            + "\n\n".join(blocks) + f"\n\n[민원]\n{text[:MAX_TEXT]}\n\n"
            '부서명은 후보에 적힌 표기(괄호 안 상위기관 포함)를 그대로 쓰시오. JSON 한 줄만 출력: {"unit": "도로과 (안전건설교통국)", "clause": 3, "reason": "한 문장"} 형식')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default="s2")
    ap.add_argument("--corpora", default=",".join(CORPORA))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    systems = set(args.systems.split(","))
    OUT.mkdir(parents=True, exist_ok=True)

    index = load_index()
    for corpus in args.corpora.split(","):
        gov = CORPORA[corpus][0]
        df = full_texts(corpus)
        if args.limit:
            df = df.head(args.limit)
        df["ver"] = [version_for(gov, ref_date(r), index) for r in df.to_dict("records")]
        out_path = OUT / f"{corpus}_routes.csv"
        prev = pd.read_csv(out_path, encoding="utf-8-sig") if out_path.exists() and not args.limit else None
        parts = []
        for ver, g in df.groupby("ver", sort=False):
            if not ver:
                parts.append(pd.DataFrame({"row_id": g["row_id"], "ver": "", "s2": DEFER}))
                continue
            units = load_units(ver)
            by_name = {u["name"]: u for u in units}
            ret = OntologyRetriever(units)
            inputs = [t + " " + clues(c) for t, c in zip(g["complaint_text"], g["visible_clue_json"])]
            S = np.vstack([ret.scores(x) for x in inputs])
            order = np.argsort(-S, axis=1)
            res = pd.DataFrame({"row_id": g["row_id"].values, "ver": ver})
            res["s2"] = [units[o[0]]["id"] if S[i, o[0]] > 0 else DEFER for i, o in enumerate(order)]
            res["s2_score"] = [round(float(S[i, o[0]]), 4) for i, o in enumerate(order)]
            res["s2_topk"] = [json.dumps([units[j]["id"] for j in o[:TOP_K]], ensure_ascii=False) for o in order]
            by_id = {u["id"]: u for u in units}
            if "s3" in systems:
                with ThreadPoolExecutor(args.workers) as ex:
                    outs = list(ex.map(lambda t: ask(prompt_s3(t, units)), g["complaint_text"]))
                res["s3"] = [pick(o.get("unit"), units) for o in outs]
                res["s3_raw"] = [o.get("unit", "") for o in outs]
                res["s3_error"] = [o.get("_error", "") for o in outs]
            if "s4" in systems:
                # candidates = the LLM's own pick (S3, if any) + ontology top-K, deduplicated
                s3col = res["s3"] if "s3" in res else pd.Series([DEFER] * len(res))
                cands = []
                for k, p in zip(res["s2_topk"], s3col):
                    ids = ([p] if p in by_id else []) + [i for i in json.loads(k) if i != p]
                    cands.append([by_id[i] for i in ids])
                with ThreadPoolExecutor(args.workers) as ex:
                    outs = list(ex.map(lambda a: ask(prompt_s4(*a)), zip(g["complaint_text"], cands)))
                res["s4"] = [pick(o.get("unit"), c) for o, c in zip(outs, cands)]
                res["s4_clause"] = [o.get("clause", "") for o in outs]
                res["s4_reason"] = [o.get("reason", "") for o in outs]
                res["s4_error"] = [o.get("_error", "") for o in outs]
            parts.append(res)
        res = pd.concat(parts, ignore_index=True)
        if prev is not None:
            for s in ("s3", "s4"):
                if s not in systems and s in prev.columns:
                    keep = ["row_id"] + [c for c in prev.columns if c == s or c.startswith(s + "_")]
                    res = res.merge(prev[keep], on="row_id", how="left")
        res.to_csv(OUT / (f"{corpus}_routes{'_smoke' if args.limit else ''}.csv"), index=False, encoding="utf-8-sig")
        print(corpus, len(res), {s: int((res[s] == DEFER).sum()) for s in ("s2", "s3", "s4") if s in res}, flush=True)

if __name__ == "__main__":
    main()
