"""
Revision re-judging (M1, M2, M3).

Reuses the stored predictions in results/final/<corpus>/results_with_judge.csv
(no re-extraction) and re-runs the LLM-judge stage:

  M1  correct operational label (gt_norm; GWM eval_gt was NaN in the original run)
  M2  judges run one model at a time (8 GB VRAM); default judges are
      exaone3.5:7.8b (non-Qwen) and qwen3:8b
  M3  the Proposed, Heuristic and Pure LLM predictions are all judged, so
      adjusted comparisons (McNemar etc.) compare like with like

The judge prompt is identical to llm_judge_call() in experiments/run_all_v2.py.
The judge only sees "Baseline" (operational label) and "Proposed" (candidate);
it is not told which system produced the candidate.

Output: major-revision/analysis/judgments/<model>.jsonl (append-only, resumable)

Usage:
  python rejudge.py --list                       # count tasks only
  python rejudge.py --model exaone3.5:7.8b --limit 10
  python rejudge.py --model exaone3.5:7.8b       # full run (resumes)
  python rejudge.py --backend together --model <together-model-id> --workers 8 --limit 10
"""
from __future__ import annotations

import argparse
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
FINAL = ROOT / "results" / "final"
OUT_DIR = ROOT / "major-revision" / "analysis" / "judgments"
CORPORA = ["gwangmyeong_filtered", "gwangmyeong_full",
           "chungnam_electronic", "chungnam_sinmungo"]
OLLAMA = "http://localhost:11434/api/chat"
TOGETHER = "https://api.together.xyz/v1/chat/completions"

SCHEMA = (
    '출력은 JSON만:\n'
    '{"proposed_preferred": true/false, '
    '"confidence": "high"|"medium"|"low", '
    '"primary_criterion": "legal_mandate"|"organizational_jurisdiction"|"factual_fit"|"unclear", '
    '"rationale_ko": "한 문장 한국어 근거"}'
)
SYSTEM = "행정 감사·민원 배당 타당성 평가. JSON만 출력. 보수적 판정."


def build_prompt(text: str, gt: str, cand: str) -> str:
    return (
        f"너는 행정 감사관이다.\n"
        f"민원 원문: {text[:500]}\n"
        f"운영 배정(Baseline): [{gt}]  제안 배정(Proposed): [{cand}]\n\n"
        f"법령상 관할·조직상 담당·사실관계 적합성을 고려할 때, "
        f"제안 배정이 운영 배정보다 행정적으로 명백히 더 타당한가?\n"
        f"판정 원칙(보수적): 제안이 명백히 우위일 때만 true. "
        f"애매하거나 동등하면 false. 운영 배정이 법령상 타당하면 false.\n\n{SCHEMA}"
    )


def parse_json(text: str):
    text = re.sub(r"<think>[\s\S]*?</think>", "", text).strip()
    for cand in (text, *re.findall(r"\{[\s\S]*\}", text)):
        try:
            return json.loads(cand)
        except Exception:
            pass
    return None


def build_tasks() -> pd.DataFrame:
    """One task per (corpus, row, candidate label) where candidate != operational label."""
    rows = []
    for c in CORPORA:
        df = pd.read_csv(FINAL / c / "results_with_judge.csv", encoding="utf-8-sig")
        for _, r in df.iterrows():
            gt = str(r["gt_norm"])
            text = str(r["complaint_excerpt"])
            cands = {str(r["proposed_norm"]), str(r["heuristic_norm"]),
                     str(r["pure_llm_norm"])} - {gt}
            for cand in sorted(cands):
                rows.append({"corpus": c, "row_id": str(r["row_id"]),
                             "gt": gt, "cand": cand, "text": text})
    t = pd.DataFrame(rows)
    t["task_id"] = t["corpus"] + "|" + t["row_id"] + "|" + t["cand"]
    return t


def _env_file_key():
    env = ROOT.parent / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8-sig").splitlines():
            k, _, v = line.partition("=")
            if k.strip() == "TOGETHER_API_KEY":
                return v.strip().strip('"').strip("'")
    return None


def _request(backend: str, model: str, prompt: str) -> tuple:
    """Returns (content, usage dict)."""
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    if backend == "ollama":
        resp = requests.post(OLLAMA, json={
            "model": model, "messages": msgs, "stream": False, "keep_alive": "30m",
            "options": {"temperature": 0.0, "seed": 42},
        }, timeout=600)
        resp.raise_for_status()
        j = resp.json()
        return j["message"]["content"] or "", {"in": j.get("prompt_eval_count"), "out": j.get("eval_count")}
    # Together AI (OpenAI-compatible). Key comes from the environment or the
    # desktop-level .env (one folder above the project); it is never logged.
    key = os.environ.get("TOGETHER_API_KEY") or _env_file_key()
    if not key:
        raise RuntimeError("TOGETHER_API_KEY is not set")
    resp = requests.post(TOGETHER, headers={"Authorization": f"Bearer {key}"}, json={
        "model": model, "messages": msgs, "temperature": 0.0, "seed": 42, "max_tokens": 2048,
    }, timeout=120)
    if resp.status_code == 429 or resp.status_code >= 500:
        raise RuntimeError(f"HTTP {resp.status_code}")
    if resp.status_code >= 400:  # bad request / model unavailable: retrying will not help
        raise PermissionError(f"HTTP {resp.status_code}: {resp.text[:300]}")
    resp.raise_for_status()
    j = resp.json()
    u = j.get("usage") or {}
    return j["choices"][0]["message"]["content"] or "", {"in": u.get("prompt_tokens"), "out": u.get("completion_tokens")}


def call_judge(backend: str, model: str, prompt: str, retries: int = 5) -> dict:
    last_err, raw, usage = "", "", {}
    for attempt in range(retries):
        try:
            raw, usage = _request(backend, model, prompt)
            data = parse_json(raw)
            if data and "proposed_preferred" in data:
                p = data["proposed_preferred"]
                if isinstance(p, str):
                    p = p.strip().lower() in ("true", "1", "yes", "예")
                return {"verdict": bool(p),
                        "confidence": str(data.get("confidence", "")),
                        "criterion": str(data.get("primary_criterion", "")),
                        "rationale": str(data.get("rationale_ko", data.get("rationale", ""))),
                        "parse_ok": True, "usage": usage}
            last_err = "parse_fail"
        except PermissionError as e:
            last_err = str(e)
            break
        except Exception as e:  # network / timeout / rate limit
            last_err = f"{type(e).__name__}: {e}"
            time.sleep(min(60, 2 * 2 ** attempt))
    # Unparseable after retries: recorded as None (not silently False as in the original run)
    return {"verdict": None, "confidence": "", "criterion": "", "rationale": "",
            "parse_ok": False, "error": last_err, "raw": raw[-500:], "usage": usage}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--backend", choices=["ollama", "together"], default="ollama")
    ap.add_argument("--tasks-csv", help="judge tasks from a CSV (corpus,row_id,gt,cand,text,task_id), e.g. analysis/v2/judge_tasks.csv")
    ap.add_argument("--out-dir", help="where to write <model>.jsonl (default analysis/judgments)")
    ap.add_argument("--workers", type=int, default=1,
                    help="concurrent requests (keep 1 for local Ollama on 8 GB)")
    args = ap.parse_args()

    tasks = (pd.read_csv(args.tasks_csv, encoding="utf-8-sig", dtype=str) if args.tasks_csv else build_tasks())
    if args.list or not args.model:
        print(tasks.groupby("corpus").size().to_string())
        print("total tasks:", len(tasks))
        return

    out_dir = Path(args.out_dir) if args.out_dir else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / (re.sub(r"[^\w.-]", "_", args.model) + ".jsonl")
    done = set()
    if out.exists():
        with out.open(encoding="utf-8") as f:
            recs = [json.loads(l) for l in f if l.strip()]
        # Records that failed on a request error (not a model answer) are retried.
        done = {r["task_id"] for r in recs if r.get("parse_ok") or r.get("error") == "parse_fail"}
    todo = tasks[~tasks["task_id"].isin(done)]
    if args.limit:
        todo = todo.head(args.limit)
    print(f"[{args.model}] done={len(done)} todo={len(todo)} -> {out}", flush=True)

    t0 = time.time()
    lock = threading.Lock()
    n_done = 0

    def work(r):
        s = time.time()
        res = call_judge(args.backend, args.model, build_prompt(r.text, r.gt, r.cand))
        return {"task_id": r.task_id, "corpus": r.corpus, "row_id": r.row_id,
                "gt": r.gt, "cand": r.cand, "model": args.model, "backend": args.backend,
                "sec": round(time.time() - s, 2), **res}

    with out.open("a", encoding="utf-8") as f, ThreadPoolExecutor(max(1, args.workers)) as ex:
        futs = [ex.submit(work, r) for r in todo.itertuples(index=False)]
        for fut in as_completed(futs):
            rec = fut.result()
            with lock:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                n_done += 1
                if n_done % 25 == 0 or n_done == len(todo):
                    el = time.time() - t0
                    eta = el / n_done * (len(todo) - n_done) / 3600
                    print(f"  {n_done}/{len(todo)}  {el/n_done:.2f}s/task(wall)  ETA {eta:.2f}h", flush=True)

if __name__ == "__main__":
    sys.exit(main())
