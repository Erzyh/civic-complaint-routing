<h1 align="center">civic-complaint-routing</h1>

<p align="center"><b>Label Noise as Sociotechnical Artefact: An Explainable Neuro-Symbolic Framework for Civic Complaint
Routing in Digital Government</b></p>

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.24687198"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24687198.svg" alt="DOI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/code-MIT-blue.svg" alt="Code: MIT"></a>
  <a href="requirements.txt"><img src="https://img.shields.io/badge/python-3.13-3776AB.svg" alt="Python 3.13"></a>
  <a href="CITATION.cff"><img src="https://img.shields.io/badge/cite-CITATION.cff-green.svg" alt="Cite"></a>
</p>
<!-- at publication, add a paper badge (Digital Government: Research and Practice, DOI) as the first item of the row above -->

This repository holds the statute-grounded ontology, the label mapping and provincial crosswalk, the routing and
evaluation code with the verbatim prompts, the stored extraction outputs, the freeze log with file hashes, every judge
verdict and the per-record outputs behind every number in the paper.

## Summary

AI systems that route citizen complaints to government departments are usually trained and evaluated on historical
routing records, which reflect bureaucratic discretion, workload and reorganisation as much as statutory jurisdiction.
We propose an explainable neuro-symbolic decision-support framework in which a large language model (LLM) chooses among
candidate departments whose official duty assignments (*bunjang-samu*, 분장사무) are taken verbatim from local
administrative rules, and cites the clause that justifies each recommendation. We evaluate it on four South Korean
complaint corpora from a city and a province (n = 6,577) with a noise-aware protocol that combines label agreement, dual
LLM adjudication and an exploratory human study; the ontology and routing code were frozen before scoring. Grounding the
same LLM in statutory clauses raised noise-adjusted accuracy by 15–33 percentage points on every corpus (McNemar
p < 0.001) and gave the highest Macro F1 among zero-shot systems; 99% of cited clauses existed in the recommended
department's rule. Where the ontology retriever and the LLM agreed (25–58% of complaints), adjusted accuracy reached
0.68–0.84. Label normalisation, judge choice and train–test leakage each changed conclusions materially. We therefore
position the system as a screen-level aid that proposes and justifies, while civil servants keep the final,
discretionary decision.

![Adjusted accuracy with bootstrap 95% CI (A) and Macro F1 (B) by corpus and system (Fig. 3 of the paper)](major-revision/manuscript/figures/results_v2.png)

Corpora: `gwangmyeong_filtered` (GWM-C, n = 1,428), `gwangmyeong_full` (GWM-K, n = 512), `chungnam_electronic` (CN-E,
n = 1,637), `chungnam_sinmungo` (CN-S, n = 3,000); total 6,577. Systems: S0 majority baseline, S2 ontology only, S3 LLM
only, S4 ontology + LLM.

## What is where

The folder layout mirrors the one used during the study. The code is byte-identical to the frozen version (see
*Freeze protocol*), so paths inside the scripts are unchanged.

| Path | Content |
|---|---|
| `experiments/run_all_v2.py`, `experiments/prepare_data.py` | The original pipeline. The v2 code imports its data loader (`load_processed`). |
| `experiments/data/raw/` | The three source files from the Open Data Portal, with personal names masked (see *Data*). |
| `results/final/<corpus>/results_with_judge.csv` | Stored outputs of the original extraction run, reduced to the columns the v2 code reads: `row_id`, `complaint_excerpt`, `ground_truth` (operational label), `visible_clue_json` (stored LLM cue extraction), `source`, `channel`. |
| `major-revision/ontology/PROTOCOL.md` | Ontology and evaluation protocol, written before scoring. |
| `major-revision/ontology/sources/` | Duty-assignment clauses (분장사무) copied verbatim from the rules, and `sources.json` with rule numbers, URLs and access dates. |
| `major-revision/ontology/versions/` | Ontology per rule version (Gwangmyeong 1277, 1282 and 1288 = base; Chungnam 2023) and `index.json`. |
| `major-revision/ontology/label_map.csv`, `raw_labels.csv` | Operational label → official unit (Gwangmyeong) or bureau (Chungnam), with the reason for each mapping; raw department labels and counts. |
| `major-revision/ontology/FREEZE.log` | SHA-256 hashes of the code and the ontology, written before scoring. |
| `major-revision/ontology/synthetic_smoke.py` (+ result) | The only validation run before the freeze, on hand-written complaints. |
| `major-revision/experiments/` | `build_ontology.py` (sources → versions), `label_map_v2.py` (label map; the Chungnam crosswalk is defined in this file), `route_v2.py` (S2, S3, S4; prompts in the file), `rejudge.py` (LLM judges; prompt in the file), `analyze_v2.py` (accuracy, adjusted accuracy, Macro F1, McNemar, bootstrap, consensus), `svm_v2.py` + `svm_reeval.py` (leakage-free TF-IDF + SVM, 5-fold out-of-fold), `fig_results_v2.py` (Fig. 3), `m6_human_vs_judges.py` (human study vs judges). |
| `major-revision/analysis/svm/pools/` | Complaint pools after loading and filtering; the input to routing and to the SVM. |
| `major-revision/analysis/v2/<corpus>_routes.csv` | Per-record routing outputs of S2, S3 and S4, including the cited clause and the reason. |
| `major-revision/analysis/v2/judge_tasks.csv`, `judgments/*.jsonl` | Every discordant (record, candidate unit) pair sent to the judges, and the verdicts of Llama-3.3-70B-Instruct-Turbo and gpt-oss-120b. |
| `major-revision/analysis/v2/v2_summary.json`, `v2_tables.md`, `svm_v2_summary.json` | All reported results. |
| `major-revision/analysis/m6/` | Human study: aggregated per-case votes and judge verdicts (see *Human study*). |
| `major-revision/manuscript/figures/` | Fig. 3 as produced by `fig_results_v2.py`. |
| `verify_freeze.py` | Checks the hashes in `FREEZE.log`. |
| `MANIFEST.csv` | Path, size and SHA-256 of every file in this release. |

`PROTOCOL.md` and the clause files in `ontology/sources/` are in Korean and are kept as written; the clauses are
quoted verbatim from the rules.

## Setup

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Developed on Python 3.13 (3.11 or later should work). S3, S4 and the judges call the Together AI API: set
`TOGETHER_API_KEY` as an environment variable (`.env.example` shows the name). As a fallback the scripts read a `.env`
file placed one folder *above* the repository root, not inside it. Nothing else needs a key.

## Reproducing the results

From `major-revision/experiments/`:

| Step | Command | Needs API | Output |
|---|---|---|---|
| 0. Check the freeze | `python ../../verify_freeze.py` | no | hash report |
| 1. Ontology | `python build_ontology.py` | no | `ontology/versions/*.json` |
| 2. Label map | `python label_map_v2.py` | no | `ontology/label_map.csv` |
| 3–4. Routing | `python route_v2.py --systems s2,s3,s4 --workers 16` (command used in the study; `--systems s2` alone needs no API) | S3/S4 only | `analysis/v2/<corpus>_routes.csv` |
| 5. Judge tasks | `python analyze_v2.py --make-judge-tasks` | no | `analysis/v2/judge_tasks.csv` |
| 6. Judges | `python rejudge.py --backend together --model meta-llama/Llama-3.3-70B-Instruct-Turbo --tasks-csv ../analysis/v2/judge_tasks.csv --out-dir ../analysis/v2/judgments --workers 8` (and `--model openai/gpt-oss-120b`) | yes | `analysis/v2/judgments/*.jsonl` |
| 7. Scoring | `python analyze_v2.py` | no | `v2_summary.json`, `v2_tables.md` |
| 8. SVM | `python svm_v2.py` | no | `svm_v2_summary.json` |
| 9. Figure | `python fig_results_v2.py` | no | `manuscript/figures/results_v2.pdf` |

All stored outputs are included, so steps 2, 7 and 8 run directly without a key. We re-ran them from this package:
steps 2 and 7 give files byte-identical to those included. Step 8 trains on complaint text, in which personal names have
been masked (see *Data*); re-running it changes the SVM results in the fourth decimal (CN-E accuracy 0.862 instead of
the 0.863 reported; all other reported values are unchanged at three decimals). The included `svm_v2_summary.json` is
the one computed on the unmasked text. Re-running steps 4 and 6 calls hosted models and spends money; outputs may
differ slightly even at temperature 0 and seed 42 if the provider changes the model deployment.

Settings: router `Qwen/Qwen3.5-9B` (thinking off, temperature 0, seed 42, max 600 tokens; S4 candidates = S3 pick +
BM25 top 5). S2 uses Kiwi content morphemes and BM25Okapi (k1 = 1.5, b = 0.75) over each unit's name and clauses. (The
module docstring of `route_v2.py` still describes an earlier TF-IDF variant of S2; the code uses BM25 as stated above
and in the paper. The file is left unchanged so that its hash matches the freeze log.)

The cue extraction that feeds S2 (`visible_clue_json`) was run once in the original pipeline with a non-zero
temperature; the stored outputs are the reproducible input.

## Freeze protocol

`FREEZE.log` was written on 2026-10-15, before any routing output was compared with labels. It lists SHA-256 hashes of
the routing code, the label map and every ontology file, and `verify_freeze.py` checks them. `analyze_v2.py` differs
from its frozen hash by design: the log records a later scoring-only extension (majority baseline judged like the other
systems, Macro and weighted F1, balanced accuracy, per-unit recall, confusions, clause validity). The routing outputs
and all other frozen files are unchanged.

## Human study

`analysis/m6/m6_cases_public.csv` gives, for each of the 30 cases, the operational and the alternative department, the
number of votes for each (seven raters, 210 ratings), the human majority and both judges' verdicts; `m6_summary.json`
gives the totals and Fleiss' κ (0.127, three categories). Individual rater responses, the de-blinding key and the rating
form are not released to protect the participants. `m6_human_vs_judges.py` is included for transparency but needs those
files to run. The cases were drawn from an earlier version of the pipeline (see the paper, Section 3.3).

## Data

- **Complaint data.** Open Data Portal of South Korea (https://www.data.go.kr/), datasets 15121989 (Gwangmyeong, file
  version 2024-06-30) and 15115463 (Chungcheongnam-do, 2012–2023), accessed April 2026; both are listed with no
  restriction on use. The provincial file was later revised by the provider; `experiments/data/raw/` contains the files
  used in the study. The providers masked numbers (telephone, lot and registration numbers) but not names.
- **Personal names masked.** In every released file that contains complaint text (the raw files, the pools, the stored
  excerpts, `judge_tasks.csv` and the judge outputs), names of private individuals (complainants, civil servants,
  drivers and other staff) were replaced by `○○○`. Names of elected officials, other public figures and historical
  persons were kept. Only these name strings were changed; every record, label and other field is unchanged. Rebuilding
  the pools from the masked raw files reproduces the included pools exactly, and the routing outputs, judge verdicts and
  scored results were produced from the original text. Names were found by pattern search and manual review, so some
  may remain; please report any you find and we will mask them in a new version.
- **Organisation rules.** National Law Information Center (https://www.law.go.kr/); rule numbers, URLs and access dates
  are in `ontology/sources/sources.json`.

## Licence and citation

Code is under the MIT licence (`LICENSE`). The complaint data remain under the terms of their original providers. Cite
the paper and the Zenodo record (DOI [10.5281/zenodo.24687198](https://doi.org/10.5281/zenodo.24687198));
`CITATION.cff` carries the metadata and GitHub's "Cite this repository"
button reads it. Authors, affiliations and funding are listed in `AUTHORS.md`.
