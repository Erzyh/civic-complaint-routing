# Human study vs LLM judges

- `m6_cases_public.csv`: one row per case (30). `operational` = department in the record, `proposed` =
  alternative shown to raters; vote counts over seven raters; `human_majority`; verdicts of the two judges
  (True = the alternative is endorsed) and of the unanimous rule.
- `m6_summary.json`: totals (137 operational / 53 alternative / 20 indeterminate), Fleiss' kappa
  (0.127 over three categories), agreement of each judge with the human majority on the 28 cases with
  a clear majority.
- `judge_*.jsonl`: raw judge outputs per case.

Individual rater responses, the de-blinding key (which side was shown as A/B) and complaint excerpts are
not included. The cases come from an earlier version of the pipeline, so this study characterises
human-LLM agreement and ambiguous cases; it does not evaluate the final system.
