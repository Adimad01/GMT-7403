# Phase 1 results (synthetic Gemini data): summary

Model: `openai/gpt-oss-20b` (bf16, temperature 0.1), seed 1 only.
Task: one synthetic sentence describing two places → one relation label (single hop).
Accuracy over all evaluation rows, computed from `results/*/*/seed1*/predictions.jsonl`.

| family (eval rows) | base | + OSM facts in prompt (`_kg`) | LoRA (`_lora`) | LoRA + facts (`_lorakg_kg`) |
|---|---|---|---|---|
| topological (236) | 80–82 % | 81–85 % | 94–95 % | 94–97 % |
| cardinal (288) | 78–84 % | 70–81 % | 96–97 % | 98–99 % |
| relative (290) | 51–60 % | 46–55 % | 81–86 % | 81–83 % |

Ranges are over the five prompting strategies (zero-shot, few-shot, CoT, ToT, GoT).

Cross-family adapters (zero-shot): the relative eval set answered by the cardinal or
topological adapter falls to 47–49 %; the topological set answered by the cardinal or
relative adapter falls to 75–78 %.

## What we learned (and carry into the new pipeline)

1. **LoRA specialisation is the only large effect.** CoT / ToT / GoT differ by less
   than each set's resolution floor (±11.7 to ±20.1 pp). Reasoning scaffolds do not
   matter on single-hop questions, so they are tested again only on multi-hop
   reasoning over a graph (step 4).
2. **Injecting OSM facts as text does not help the base model** and lowers the cardinal
   score. About 27 % of the cached cardinal coordinates were wrong (geocoder preferred
   points of interest over administrative areas). Tool outputs must be verified before
   use: this motivates the two-layer graph (expressed vs computed) in step 3.
3. **Adapters do not transfer across families**, and the cardinal 97–99 % may come from
   memorised city positions. New evaluations need invented names, out-of-distribution
   places and a no-text control.
4. **Topological on synthetic text is close to a vocabulary task**: a bag-of-words
   baseline with masked place names reaches 77 % against 80 % for the base model
   (`scripts/lexical_baseline.py`). Real Wikipedia text is the fix.
5. **Synthetic data was generated with Gemini**: wording is regular and leaks the label.
   The new pipeline starts from real, revision-pinned Wikipedia paragraphs.

## Reusable pieces

| piece | where | reused in |
|---|---|---|
| Manifest-pinned evaluation, Wilson intervals, McNemar + Holm | `src/spatial_eval/metrics.py`, `report.py` | all steps (evaluation) |
| Resumable runner with per-row error isolation and ledger | `src/spatial_eval/runner.py`, `scripts/experiment_log.py` | steps 2 and 4 |
| LoRA fine-tuning, loss on answer only | `src/spatial_eval/finetune.py` | step 2 (per-family specialists) |
| CoT / ToT / GoT strategies | `src/spatial_eval/strategies/` | step 4 (baselines) |
| OSM resolution, geometry fetch, DE-9IM and bearing computation | `data_generation/osm_resolve.py`, `fetch_topo_geometry.py`, `compute_topo_relations.py`, `check_cardinal_truth.py` | step 1 (linking), step 5 (MCP tools) |
| Lexical baseline | `scripts/lexical_baseline.py` | step 2 (control) |
