# Step 4 — Reasoning on the graph

**Question.** Does reasoning over an explicit spatial graph, with tools, answer multi-hop
spatial questions better than reasoning over the raw text?

## Input → output

| | file | contract |
|---|---|---|
| in | `03_text_to_graph/outputs/<run>/graph.jsonl` + `questions.jsonl` | `SpatialGraph`, `{question_id, question, gold, hops}` |
| out | `04_graph_reasoning/outputs/<run>/answers.jsonl` | `Answer` |

## Design: 2 × 2 (representation × tools)

| | no tools | with tools (MCP) |
|---|---|---|
| **text** | B1: LLM reads the paragraphs | B2: ReAct over text + tools |
| **graph** | B3: LLM reads the graph | **Proposed**: graph + MCP tools |

Reasoning scaffolds (CoT, ToT, GoT from phase 1) are reused here, where they can matter:
phase 1 showed no difference on single-hop questions.

## Questions

- Generated from the Wikipedia graphs: 1 to k hops, answerable only by composing edges,
  with a share of unanswerable questions (the right answer is to abstain).
- External benchmarks: StepGame, SpartQA, ReSQ.
- Controls: invented names (no memorised geography), shuffled entity order.

## Evaluation

Accuracy by number of hops, abstention precision/recall, number of tool calls.

## Status

To do. Interface in [`run.py`](run.py).
