# QMSum Naive RAG

Naive retrieval-augmented generation evaluation on the QMSum test set from [`Yale-LILY/QMSum`](https://github.com/Yale-LILY/QMSum).

This repo contains only the Naive RAG variant. Each QMSum meeting is chunked locally, the query retrieves top transcript chunks with `all-MiniLM-L6-v2`, and `gemma2:2b` generates a paragraph-style long-form answer through Ollama.

## Result

Dataset: QMSum test split, 281 query-summary examples flattened from 35 meetings.

| Method | R-L | Faith. | Rel. | G-Sem | EM/DR | Tok |
|---|---:|---:|---:|---:|---:|---:|
| Naive RAG | 11.46 | 71.70 | 68.68 | 73.59 | - | 175.27 |

LaTeX row:

```latex
Naive RAG & 11.46 & 71.70 & 68.68 & 73.59 & - & 175.27
```

## Modifications / Adaptations

The official QMSum dataset is used without changing the questions, transcripts, or reference summaries. The changes in this repo are only for the RAG experiment setup:

- Flattened each QMSum meeting into individual query-summary examples: one row per general or specific query.
- Added a Naive RAG pipeline that chunks each meeting transcript and retrieves top transcript chunks for the query.
- Used `gemma2:2b` locally through Ollama for answer generation instead of a proprietary API model.
- Added local judge-based `Faith.`, `Rel.`, and `G-Sem` scoring to match the long-form table metrics.
- Kept `EM/DR` as `-` because QMSum does not define ASQA-style disambiguation metrics.
- Logged retrieved contexts and raw judge outputs in `results/records.jsonl` for auditability.

## Metrics

- `R-L`: ROUGE-L F1 lexical overlap with the QMSum reference answer.
- `Faith.`: local Gemma judge score for support by retrieved transcript excerpts.
- `Rel.`: local Gemma judge score for relevance/completeness to the query.
- `G-Sem`: local Gemma semantic-equivalence judge score against the reference answer.
- `EM/DR`: not applicable to QMSum; reserved for ASQA-style disambiguation metrics.
- `Tok`: average normalized output-token count.

## Files

- `evaluate_qmsum_naive_rag.py`: QMSum Naive RAG evaluator.
- `naive_rag/`: retrieval and Ollama/OpenAI-compatible LLM client helpers.
- `raw/qmsum_test.jsonl`: official QMSum test JSONL.
- `results/summary.json`: final metrics.
- `results/predictions.csv`: generated predictions.
- `results/records.jsonl`: full per-example records with retrieved contexts and judge outputs.

## Reproduce

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
ollama serve
ollama pull gemma2:2b

python evaluate_qmsum_naive_rag.py \
  --data-file raw/qmsum_test.jsonl \
  --output-dir results \
  --model gemma2:2b \
  --resume
```
