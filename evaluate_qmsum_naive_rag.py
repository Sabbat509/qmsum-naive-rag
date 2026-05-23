#!/usr/bin/env python3
"""Evaluate Naive RAG on QMSum with long-form metrics."""
from __future__ import annotations

import argparse
import csv
import json
import re
import string
import time
from pathlib import Path
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

from naive_rag.index_io import l2_normalize_vector
from naive_rag.llm_client import call_chat_completion, load_default_env_files, resolve_llm_settings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Naive RAG on QMSum.")
    parser.add_argument("--data-file", type=Path, default=Path("datasets/qmsum/raw/source_repo/data/ALL/jsonl/test.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/qmsum/naive_rag/reference_naive_meeting"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=900)
    parser.add_argument("--chunk-overlap", type=int, default=120)
    parser.add_argument("--device")
    parser.add_argument("--embedding-model", default="all-MiniLM-L6-v2")
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--base-url")
    parser.add_argument("--model")
    parser.add_argument("--answer-temperature", type=float, default=0.0)
    parser.add_argument("--answer-max-tokens", type=int, default=256)
    parser.add_argument("--judge-temperature", type=float, default=0.0)
    parser.add_argument("--judge-max-tokens", type=int, default=16)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-save-prompts", action="store_true")
    parser.add_argument("--progress-every", type=int, default=20)
    parser.add_argument("--sleep-sec", type=float, default=0.0)
    return parser.parse_args()


def normalize_text(text: Any) -> str:
    text = str(text).lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    return " ".join(text.split())


def word_tokens(text: Any) -> list[str]:
    normalized = normalize_text(text)
    return normalized.split() if normalized else []


def lcs_len(left: list[str], right: list[str]) -> int:
    if not left or not right:
        return 0
    prev = [0] * (len(right) + 1)
    for left_tok in left:
        cur = [0]
        for j, right_tok in enumerate(right, start=1):
            if left_tok == right_tok:
                cur.append(prev[j - 1] + 1)
            else:
                cur.append(max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def rouge_l_f1(prediction: str, reference: str) -> float:
    pred = word_tokens(prediction)
    ref = word_tokens(reference)
    if not pred or not ref:
        return float(pred == ref)
    overlap = lcs_len(pred, ref)
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred)
    recall = overlap / len(ref)
    return 2 * precision * recall / (precision + recall)


def semantic_similarity(model: SentenceTransformer, prediction: str, reference: str) -> float:
    pred = normalize_text(prediction)
    ref = normalize_text(reference)
    if not pred or not ref:
        return float(pred == ref)
    embeddings = model.encode([pred, ref], convert_to_numpy=True, show_progress_bar=False)
    left = l2_normalize_vector(np.asarray(embeddings[0], dtype=np.float32))
    right = l2_normalize_vector(np.asarray(embeddings[1], dtype=np.float32))
    return float(left @ right)


def chunk_words(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    chunks = []
    step = max(1, chunk_size - chunk_overlap)
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + chunk_size])
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(words):
            break
    return chunks


def transcript_text(meeting: dict[str, Any]) -> str:
    turns = []
    for turn in meeting.get("meeting_transcripts", []):
        speaker = str(turn.get("speaker", "")).strip()
        content = str(turn.get("content", "")).strip()
        if content:
            turns.append(f"{speaker}: {content}" if speaker else content)
    return "\n".join(turns)


def flatten_examples(data_file: Path) -> list[dict[str, Any]]:
    rows = []
    with data_file.open("r", encoding="utf-8") as f:
        for meeting_i, line in enumerate(f):
            if not line.strip():
                continue
            meeting = json.loads(line)
            meeting_id = meeting.get("meeting_id") or meeting.get("id") or f"meeting_{meeting_i:04d}"
            text = transcript_text(meeting)
            for query_type, field in (("general", "general_query_list"), ("specific", "specific_query_list")):
                for query_i, item in enumerate(meeting.get(field, [])):
                    rows.append(
                        {
                            "id": f"{meeting_id}:{query_type}:{query_i}",
                            "meeting_id": meeting_id,
                            "query_type": query_type,
                            "question": item["query"],
                            "reference": item["answer"],
                            "relevant_text_span": item.get("relevant_text_span"),
                            "transcript": text,
                        }
                    )
    return rows


def build_meeting_indexes(examples: list[dict[str, Any]], model: SentenceTransformer, chunk_size: int, chunk_overlap: int) -> dict[str, dict[str, Any]]:
    indexes: dict[str, dict[str, Any]] = {}
    for example in examples:
        meeting_id = example["meeting_id"]
        if meeting_id in indexes:
            continue
        chunks = chunk_words(example["transcript"], chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        embeddings = model.encode(chunks, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
        indexes[meeting_id] = {"chunks": chunks, "embeddings": embeddings}
    return indexes


def retrieve(index: dict[str, Any], query: str, model: SentenceTransformer, top_k: int) -> list[dict[str, Any]]:
    if len(index["chunks"]) == 0:
        return []
    query_vec = model.encode([query], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)[0]
    scores = np.asarray(index["embeddings"]) @ np.asarray(query_vec)
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [{"rank": rank + 1, "score": float(scores[i]), "text": index["chunks"][i]} for rank, i in enumerate(top_indices)]


def answer_prompt(question: str, contexts: list[dict[str, Any]]) -> list[dict[str, str]]:
    context_text = "\n\n".join(f"[{ctx['rank']}] {ctx['text']}" for ctx in contexts)
    return [
        {
            "role": "system",
            "content": (
                "You answer QMSum meeting-summary queries. Use only the provided meeting transcript excerpts. "
                "Write one concise paragraph. Do not use headings, bullet points, or mention missing information."
            ),
        },
        {
            "role": "user",
            "content": f"Question: {question}\n\nMeeting transcript excerpts:\n{context_text}\n\nAnswer:",
        },
    ]


def parse_score(text: str) -> float:
    score_match = re.search(r"SCORE\s*=\s*<?((?:0(?:\.\d+)?)|(?:1(?:\.0+)?))>?", text, flags=re.IGNORECASE)
    if score_match:
        return max(0.0, min(1.0, float(score_match.group(1))))
    stripped = text.strip()
    if re.fullmatch(r"(?:0(?:\.\d+)?)|(?:1(?:\.0+)?)", stripped):
        return max(0.0, min(1.0, float(stripped)))
    return 0.0


def judge_score(
    metric: str,
    question: str,
    answer: str,
    reference: str,
    contexts: list[dict[str, Any]],
    base_url: str,
    model_name: str,
    api_key: str,
    temperature: float,
    max_tokens: int,
) -> tuple[float, str]:
    context_text = "\n\n".join(ctx["text"] for ctx in contexts)
    if metric == "faithfulness":
        instruction = (
            "Score whether the answer is faithful to the provided transcript excerpts. "
            "Output only SCORE=<decimal between 0 and 1>. A score of 1 means every claim is supported by the excerpts."
        )
        body = f"Transcript excerpts:\n{context_text}\n\nAnswer:\n{answer}\n\nOutput exactly SCORE=<decimal between 0 and 1> and nothing else."
    elif metric == "relevance":
        instruction = (
            "Score whether the answer directly and completely answers the question. "
            "Output only SCORE=<decimal between 0 and 1>. A score of 1 means fully relevant and complete."
        )
        body = f"Question:\n{question}\n\nAnswer:\n{answer}\n\nReference answer:\n{reference}\n\nOutput exactly SCORE=<decimal between 0 and 1> and nothing else."
    elif metric == "g_sem":
        instruction = (
            "Score whether the generated answer has the same meaning as the reference answer. "
            "Output only SCORE=<decimal between 0 and 1>. A score of 1 means semantically equivalent."
        )
        body = f"Generated answer:\n{answer}\n\nReference answer:\n{reference}\n\nOutput exactly SCORE=<decimal between 0 and 1> and nothing else."
    else:
        raise ValueError(metric)
    response = call_chat_completion(
        [{"role": "system", "content": instruction}, {"role": "user", "content": body}],
        base_url=base_url,
        model_name=model_name,
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return parse_score(response), response


def load_completed(path: Path) -> set[str]:
    if not path.exists():
        return set()
    completed = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                completed.add(json.loads(line)["id"])
    return completed


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records_path = args.output_dir / "records.jsonl"
    predictions_path = args.output_dir / "predictions.csv"
    summary_path = args.output_dir / "summary.json"

    load_default_env_files(args.env_file)
    base_url, model_name, api_key = resolve_llm_settings(args.base_url, args.model)

    examples = flatten_examples(args.data_file)
    examples = examples[args.start :]
    if args.limit is not None:
        examples = examples[: args.limit]

    embedder = SentenceTransformer(args.embedding_model, device=args.device)
    meeting_indexes = build_meeting_indexes(examples, embedder, args.chunk_size, args.chunk_overlap)

    completed = load_completed(records_path) if args.resume else set()
    mode = "a" if args.resume else "w"
    all_records = []
    if args.resume and records_path.exists():
        with records_path.open("r", encoding="utf-8") as f:
            all_records = [json.loads(line) for line in f if line.strip()]

    with records_path.open(mode, encoding="utf-8") as out:
        for i, example in enumerate(examples, start=1):
            if example["id"] in completed:
                continue
            contexts = retrieve(meeting_indexes[example["meeting_id"]], example["question"], embedder, args.top_k)
            messages = answer_prompt(example["question"], contexts)
            prediction = call_chat_completion(
                messages,
                base_url=base_url,
                model_name=model_name,
                api_key=api_key,
                temperature=args.answer_temperature,
                max_tokens=args.answer_max_tokens,
            )
            r_l = rouge_l_f1(prediction, example["reference"])
            faith, faith_raw = judge_score("faithfulness", example["question"], prediction, example["reference"], contexts, base_url, model_name, api_key, args.judge_temperature, args.judge_max_tokens)
            rel, rel_raw = judge_score("relevance", example["question"], prediction, example["reference"], contexts, base_url, model_name, api_key, args.judge_temperature, args.judge_max_tokens)
            g_sem, g_sem_raw = judge_score("g_sem", example["question"], prediction, example["reference"], contexts, base_url, model_name, api_key, args.judge_temperature, args.judge_max_tokens)
            tok = len(word_tokens(prediction))
            record = {
                "id": example["id"],
                "meeting_id": example["meeting_id"],
                "query_type": example["query_type"],
                "question": example["question"],
                "reference": example["reference"],
                "prediction": prediction,
                "retrieved_contexts": contexts,
                "metrics": {"R-L": r_l, "Faith.": faith, "Rel.": rel, "G-Sem": g_sem, "EM/DR": None, "Tok": tok},
                "judge_outputs": {"Faith.": faith_raw, "Rel.": rel_raw, "G-Sem": g_sem_raw},
            }
            if not args.no_save_prompts:
                record["answer_prompt"] = messages
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            all_records.append(record)
            if args.sleep_sec:
                time.sleep(args.sleep_sec)
            if args.progress_every and len(all_records) % args.progress_every == 0:
                metrics = aggregate(all_records)
                print(
                    f"{len(all_records)}/{len(examples)} examples | "
                    f"R-L {metrics['R-L']:.4f} Faith. {metrics['Faith.']:.4f} "
                    f"Rel. {metrics['Rel.']:.4f} G-Sem {metrics['G-Sem']:.4f} Tok {metrics['Tok']:.2f}",
                    flush=True,
                )

    metrics = aggregate(all_records)
    with predictions_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "meeting_id", "query_type", "question", "reference", "prediction"])
        writer.writeheader()
        for record in all_records:
            writer.writerow({key: record[key] for key in writer.fieldnames})
    summary = {
        "count": len(all_records),
        "config": {
            "dataset": "qmsum",
            "source": "Yale-LILY/QMSum",
            "split": "test",
            "rag": "naive",
            "retrieval_scope": "within_meeting_transcript",
            "top_k": args.top_k,
            "chunk_size": args.chunk_size,
            "chunk_overlap": args.chunk_overlap,
            "model_name": model_name,
            "embedding_model": args.embedding_model,
            "metrics": ["R-L", "Faith.", "Rel.", "G-Sem", "EM/DR", "Tok"],
            "em_dr_applicable": False,
        },
        "metrics": metrics,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Records: {records_path}")
    print(f"Predictions CSV: {predictions_path}")
    print(f"Summary: {summary_path}")
    return 0


def aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"R-L": 0.0, "Faith.": 0.0, "Rel.": 0.0, "G-Sem": 0.0, "EM/DR": None, "Tok": 0.0}
    metrics = [record["metrics"] for record in records]
    return {
        "R-L": float(np.mean([m["R-L"] for m in metrics])),
        "Faith.": float(np.mean([m["Faith."] for m in metrics])),
        "Rel.": float(np.mean([m["Rel."] for m in metrics])),
        "G-Sem": float(np.mean([m["G-Sem"] for m in metrics])),
        "EM/DR": None,
        "Tok": float(np.mean([m["Tok"] for m in metrics])),
    }


if __name__ == "__main__":
    raise SystemExit(main())
