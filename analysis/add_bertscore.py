"""Add BERTScore columns to an existing within-repository analysis run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from bert_score import score


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("analysis/results_2_to_5"))
    parser.add_argument("--model", default="bert-base-multilingual-cased")
    args = parser.parse_args()

    pairs_path = args.results / "within_repo_pairs.parquet"
    skills_path = args.results / "skills.parquet"
    pairs = pd.read_parquet(pairs_path)
    skills = pd.read_parquet(skills_path)

    def compute(prefix: str, field: str) -> None:
        candidates = [skills.at[int(i), field] for i in pairs.i]
        references = [skills.at[int(j), field] for j in pairs.j]
        precision, recall, f1 = score(
            candidates,
            references,
            model_type=args.model,
            batch_size=16,
            verbose=True,
            idf=True,
            rescale_with_baseline=False,
        )
        pairs[f"{prefix}_bertscore_precision"] = precision.cpu().numpy()
        pairs[f"{prefix}_bertscore_recall"] = recall.cpu().numpy()
        pairs[f"{prefix}_bertscore_f1"] = f1.cpu().numpy()

    compute("description", "description_clean")
    compute("activation", "activation_clean")

    base_scores = [
        "title_char_tfidf",
        "description_word_tfidf",
        "activation_word_tfidf",
        "description_embedding_cosine",
        "activation_embedding_cosine",
        "description_bertscore_f1",
        "activation_bertscore_f1",
    ]
    score_columns = [c for c in base_scores if c in pairs]
    pct_cols = [c for c in pairs.columns if c.startswith("pct_")]
    pairs = pairs.drop(columns=pct_cols, errors="ignore")
    for col in score_columns:
        pairs[f"pct_{col}"] = pairs[col].rank(pct=True, method="average")
    pairs["candidate_rank_score"] = pairs[[f"pct_{c}" for c in score_columns]].mean(axis=1)
    pairs = pairs.sort_values("candidate_rank_score", ascending=False).reset_index(drop=True)
    pairs.to_parquet(pairs_path, index=False)
    pairs.head(250).to_csv(args.results / "top_250_candidate_pairs.csv", index=False, encoding="utf-8-sig")

    summary = pairs.groupby("repo_full_name").agg(
        skill_count=("repo_skill_count", "first"),
        pair_count=("candidate_rank_score", "size"),
        mean_candidate_rank=("candidate_rank_score", "mean"),
        max_candidate_rank=("candidate_rank_score", "max"),
        max_title_similarity=("title_char_tfidf", "max"),
        max_description_lexical=("description_word_tfidf", "max"),
        max_description_embedding=("description_embedding_cosine", "max"),
        max_description_bertscore=("description_bertscore_f1", "max"),
    ).reset_index()
    top = pairs.loc[pairs.groupby("repo_full_name").candidate_rank_score.idxmax(), ["repo_full_name", "name_a", "name_b"]]
    top = top.rename(columns={"name_a": "top_pair_name_a", "name_b": "top_pair_name_b"})
    summary.merge(top, on="repo_full_name", how="left").sort_values(
        "max_candidate_rank", ascending=False
    ).to_csv(args.results / "repository_summary.csv", index=False, encoding="utf-8-sig")

    metadata_path = args.results / "run_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["score_columns"] = score_columns
    metadata["transformer_status"]["bertscore"] = "completed"
    metadata["bertscore_model"] = args.model
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
