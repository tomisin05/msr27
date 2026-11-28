"""Within-repository similarity analysis for repositories containing 2--5 skills."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import unicodedata
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


TRIGGER_RE = re.compile(
    r"(?i)(?:use (?:this )?(?:skill )?(?:when|for|if)|when (?:the )?user|do not use|don't use|only use)[^.!?]*(?:[.!?]|$)"
)


def clean_text(value: str) -> str:
    value = unicodedata.normalize("NFKC", value or "")
    value = re.sub(r"```.*?```", " ", value, flags=re.S)
    value = re.sub(r"`([^`]*)`", r"\1", value)
    value = re.sub(r"https?://\S+", " ", value)
    value = re.sub(r"[#>*_~]", " ", value)
    value = re.sub(r"[-_/]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def activation_text(description: str) -> str:
    hits = TRIGGER_RE.findall(description or "")
    return clean_text(" ".join(hits) if hits else description)


def token_set(text: str) -> set[str]:
    return set(re.findall(r"\b\w+\b", text.lower(), flags=re.UNICODE))


def jaccard(a: str, b: str) -> float:
    x, y = token_set(a), token_set(b)
    return len(x & y) / len(x | y) if x or y else 0.0


def pair_values(matrix, pairs: list[tuple[int, int]]) -> np.ndarray:
    return np.asarray([matrix[i].multiply(matrix[j]).sum() for i, j in pairs], dtype=float)


def load_cohort(db_path: Path) -> pd.DataFrame:
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    query = """
    WITH eligible AS (
      SELECT repo_full_name, path, name, description, content, location_class,
             file_sha, content_sha_ok, dedup_primary
      FROM artifacts
      WHERE name IS NOT NULL AND trim(name) <> ''
        AND description IS NOT NULL AND trim(description) <> ''
        AND dedup_primary = 1
    ), repo_sizes AS (
      SELECT repo_full_name, COUNT(*) AS skill_count
      FROM eligible GROUP BY repo_full_name
    )
    SELECT e.*, r.skill_count
    FROM eligible e JOIN repo_sizes r USING(repo_full_name)
    WHERE r.skill_count BETWEEN 2 AND 5
    ORDER BY e.repo_full_name, e.path
    """
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=Path("agent_skills_sample/agent_skills_sample.db"))
    parser.add_argument("--out", type=Path, default=Path("analysis/results_2_to_5"))
    parser.add_argument("--embedding-model", default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    parser.add_argument("--bertscore-model", default="bert-base-multilingual-cased")
    parser.add_argument("--skip-transformers", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    skills = load_cohort(args.db)
    skills["title_clean"] = skills.name.map(clean_text)
    skills["description_clean"] = skills.description.map(clean_text)
    skills["activation_clean"] = skills.description.map(activation_text)
    skills["skill_id"] = np.arange(len(skills))

    pair_rows = []
    for repo, group in skills.groupby("repo_full_name", sort=True):
        for i, j in combinations(group.index.tolist(), 2):
            pair_rows.append(
                {
                    "repo_full_name": repo,
                    "repo_skill_count": len(group),
                    "i": i,
                    "j": j,
                    "path_a": skills.at[i, "path"],
                    "path_b": skills.at[j, "path"],
                    "name_a": skills.at[i, "name"],
                    "name_b": skills.at[j, "name"],
                    "description_a": skills.at[i, "description"],
                    "description_b": skills.at[j, "description"],
                }
            )
    pairs_df = pd.DataFrame(pair_rows)
    pair_indices = list(zip(pairs_df.i, pairs_df.j))

    title_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1, norm="l2")
    desc_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, norm="l2")
    activation_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, norm="l2")
    title_x = title_vec.fit_transform(skills.title_clean)
    desc_x = desc_vec.fit_transform(skills.description_clean)
    activation_x = activation_vec.fit_transform(skills.activation_clean)
    pairs_df["title_char_tfidf"] = pair_values(title_x, pair_indices)
    pairs_df["description_word_tfidf"] = pair_values(desc_x, pair_indices)
    pairs_df["activation_word_tfidf"] = pair_values(activation_x, pair_indices)
    pairs_df["title_token_jaccard"] = [
        jaccard(skills.at[i, "title_clean"], skills.at[j, "title_clean"]) for i, j in pair_indices
    ]
    pairs_df["title_edit_similarity"] = [
        SequenceMatcher(None, skills.at[i, "title_clean"].lower(), skills.at[j, "title_clean"].lower()).ratio()
        for i, j in pair_indices
    ]

    transformer_status = {"requested": not args.skip_transformers}
    if not args.skip_transformers:
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(args.embedding_model)
            desc_embeddings = model.encode(
                skills.description_clean.tolist(), batch_size=32, normalize_embeddings=True, show_progress_bar=True
            )
            activation_embeddings = model.encode(
                skills.activation_clean.tolist(), batch_size=32, normalize_embeddings=True, show_progress_bar=True
            )
            pairs_df["description_embedding_cosine"] = [float(desc_embeddings[i] @ desc_embeddings[j]) for i, j in pair_indices]
            pairs_df["activation_embedding_cosine"] = [float(activation_embeddings[i] @ activation_embeddings[j]) for i, j in pair_indices]
            transformer_status["embedding"] = "completed"
        except Exception as exc:  # preserve lexical results if a model cannot load
            transformer_status["embedding"] = f"failed: {type(exc).__name__}: {exc}"

        try:
            from bert_score import score as bert_score

            cand_desc = [skills.at[i, "description_clean"] for i, _ in pair_indices]
            ref_desc = [skills.at[j, "description_clean"] for _, j in pair_indices]
            p, r, f = bert_score(
                cand_desc, ref_desc, model_type=args.bertscore_model, batch_size=16,
                verbose=True, idf=True, rescale_with_baseline=False
            )
            pairs_df["description_bertscore_precision"] = p.cpu().numpy()
            pairs_df["description_bertscore_recall"] = r.cpu().numpy()
            pairs_df["description_bertscore_f1"] = f.cpu().numpy()
            cand_act = [skills.at[i, "activation_clean"] for i, _ in pair_indices]
            ref_act = [skills.at[j, "activation_clean"] for _, j in pair_indices]
            p, r, f = bert_score(
                cand_act, ref_act, model_type=args.bertscore_model, batch_size=16,
                verbose=True, idf=True, rescale_with_baseline=False
            )
            pairs_df["activation_bertscore_precision"] = p.cpu().numpy()
            pairs_df["activation_bertscore_recall"] = r.cpu().numpy()
            pairs_df["activation_bertscore_f1"] = f.cpu().numpy()
            transformer_status["bertscore"] = "completed"
        except Exception as exc:
            transformer_status["bertscore"] = f"failed: {type(exc).__name__}: {exc}"

    score_columns = [
        c for c in [
            "title_char_tfidf", "description_word_tfidf", "activation_word_tfidf",
            "description_embedding_cosine", "activation_embedding_cosine",
            "description_bertscore_f1", "activation_bertscore_f1",
        ] if c in pairs_df
    ]
    for col in score_columns:
        pairs_df[f"pct_{col}"] = pairs_df[col].rank(pct=True, method="average")
    pairs_df["candidate_rank_score"] = pairs_df[[f"pct_{c}" for c in score_columns]].mean(axis=1)
    pairs_df["exact_normalized_title"] = (
        pairs_df.name_a.map(clean_text).str.lower() == pairs_df.name_b.map(clean_text).str.lower()
    )
    pairs_df = pairs_df.sort_values("candidate_rank_score", ascending=False).reset_index(drop=True)

    summary = pairs_df.groupby("repo_full_name").agg(
        skill_count=("repo_skill_count", "first"),
        pair_count=("candidate_rank_score", "size"),
        mean_candidate_rank=("candidate_rank_score", "mean"),
        max_candidate_rank=("candidate_rank_score", "max"),
        max_title_similarity=("title_char_tfidf", "max"),
        max_description_lexical=("description_word_tfidf", "max"),
    ).reset_index()
    top_idx = pairs_df.groupby("repo_full_name").candidate_rank_score.idxmax()
    top_pairs = pairs_df.loc[top_idx, ["repo_full_name", "name_a", "name_b", "candidate_rank_score"]]
    top_pairs = top_pairs.rename(columns={"name_a": "top_pair_name_a", "name_b": "top_pair_name_b"})
    summary = summary.merge(top_pairs, on=["repo_full_name", "candidate_rank_score"], how="left") if False else summary.merge(
        top_pairs.drop(columns="candidate_rank_score"), on="repo_full_name", how="left"
    )
    summary = summary.sort_values("max_candidate_rank", ascending=False)

    skills.to_parquet(args.out / "skills.parquet", index=False)
    pairs_df.to_parquet(args.out / "within_repo_pairs.parquet", index=False)
    pairs_df.head(250).to_csv(args.out / "top_250_candidate_pairs.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(args.out / "repository_summary.csv", index=False, encoding="utf-8-sig")

    # Stratified review sheet: top candidates plus controls from score quintiles.
    rng = np.random.default_rng(27)
    top_review = pairs_df.head(min(100, len(pairs_df)))
    remaining = pairs_df.iloc[len(top_review):].copy()
    remaining["score_quintile"] = pd.qcut(remaining.candidate_rank_score, 5, labels=False, duplicates="drop")
    controls = remaining.groupby("score_quintile", group_keys=False).apply(
        lambda x: x.sample(min(20, len(x)), random_state=int(rng.integers(0, 1_000_000))), include_groups=False
    )
    review = pd.concat([top_review, controls], ignore_index=True).drop_duplicates(["repo_full_name", "path_a", "path_b"])
    review["manual_label"] = ""
    review["reviewer_notes"] = ""
    review.to_csv(args.out / "manual_review_sample.csv", index=False, encoding="utf-8-sig")

    metadata = {
        "database": str(args.db),
        "repository_count": int(skills.repo_full_name.nunique()),
        "skill_count": int(len(skills)),
        "pair_count": int(len(pairs_df)),
        "inclusion": "nonempty name and description; dedup_primary=1; repository has 2-5 eligible skills",
        "embedding_model": args.embedding_model,
        "bertscore_model": args.bertscore_model,
        "score_columns": score_columns,
        "transformer_status": transformer_status,
        "warning": "candidate_rank_score is a percentile ensemble for review prioritization, not a validated confusion score",
    }
    (args.out / "run_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
