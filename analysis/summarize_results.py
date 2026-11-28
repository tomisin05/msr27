"""Create descriptive statistics and a concise Markdown report for the similarity run."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


RESULTS = Path("analysis/results_2_to_5")
pairs = pd.read_parquet(RESULTS / "within_repo_pairs.parquet")
skills = pd.read_parquet(RESULTS / "skills.parquet")

measures = [
    "title_char_tfidf",
    "title_token_jaccard",
    "title_edit_similarity",
    "description_word_tfidf",
    "description_embedding_cosine",
    "description_bertscore_precision",
    "description_bertscore_recall",
    "description_bertscore_f1",
    "activation_word_tfidf",
    "activation_embedding_cosine",
    "activation_bertscore_f1",
]
quantiles = pairs[measures].quantile([0, .25, .5, .75, .9, .95, .99, 1]).T
quantiles.to_csv(RESULTS / "score_quantiles.csv")
pairs[measures].corr(method="spearman").to_csv(RESULTS / "score_spearman_correlations.csv")

rank_pct_cols = [f"pct_{c}" for c in [
    "title_char_tfidf", "description_word_tfidf", "activation_word_tfidf",
    "description_embedding_cosine", "activation_embedding_cosine",
    "description_bertscore_f1", "activation_bertscore_f1",
]]
pairs["n_measures_top_decile"] = (pairs[rank_pct_cols] >= .9).sum(axis=1)
pairs["multi_measure_high"] = pairs.n_measures_top_decile >= 4
pairs["semantic_high_lexical_low"] = (
    (pairs.pct_description_embedding_cosine >= .9)
    & (pairs.pct_description_bertscore_f1 >= .9)
    & (pairs.pct_description_word_tfidf <= .5)
)
pairs["lexical_high_semantic_low"] = (
    (pairs.pct_description_word_tfidf >= .9)
    & (pairs.pct_description_embedding_cosine <= .5)
    & (pairs.pct_description_bertscore_f1 <= .5)
)

top_cols = [
    "repo_full_name", "name_a", "name_b", "candidate_rank_score",
    "title_char_tfidf", "description_word_tfidf", "description_embedding_cosine",
    "description_bertscore_f1", "activation_embedding_cosine", "activation_bertscore_f1",
    "n_measures_top_decile",
]
pairs.sort_values(["n_measures_top_decile", "candidate_rank_score"], ascending=False).head(100)[top_cols].to_csv(
    RESULTS / "top_100_multimeasure_pairs.csv", index=False, encoding="utf-8-sig"
)
pairs[pairs.semantic_high_lexical_low].sort_values("candidate_rank_score", ascending=False).head(100)[top_cols].to_csv(
    RESULTS / "semantic_high_lexical_low.csv", index=False, encoding="utf-8-sig"
)

# A review set that mixes the strongest candidates with controls across the score range.
top_review = pairs.sort_values(["n_measures_top_decile", "candidate_rank_score"], ascending=False).head(75)
controls_pool = pairs.drop(index=top_review.index).copy()
controls_pool["score_quintile"] = pd.qcut(controls_pool.candidate_rank_score, 5, labels=False, duplicates="drop")
controls = controls_pool.groupby("score_quintile", group_keys=False).sample(n=15, random_state=27)
review = pd.concat([top_review, controls], ignore_index=True).drop_duplicates(["repo_full_name", "path_a", "path_b"])
review["manual_label"] = ""
review["reviewer_notes"] = ""
review.to_csv(RESULTS / "manual_review_sample.csv", index=False, encoding="utf-8-sig")

summary = {
    "repositories": int(pairs.repo_full_name.nunique()),
    "skills": int(len(skills)),
    "pairs": int(len(pairs)),
    "repo_size_counts": {str(k): int(v) for k, v in skills.groupby("repo_full_name").size().value_counts().sort_index().items()},
    "exact_normalized_title_pairs": int(pairs.exact_normalized_title.sum()),
    "exact_clean_description_pairs": int((pairs.description_word_tfidf > .999999).sum()),
    "multi_measure_high_pairs": int(pairs.multi_measure_high.sum()),
    "repositories_with_multi_measure_high_pair": int(pairs.loc[pairs.multi_measure_high, "repo_full_name"].nunique()),
    "semantic_high_lexical_low_pairs": int(pairs.semantic_high_lexical_low.sum()),
    "lexical_high_semantic_low_pairs": int(pairs.lexical_high_semantic_low.sum()),
    "empty_activation_skills": int((skills.activation_clean.str.len() == 0).sum()),
    "activation_differs_from_description": int((skills.activation_clean != skills.description_clean).sum()),
    "spearman_description_tfidf_vs_embedding": float(pairs.description_word_tfidf.corr(pairs.description_embedding_cosine, method="spearman")),
    "spearman_description_tfidf_vs_bertscore": float(pairs.description_word_tfidf.corr(pairs.description_bertscore_f1, method="spearman")),
    "spearman_description_embedding_vs_bertscore": float(pairs.description_embedding_cosine.corr(pairs.description_bertscore_f1, method="spearman")),
}
(RESULTS / "descriptive_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

q = quantiles[[.5, .9, .95, .99]].round(3)
top = pairs.sort_values(["n_measures_top_decile", "candidate_rank_score"], ascending=False).head(15)


def markdown_table(frame: pd.DataFrame, include_index: bool = True) -> str:
    view = frame.copy()
    if include_index:
        view.insert(0, "measure", view.index.astype(str))
    headers = [str(c) for c in view.columns]
    rows = [[str(value) for value in row] for row in view.itertuples(index=False, name=None)]
    return "\n".join([
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
        *["| " + " | ".join(row) + " |" for row in rows],
    ])


lines = [
    "# Within-repository skill similarity: first-pass results",
    "",
    f"The cohort contains **{summary['repositories']} repositories**, **{summary['skills']} skills**, and **{summary['pairs']} unordered within-repository pairs**.",
    "",
    "The `candidate_rank_score` is an equal-weight mean of within-sample percentile ranks. It prioritizes manual review; it is not a validated measure of agent confusion.",
    "",
    "## Cohort and screening counts",
    "",
    f"- Repository sizes (skills per repository → repository count): {summary['repo_size_counts']}",
    f"- Exact normalized-title pairs: {summary['exact_normalized_title_pairs']}",
    f"- Exact cleaned-description pairs: {summary['exact_clean_description_pairs']}",
    f"- Pairs in the top decile on at least four measures: {summary['multi_measure_high_pairs']} across {summary['repositories_with_multi_measure_high_pair']} repositories",
    f"- High semantic / low lexical description pairs: {summary['semantic_high_lexical_low_pairs']}",
    f"- High lexical / low semantic description pairs: {summary['lexical_high_semantic_low_pairs']}",
    f"- Skills with extracted activation text different from the full description: {summary['activation_differs_from_description']}",
    f"- Empty activation texts: {summary['empty_activation_skills']}",
    f"- Spearman correlations (description): TF-IDF↔embedding {summary['spearman_description_tfidf_vs_embedding']:.3f}; TF-IDF↔BERTScore {summary['spearman_description_tfidf_vs_bertscore']:.3f}; embedding↔BERTScore {summary['spearman_description_embedding_vs_bertscore']:.3f}",
    "",
    "## Selected score quantiles",
    "",
    markdown_table(q),
    "",
    "## Highest multi-measure candidates",
    "",
    markdown_table(top[["repo_full_name", "name_a", "name_b", "n_measures_top_decile", "candidate_rank_score"]].round(3), include_index=False),
    "",
    "## Interpretation boundary",
    "",
    "These results identify pairs whose selection-facing text is similar. Manual scope labeling and an agent-routing experiment are still required before calling a pair confusing.",
]
(RESULTS / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
print(json.dumps(summary, indent=2))
print(top[top_cols].to_string(index=False))
