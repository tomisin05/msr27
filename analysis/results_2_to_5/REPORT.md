# Within-repository skill similarity: first-pass results

The cohort contains **729 repositories**, **1722 skills**, and **1364 unordered within-repository pairs**.

The `candidate_rank_score` is an equal-weight mean of within-sample percentile ranks. It prioritizes manual review; it is not a validated measure of agent confusion.

## Cohort and screening counts

- Repository sizes (skills per repository → repository count): {'2': 551, '3': 113, '4': 44, '5': 21}
- Exact normalized-title pairs: 2
- Exact cleaned-description pairs: 5
- Pairs in the top decile on at least four measures: 118 across 85 repositories
- High semantic / low lexical description pairs: 1
- High lexical / low semantic description pairs: 0
- Skills with extracted activation text different from the full description: 655
- Empty activation texts: 1
- Spearman correlations (description): TF-IDF↔embedding 0.532; TF-IDF↔BERTScore 0.507; embedding↔BERTScore 0.472

## Selected score quantiles

| measure | 0.5 | 0.9 | 0.95 | 0.99 |
| --- | --- | --- | --- | --- |
| title_char_tfidf | 0.013 | 0.321 | 0.465 | 0.604 |
| title_token_jaccard | 0.0 | 0.2 | 0.333 | 0.4 |
| title_edit_similarity | 0.275 | 0.5 | 0.636 | 0.769 |
| description_word_tfidf | 0.012 | 0.114 | 0.21 | 0.672 |
| description_embedding_cosine | 0.32 | 0.539 | 0.619 | 0.78 |
| description_bertscore_precision | 0.67 | 0.743 | 0.785 | 0.894 |
| description_bertscore_recall | 0.671 | 0.744 | 0.789 | 0.897 |
| description_bertscore_f1 | 0.669 | 0.74 | 0.781 | 0.897 |
| activation_word_tfidf | 0.011 | 0.111 | 0.219 | 1.0 |
| activation_embedding_cosine | 0.328 | 0.553 | 0.644 | 1.0 |
| activation_bertscore_f1 | 0.677 | 0.749 | 0.793 | 1.0 |

## Highest multi-measure candidates

| repo_full_name | name_a | name_b | n_measures_top_decile | candidate_rank_score |
| --- | --- | --- | --- | --- |
| LumenHelixLab/187WEB | 187launch | 187launch | 7 | 0.996 |
| duc01226/easy-claude | workflow-spec-sync | workflow-spec-sync | 7 | 0.996 |
| quantskills/skill-quant-factor-directional-alpha | quant-real-factor-7d-compressed-return-reversal | quant-real-factor-10d-compressed-return-momentum | 7 | 0.991 |
| nevergoodstudy-hub/wechat-article-summarizer | codacy-automation | mezmo-automation | 7 | 0.985 |
| quantskills/skill-quant-factor-directional-alpha | quant-real-factor-10d-z-scored-trend-efficiency | quant-real-factor-10d-compressed-return-momentum | 7 | 0.981 |
| sixers/ovhcloud-cli-skill | ovhcloud-cdn-dedicated | ovhcloud-email-domain | 7 | 0.977 |
| openteams-lab/openteams | emaillistverify-automation | seqera-automation | 7 | 0.977 |
| baofeng-tech/agent-skills-io | crypto-market-data | market | 7 | 0.972 |
| YufeiSun5/20k-days-resonance | kingscada-ch09-variables | kingscada-ch28-slb | 7 | 0.972 |
| quantskills/skill-quant-factor-directional-alpha | quant-real-factor-7d-compressed-return-reversal | quant-real-factor-10d-z-scored-trend-efficiency | 7 | 0.97 |
| wulaosiji/skills | feishu-video-sender | feishu-voice-sender | 7 | 0.969 |
| Yaojian/qualia-weaver | qw-text-reset | qw-text-review | 7 | 0.966 |
| CrestApps/CrestApps.AgentSkills | orchardcore-forms | orchardcore-yessql-indexes | 7 | 0.962 |
| salmandev/arabic-skills-library | arabic-pnpm | arabic-game-analytics | 7 | 0.961 |
| boisenoise/skills-collections | box-automation | skyfire-automation | 7 | 0.961 |

## Interpretation boundary

These results identify pairs whose selection-facing text is similar. Manual scope labeling and an agent-routing experiment are still required before calling a pair confusing.