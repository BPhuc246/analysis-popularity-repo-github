# Báo cáo EDA
- Clean: 11926 repositories; raw: 12000; features: 11926.
- Popularity median: 0.4832; target is mean percentile ranks of stars and forks.
- Strongest absolute Spearman among numeric features: subscribers_count (0.611). No causal interpretation.
- Missing contributors and last commit features were dropped per manifest.
- Scaling and sparse encodings are EDA-only; fit transforms inside each modeling fold.
- Sparse row metadata missing; no row-level linkage to popularity. Raw lacks enrichment status. Time plots are snapshot cohorts.
- See outputs/tables for statistics and ANOVA; outputs/figures for charts.
