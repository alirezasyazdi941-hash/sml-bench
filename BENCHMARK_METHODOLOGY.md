# Benchmark Methodology & Statistical Protocol

## Engine Metrics
- **OOD Generalization**: `OOD_Gap = ID_Accuracy - OOD_Accuracy`. Calibration is computed over 10 uniform bins (`ECE = sum((n_b/N) * |acc_b - conf_b|)`, `MCE = max_b |acc_b - conf_b|`). OOD detection AUROC uses exact Mann-Whitney U / trapezoidal ROC integration.
- **Compositional Generalization**: Uses controlled train/test combination exclusion (`is_novel_composition`) rather than random splits. Systematicity Gap = `Seen_Accuracy - Novel_Composition_Accuracy`.
- **Reasoning Evaluation**: Evaluates observable output equivalence (`EM`, `Token F1`, numeric tolerance `1e-4`), counterfactual pair consistency, perturbation-group consistency, and abstention quality without requiring private chain-of-thought inspection.
- **Multimodal Evaluation**: Measures symmetric `Recall@1` / `Recall@3`, attribute binding error, and missing-modality sensitivity over precomputed descriptors or imported predictions.
- **Robustness Evaluation**: Evaluates clean vs multi-severity corrupted paired samples (`Noise Sensitivity = (Clean - MaxSev) / MaxSev`) and prediction invariance (`Perturbation Consistency`).
- **Reinforcement Learning**: Evaluates seeded episodes in a regime-shifting 4-arm stochastic environment (`t_shift`), reporting return, cumulative regret against an oracle knowing the shift, adaptation steps, and recovery ratio.

## Statistical Testing
Paired comparisons (`src/statistics/statsEngine.ts` and `backend/app/statistics/stats.py`) report:
1. Null and Alternative Hypotheses (`H0`, `H1`)
2. Test statistic & p-value (`Paired Bootstrap`, `Paired Student's t`, `Wilcoxon Signed-Rank`, or `McNemar`)
3. Multiple-comparison adjustment (`Holm-Bonferroni` / `m`-factor)
4. 95% confidence interval of the paired difference
5. Effect sizes (`Cohen's d`, `Cliff's delta`)
6. Explicit separation between statistical significance and practical significance.
