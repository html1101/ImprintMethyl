Across all five legacy folds, parental information helps on DMRs:
Held-out DMR metric	A: sequence only	B: parent embedding	C: G/P
Methylation accuracy	59.39%	62.48%	61.71%
Balanced accuracy	56.20%	59.55%	58.40%
MSE ↓	0.1465	0.1402	0.1363
Locus MAE ↓	0.3050	0.2785	0.2861
Direction accuracy	21.75%	65.90%	59.58%
P Spearman	—	0.131	0.256


These are equal-fold averages. B is currently a strong predictive comparator; C provides interpretable outputs and the lowest MSE, but does not win every metric.
Several limitations matter:
- Generalization remains weak. C’s late training batches have DMR MAE around 0.07–0.12, compared with 0.286 on held-out DMRs. The sampling distributions differ, but this substantial gap is consistent with poor transfer.
- Parental differences are compressed. Mean absolute observed differences are about 0.555, versus predicted differences of 0.133.
- High overall accuracy hides false positives. Chr19 is approximately 80.5% high-methylation observations. C reaches 87.2% accuracy but incorrectly calls about 47.7% of low-methylation observations high.
- Those are methylation false positives, not imprinting false positives. Held-out imprinting AUROC/AP remain undefined because the DMR evaluation lacks labeled negative regions. High training AUROC does not establish genome-wide detection performance.
- Spearman measures ranking. P Spearman 0.256 indicates modest agreement in ordering parental effects; it does not establish accurate effect magnitudes or causality.
For identifying sequence features, I would start with in-silico mutagenesis using the existing C checkpoints. For each held-out DMR, use the model that excluded that DMR from training, substitute each base with its three alternatives, and record changes in G, P and both parental predictions. This creates a map of which sequence changes the model considers important.
Cluster consistently influential subsequences into candidate motifs, then compare against composition-matched controls and known binding motifs. Attribution methods such as Integrated Gradients and motif clustering offer complementary approaches; gradient attribution would require exposing differentiable one-hot inputs in this implementation. Integrated Gradients paper, BPNet motif interpretation.
Biological candidates include ZFP57-associated sequences and locus-specific CTCF sites. However, ZFP57 recognizes a methylated motif, and CTCF binding at H19/Igf2 is methylation-sensitive: sequence presence alone cannot describe the full regulatory state. These are hypotheses to investigate, not mechanisms already discovered by these models. ZFP57/KAP1 experiments, H19/Igf2 CTCF experiments.
For a proposed edit \(S\rightarrow S'\), compute:
\[
\Delta_m=\hat y_m(S')-\hat y_m(S),\qquad
\Delta_p=\hat y_p(S')-\hat y_p(S).
\]
Their difference, \(\Delta_m-\Delta_p\), estimates the model’s sequence-by-parent interaction. To simulate changing parental origin, keep sequence fixed and compare \(\hat y_p(S)-\hat y_m(S)\). Switching strain simultaneously would confound sequence and origin.
These are model predictions requiring independent validation. Reciprocal crosses can retain maternal-environment or other cross-specific effects, and changing a label does not simulate germline imprint resetting. An edit that destroys the target CpG also makes that target’s CpG methylation undefined—not zero.
Before relying on mutation predictions, I would prioritize held-out negative regions, separate validation for tuning, multiple seeds, and independent perturbation data. The existing folds have now informed architecture selection, so a final performance claim should use untouched regions or an external dataset.
The legacy-only changes passed all 23 tests, including synthetic training, fold aggregation and checkpoint loading. Local and Delta commands are updated in the [CNN README](/home/html1101/projects/genai/ImprintMethyl/models/cnn/README.md).