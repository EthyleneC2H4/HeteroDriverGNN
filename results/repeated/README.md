# Repeated CPDB evaluation

This directory contains 45 study tables and two numerical audit tables. All values come from the archived study. The public files cover the repeated experiment, additional trained controls and secondary analyses. The historical single-split results are described [separately](../RESULT_PROVENANCE.md).

## Quick check

Run the following from the repository root with Python 3.12. The first command checks the frozen plans, assignments and recorded results using only the standard library. The second check recomputes the statistical tables in a temporary directory.

~~~sh
python3 verify_study.py
python3 -m pip install -r results/repeated/requirements.txt
python3 verify_study.py --statistics
~~~

For individual analysis commands see the [original evaluation](../../evaluation/README.md), [control models](../../controls/README.md) and [gate diagnostics](../../evaluation/diagnostics/README.md). The [checksums](SHA256SUMS.txt) cover the 47 CSVs, control environment, diagnostic plan and the three standalone table checkers. File paths in the checksum list are relative to this directory.

## Nine methods on the same partitions

| Method | Mean AP | Fold SD | AUROC | Hits among the top 20 |
|---|---:|---:|---:|---:|
| Reconstruction | 0.8125 | 0.0213 | 0.9133 | 18.73 |
| Dynamic feature-wise gate | 0.8190 | 0.0195 | 0.9120 | 19.23 |
| Cross-network attention | 0.8234 | 0.0162 | 0.9150 | 19.33 |
| DropEdge | 0.8162 | 0.0206 | 0.9141 | 18.93 |
| GraphMAE | 0.8131 | 0.0202 | 0.9135 | 18.77 |
| Focal loss | 0.7676 | 0.0157 | 0.8874 | 18.63 |
| Published EMGNN architecture | 0.8123 | 0.0181 | 0.9072 | 19.10 |
| Ungated additive control | 0.8021 | 0.0197 | 0.9025 | 19.03 |
| Static channel gate | 0.8114 | 0.0191 | 0.9086 | 19.20 |

Sources are the [seven-method summary](metrics/summary.csv) and [trained control summary](controls/control_summary.csv). The first two rows are repeated in the control summary for comparison. The study comprises 270 distinct fits. Each method uses 30 fits. Fold SD is the sample standard deviation across ten three-seed AP means. Hits count known benchmark positives. All differences use unrounded scores.

### Which statistical question does each table answer?

| Comparisons | Difference and interpretation | Files |
|---|---|---|
| Five primary AP tests | Each extension minus reconstruction. The published EMGNN architecture is a descriptive comparator. | [Original tests](metrics/contrasts.csv), [variance sensitivity](metrics/sensitivity.csv), [EMGNN](metrics/gate_vs_emgnn.csv) |
| Four exploratory AP tests | Dynamic gate minus each other extension. The baseline row in the export retains the original five-test adjustment. | [Direct comparisons](gate/comparisons.csv), [rankings](gate/rankings.csv) |
| Two secondary AP tests | Dynamic gate minus each separately fitted control. The controls were specified after the initial results were known. | [Tests](controls/control_contrasts.csv), [individual folds](controls/control_folds.csv), [variance sensitivity](controls/control_sensitivity.csv) |
| Six-test sensitivity | Joint adjustment of the four exploratory and two secondary contrasts. The static-gate adjusted p changes from 0.0307 to 0.1229. | [Combined comparison family](controls/six_contrasts.csv) |
| Disagreement interactions | Compute the AP advantage in the upper third minus that in the lower third. These strata depend on the observed outcome. | [Original interactions](gate/interactions.csv), [control interactions](controls/control_interactions.csv) |

The [fixed partitions](../../evaluation/splits_v1/manifest.json) have seeds 261213 and 261214 for two repeats of stratified five-fold cross-validation. Match observations by `repeat`, `fold`, `seed` and `split_hash`. A fit is uniquely identified by `key`. Each [initial](metrics/runs.csv) and [additional](controls/control_runs.csv) fit used validation loss for checkpoint selection. Test scores were computed after selection. A separate local backup queue was excluded in full before comparing test scores. All 60 added fits used the same [V100 environment](controls/environment.json).

The analysis uses average precision (AP), weighted by recall increments. Paired differences are averaged over three seeds in each fold. The corrected standard error is the sample SD of the ten fold differences times the square root of `0.1 + r`. The nominal ratio is `r = 0.25`. The alternative ratio, about 0.0803, includes additional training representatives. Tests are two-sided with nine degrees of freedom. Intervals are individual 95% intervals. Holm adjustments apply within the families specified above. Folds share a graph and overlapping training records. The [original](../../evaluation/plan/protocol.json), [diagnostic](gate/analysis_plan.md) and [control](../../controls/PROTOCOL.md) plans document their respective scopes.

## Guide to the remaining tables

- **Partition counts and variation.** [Counts](metrics/counts.csv) give training, validation and test sizes. [Folds](metrics/folds.csv), [paired differences](metrics/fold_differences.csv) and [repeat summaries](metrics/repeats.csv) retain the split-level estimates.
- **Shortlists.** [Top-20 membership](metrics/top20_memberships.csv) uses anonymous keys assigned within each split. An integer has no shared meaning across different partitions. The [paired lists](metrics/shortlists.csv) report how many entries and positives entered or left the list. [Seed pairs](metrics/seed_pairs.csv) quantify variation when only the initialization changes.
- **Attribution.** [Mean profiles](attribution/mean_profiles.csv) cover 64 features. `common199` uses the same 199 held-out positives for all three historical checkpoints. `unflagged196` removes three records with potential identifier overlap. `legacy20` uses the original checkpoint-specific targets. Compare [reference choices](attribution/reference_pairs.csv), [checkpoints](attribution/checkpoint_pairs.csv), [legacy feature orders](attribution/legacy_reproduction.csv) and [numerical residuals](attribution/numerics.csv). The negative reference uses explicitly negative training labels.
- **Network and candidate analyses.** [Label mixing](diagnostics/network_homophily_summary.csv) is computed on each labelled subgraph. The [original](diagnostics/hallmark_ora.csv) and [filtered](diagnostics/ora_filtered.csv) over-representation analyses use 14,747 and 13,603 background symbols respectively. The [preranked analysis](diagnostics/hallmark_preranked.csv) uses the original historical ranking and 1,000 permutations. A reported empirical zero is limited by permutation resolution.
- **Frozen-model interventions.** [Per-fit replay](gate/replay.csv), [perturbations](gate/perturbation_runs.csv) and [summaries](gate/intervention_summary.csv) describe fixed means, degree-matched reassignment and an all-smoothed extreme. The [residual weights](gate/residual_weights.csv) and [summaries](gate/residual_summary.csv) describe the fitted mixtures. The [static coefficients](controls/static_coefficients.csv) come from the independently trained static control.
- **Local disagreement.** [Coverage](gate/coverage.csv) and the [coverage summary](gate/coverage_summary.csv) document eligibility and boundary ties. `union5` requires five distinct labelled training neighbours across the networks. `union1`, `cpdb5` and `degree` vary eligibility or grouping. [Run-level AP](gate/subgroup_runs.csv), [fold means](gate/by_fold.csv), [group summaries](gate/group_summary.csv) and [paired control groups](controls/control_groups.csv) give the underlying values. AP within a stratum depends on its ranking and cannot be averaged to recover overall AP.
- **CPU audit.** [All 270 reloads](audit/cpu_all.csv) cover 161,082 prediction rows across overlapping tasks. All 270 top-20 sets were preserved. The [new controls](controls/replay.csv) had a maximum absolute AP change below 0.00001. The [comparison audit](audit/cpu_comparisons.csv) repeats the five-, two- and six-test calculations using archived and CPU scores. No decision at 0.05 changed. The reported estimates use the original GPU scores.

The derived tables permit statistical replay. Exact retraining or verification of individual predictions also requires the archived inputs or weights described in the [training guide](../../evaluation/README.md). Evaluation on this shared graph provides no prospective validation of newly proposed genes.

OpenAI Codex assisted with implementation, computation, statistical checks and documentation.
