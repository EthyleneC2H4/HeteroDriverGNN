# HeteroDriverGNN

[Verify the files](#check-the-experiment-files) · [Results](#repeated-evaluation) · [Control protocol](controls/PROTOCOL.md) · [Data guide](results/repeated/README.md)

HeteroDriverGNN studies how a feature-wise gate changes cancer gene rankings across six protein interaction networks. Each node mixes a graph-convolution output with its difference from the layer input before integration across networks. The 64 inputs describe mutation frequency, methylation, expression and copy-number alterations in 16 tumour types.


[![A shared graph convolution and feature-wise gate combine the six interaction networks before classification.](architecture.png)](architecture.png)

**Study design**　2,983 labelled CPDB genes · 10 matched partitions · 210 initial fits · 60 follow-up control fits

## Check the experiment files

Run this integrity check from the repository root with Python 3.12. It uses only the standard library and needs no GPU or data download.

```console
$ python3 verify_study.py
Verified 10 partitions, 210 initial fits, 60 controls and CPU audit records for 161,082 predictions.
```

The check matches both job grids to the stored partitions, verifies the training source fingerprints and checks the deposited tables. To check the [initial 210 jobs](evaluation/plan/jobs.csv) alone, run `python3 evaluation/replay.py`.

To recompute the statistics from the supplied CSVs, run these commands in a Python 3.12 environment.

```sh
python3 -m pip install -r results/repeated/requirements.txt
python3 verify_study.py --statistics
```

This rebuilds seven original and six control tables in a temporary directory and compares them with the deposited estimates. It also checks the shortlists, attributions, gate interventions and subgroup analyses. See the [results and data guide](results/repeated/README.md) for the 45 study tables and two CPU audit tables.

## Repeated evaluation

Two repeats of stratified five-fold cross-validation covered 2,983 labelled CPDB genes. Each model used seeds 72, 1 and 2 on the same [ten partitions](evaluation/splits_v1/manifest.json). The [initial comparison](evaluation/README.md) used a reconstruction, five extensions and the published EMGNN architecture. The [two additional controls](controls/PROTOCOL.md) were specified after inspecting the initial results. Each was trained from scratch on all 30 partition–seed combinations. The two comparisons reuse the original 30 dynamic-gate fits.

Cross-network attention had the highest [mean average precision (AP)](results/repeated/metrics/summary.csv) at 0.8234. The dynamic gate scored 0.8190. In the [five primary comparisons](results/repeated/metrics/contrasts.csv) against the reconstruction, no extension showed a significant AP increase after Holm adjustment. The tested focal-loss configuration reduced AP.

[![Mean AP differences against reconstruction, additive and static controls were +0.0064, +0.0169 and +0.0076. The first interval crosses zero.](docs/assets/ap-contrasts.svg)](docs/assets/ap-contrasts.svg)

<details>
<summary>Estimates, intervals, fold counts and adjusted p values</summary>

| Comparator | Mean AP | Gate minus comparator | Individual 95% interval | Folds favouring gate | Holm-adjusted p |
|---|---:|---:|---:|---:|---:|
| [Reconstruction](results/repeated/metrics/contrasts.csv) | 0.8125 | +0.0064 | −0.0043 to +0.0172 | 7/10 | 0.4761 |
| [Ungated additive model](results/repeated/controls/control_contrasts.csv) | 0.8021 | +0.0169 | +0.0053 to +0.0285 | 10/10 | 0.0188 |
| [Static channel gate](results/repeated/controls/control_contrasts.csv) | 0.8114 | +0.0076 | +0.0009 to +0.0142 | 9/10 | 0.0307 |

</details>

Differences use unrounded AP values. The first row uses the five primary tests. The last two use a separate two-test adjustment. Including four other extensions in a [six-comparison sensitivity analysis](results/repeated/controls/six_contrasts.csv) gave adjusted p values of 0.0470 for the additive model and 0.1229 for the static gate. The additive model matched the gate's 49,864 parameters, but their [median selected epochs](results/repeated/controls/control_summary.csv) differed substantially. The static gate had fewer parameters. These comparisons leave uncertainty about the contribution of node-specific mixing.

## What changes in the rankings?

- [Shortlists](results/repeated/metrics/shortlists.csv) changed by 3.6 of 20 genes on average when switching from the reconstruction to the gate. The mean increase in benchmark positives was 0.5 per list.
- [Reassigning learned gates](results/repeated/gate/intervention_summary.csv) reduced overall AP. In the [high-disagreement group](results/repeated/gate/group_summary.csv), AP increased from 0.6630 to 0.6966. The [original](results/repeated/gate/interactions.csv) and [control](results/repeated/controls/control_interactions.csv) analyses leave a benefit specific to heterophily unresolved. These retrospective groups depend on the test labels.
- [Integrated gradients](results/repeated/attribution/reference_pairs.csv) were compared on 199 common held-out positives across three historical checkpoints. Replacing the zero reference with the training mean changed the leading molecular feature in two checkpoints.

## Reproduction and limits

The [original training guide](evaluation/README.md) and [control guide](controls/README.md) cover model fitting, checkpoint recovery and full replay. The public files include split assignments, software and derived results. Exact retraining requires six reconstructed matrices matching the [input hashes](evaluation/SHA256SUMS). Loading individual models requires the archived weights. Neither is distributed here. The evaluation measures recovery of existing annotations on a shared graph. External performance and the yield of prospective laboratory testing remain unknown.

Earlier development code and single-split results remain available. See the [evidence map](results/RESULT_PROVENANCE.md) for how those records relate to the repeated evaluation. Matching of the historical baseline partitions could not be confirmed.

## Sources and attribution

- [EMOGI](https://doi.org/10.1038/s42256-021-00325-y) and [preprocessing resources](https://github.com/schulter/EMOGI)
- [EMGNN](https://doi.org/10.1093/bioinformatics/btad643) and [reference implementation](https://github.com/zhanglab-aim/EMGNN/tree/4e03998505dda9b4334b2b85c380e599c9dd42cf)
- [Project license](LICENSE) and [upstream reference license](evaluation/reference/LICENSE)

OpenAI Codex assisted with implementation, execution, statistical checks and documentation.
