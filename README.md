# HeteroDriverGNN

HeteroDriverGNN studies how a feature-wise gate changes cancer gene rankings on six protein interaction networks. The gate combines a graph-convolution output with its difference from the layer input. The model then integrates network copies of each gene. The 64 inputs summarize mutation frequency, methylation, expression and copy-number alterations in 16 tumour types.

## Repeated evaluation

Use [evaluation](evaluation/README.md) for the repeated, stratified analysis. Every method uses the same [ten stored partitions](evaluation/splits_v1/manifest.json) and three initialization seeds. The [job grid](evaluation/plan/jobs.csv) records the split hash for every fit. The comparison includes a reconstructed baseline, five extensions and a separate implementation of the published EMGNN architecture.

Run the integrity check with Python 3.12 from the repository root.

~~~sh
python3 evaluation/replay.py
~~~

This check needs no GPU, data download or external Python package. It verifies the split files, uniqueness and coverage of the representative gene keys, the training and analysis code listed in the protocol, and the 210 planned jobs. See the [reproduction instructions](evaluation/README.md) for statistical replay, full training requirements, checkpoint recovery and data limitations.

The primary endpoint is average precision. Comparisons first average matched seed differences within a fold. The analysis uses ten fold means, a repeated-cross-validation variance correction and Holm adjustment across the five extensions. The published architecture provides a descriptive comparison. The experiment measures recovery of existing annotations on a shared graph. Prospective biological validation would require independent evidence.

## Earlier experiments

The top-level `src/`, `experiments/`, `scripts/` and `results/` directories retain the original development work. The earlier results used a single outer test set. Full matching of historical baseline partitions cannot be established. Use the fixed partitions and evaluation code above for the repeated comparison. The earlier headline effect and publication-status statement have been removed from this README.

## Sources and attribution

- [EMOGI](https://doi.org/10.1038/s42256-021-00325-y) and [preprocessing resources](https://github.com/schulter/EMOGI)
- [EMGNN](https://doi.org/10.1093/bioinformatics/btad643) and [reference implementation](https://github.com/zhanglab-aim/EMGNN/tree/4e03998505dda9b4334b2b85c380e599c9dd42cf)
- [Project license](LICENSE) and [upstream reference license](evaluation/reference/LICENSE)

OpenAI Codex assisted with implementation, testing, statistical checks and documentation. The evaluation files identify the exact protocol and inputs used.
