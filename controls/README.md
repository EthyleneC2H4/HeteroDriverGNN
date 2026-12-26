# Trained gate controls

Two models were trained from scratch on the same six networks, [assignments](../evaluation/splits_v1/manifest.json) and initialization seeds as the [initial seven methods](../evaluation/README.md). The [design note](PROTOCOL.md) records the two secondary questions and the timing of their specification. The 60 new fits reuse the test partitions of the original analysis. The original 30 dynamic-gate fits are the comparator.

| Model | Parameters | What changes |
|---|---:|---|
| Dynamic gate | 49,864 | A node- and channel-specific mixture of smoothed and residual features |
| `matched` | 49,864 | An ungated additive branch with the same number of trainable parameters |
| `static` | 25,288 | One weight per layer and channel, shared across nodes and networks |

[Model definitions](control_models.py) · [Formal job grid](plan/formal/jobs.csv) · [Formal protocol](plan/formal/protocol.json) · [Per-fit results](../results/repeated/controls/control_runs.csv) · [Fold differences](../results/repeated/controls/control_folds.csv)

The source fingerprint of the original seven methods is fixed by [commit c67e797](https://github.com/EthyleneC2H4/HeteroDriverGNN/tree/c67e79711663930da43bffd6fa36328810f4974e/evaluation). The control protocol ID is `eac466603a2814555bf57882c80fffbd87a061da39da39abe6f3044b86245adf`. The stored plans include the training code hashes and the split digest for each job.

## Replay with public files

Use Python 3.12 from the repository root. The first command needs only the standard library. The other commands reconstruct all six comparison tables in `controls/replayed`. For an automatic comparison with the deposited tables, run `python3 verify_study.py --statistics` after installing the statistical requirements.

~~~sh
python3 verify_study.py
python3 -m pip install -r results/repeated/requirements.txt
python3 controls/paired_controls.py results/repeated/metrics/runs.csv \
    results/repeated/controls/control_runs.csv \
    --groups results/repeated/controls/control_groups.csv --output controls/replayed
~~~

In each fold the three seed-paired differences are averaged before estimating uncertainty across ten folds. The [two secondary tests](../results/repeated/controls/control_contrasts.csv), [alternative variance correction](../results/repeated/controls/control_sensitivity.csv), [six-comparison sensitivity analysis](../results/repeated/controls/six_contrasts.csv) and [retrospective interactions](../results/repeated/controls/control_interactions.csv) are reported separately. The [initial five comparisons](../results/repeated/metrics/contrasts.csv) retain their original adjustment.

## Refit with matching inputs

The public checkout excludes the processed matrices and model archives. Exact fitting requires the six HDF5 files in [evaluation/SHA256SUMS](../evaluation/SHA256SUMS) at the indicated paths under `evaluation/`. A fresh download of the upstream dataset may differ. Use Linux or macOS for the training utilities. Install PyTorch for the target system first. The [control environment](../results/repeated/controls/environment.json) used PyTorch 2.5.1 with CUDA 12.4 on one V100. The initial study used an RTX 4080 SUPER. Hardware can affect optimization even with matched seeds.

~~~sh
python3 -m pip install -r evaluation/requirements.txt statsmodels==0.14.0
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q controls
python3 controls/launch.py plan --profile formal --output controls/runs
python3 controls/launch.py run --profile pilot --device cuda \
    --output controls/runs --backup controls/mirror --every 2
python3 controls/launch.py run --profile formal --device cuda \
    --output controls/runs --backup controls/mirror --every 25
python3 controls/launch.py verify --profile formal --output controls/runs
~~~

The check and pilot profiles use validation data for scoring. Only formal runs evaluate held-out test labels. The launcher writes checkpoints and a second copy at the requested interval. On interruption, repeat the same run command with the same environment. It validates the saved state, skips finished fits and resumes the remaining work. The two sample directories are local to the checkout. To protect against loss of an instance, store the mirror on a separate volume and keep a verified copy off the training host.

To restore from an existing verified mirror, use the following command with the appropriate backup directory before resuming.

~~~sh
python3 controls/launch.py restore --profile formal --output controls/runs --backup controls/mirror
~~~

## Full archive checks

These steps require matching matrices and the original job archives in `evaluation/runs/formal` and `controls/runs/formal`, including their audited reports. Use trusted archives in a separate working copy. No fitting is needed. Commands write only local derived files in ignored directories.

~~~sh
python3 controls/audit/rebuild_membership.py
python3 controls/audit/derive.py --study . --source controls/runs
python3 controls/audit/independent_controls.py . controls/runs
python3 controls/audit/checkpoint_replay.py --source controls/runs --out controls/audit/results/replay.csv
python3 controls/audit/cpu_audit.py evaluation evaluation/runs/formal \
    controls/runs/formal controls/audit/results/cpu_all.csv
~~~

The first three scripts rebuild training-neighbour membership, compute paired contrasts and independently check the results against the training records. The last two reload the selected weights on CPU. See the [CPU comparison table](../results/repeated/audit/cpu_comparisons.csv) for the effect of numerical differences. The [gate intervention code](../evaluation/diagnostics/README.md) covers separate analyses of already fitted models.

OpenAI Codex assisted with programming, execution, testing and documentation.
