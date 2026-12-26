# Reproducing the repeated CPDB analysis

Run these commands from the evaluation directory. This guide covers the original seven methods. For the full 270 fits see the [additional controls](../controls/README.md) and [derived results](../results/repeated/README.md). The original training source and protocol are unchanged.

## 1. Verify the deposited experiment

~~~sh
python3 replay.py
~~~

[The manifest](splits_v1/manifest.json) fixes ten files of train, validation and test keys. A key is the literal pair of a stable identifier and symbol. Preserve empty strings. Do not join on symbol alone. The original metadata field "mode" remains "draft" because changing it would change the input fingerprint. The formal training plan used these bytes. This deposit records the executed design and does not establish prospective registration.

- Manifest SHA-256 is 9948d6e88bd48d3b78a4d7ab5c464171e28491940bbe457eed1f5403263af7f1.
- [Formal protocol](plan/protocol.json) has internal ID d78e1c58721ecbae570bf24b6b7f688337184288c3986f98b1fdd501dc776814.
- [Assignments](splits_v1/counts.csv) cover 2,983 labelled CPDB representatives exactly once per repeat. The 5,282 other representatives contribute training labels only. Each test set contains 596 or 597 records. Validation uses 239 CPDB records. Each split has 21 jobs in [jobs.csv](plan/jobs.csv).
- For grouping, use the transitive closure of matching nonempty identifiers or symbols after case normalization and removal of identifier version suffixes. Include unlabelled bridges. Select one labelled pair per group, preferring CPDB and otherwise the lexicographically smallest pair. Reject conflicting labels. See design.py for the full rules.
- Sort the CPDB keys and use shuffled stratified five-fold splitting with seeds 261213 and 261214. Within the remaining CPDB keys, select 10% for stratified validation with seed 10 times the repeat seed plus the one-based fold number. Models use seeds 72, 1 and 2. Do not regenerate splits for individual methods.

## 2. Replay the statistical tables

For Python 3.12 install the statistical dependencies below. Use the deposited [210-row run table](../results/repeated/metrics/runs.csv). The script validates job identities, partition digests, counts and metrics before rebuilding seven CSV tables. It requires neither a GPU nor the original HDF5 files.

~~~sh
python3 -m pip install numpy==1.26.4 scipy==1.12.0 scikit-learn==1.7.2
python3 replay.py ../results/repeated/metrics/runs.csv --out replayed
~~~

Average precision uses recall increments, without trapezoidal interpolation. Compute extension minus baseline at fixed split and seed, then average seeds within each fold. For the ten means use sample variance times (1/10 + 1/4) for the variance of the grand mean. Use a two-sided t reference with nine degrees of freedom. Holm adjustment covers the five planned AP contrasts. Individual intervals are unadjusted for multiplicity. The secondary correction uses the mean held-out/training size ratio. The EMGNN comparison and other endpoints are descriptive. A repeated split on this transductive graph is an internal test. It cannot measure prospective performance.

If verified per-job archives are available, add the following option. It checks test key order, scores, labels, cutoff ties and hit counts. The exploratory outputs report membership changes between methods at matched seeds and between all three seed pairs within methods. These summaries use the same test records multiple times.

~~~sh
python3 replay.py ../results/repeated/metrics/runs.csv --done runs/formal/done --out replayed
~~~

## 3. Train with the original inputs

The six processed HDF5 files were reconstructed from archived study inputs. The required relative paths and SHA-256 hashes are in [SHA256SUMS](SHA256SUMS). The matrices, original checkpoints and run archives are excluded from this distribution. Consult [EMOGI data resources](https://github.com/schulter/EMOGI) for the underlying benchmark. An upstream download can differ from this reconstruction. Exact retraining requires the matching files. Replacing a file, overriding a check or using other inputs changes the experiment.

The formal machine used Python 3.12.3, PyTorch 2.5.1+cu124, CUDA 12.4, PyG 2.7.0 and one RTX 4080 SUPER. Install the appropriate PyTorch build first, then the requirements below. Use Linux or macOS. The test suite skips input-dependent checks when all six matrices are absent. The launcher validates the six files and group membership before training. Full-batch training may vary slightly across devices and libraries.

~~~sh
python3 -m pip install -r requirements.txt
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q
bash run_server.sh plan
bash run_server.sh check --device cuda
bash run_server.sh formal --device cuda
bash run_server.sh verify --profile formal
bash run_server.sh report --profile formal
~~~

Use a separate output directory for any changed protocol. The check profile is a short validation-only test. Only the formal profile computes test metrics. Repeating the formal command resumes from the last valid state and skips completed jobs. The default snapshot interval is 25 steps. Set OUTPUT_DIR and BACKUP_DIR to different storage locations before launching. A second directory on the same disk cannot protect against loss of an instance. Pull the backup to a separate machine running the same version of this code.

~~~sh
python3 sync.py host-alias:/absolute/path/to/mirror/formal ./offsite/formal --watch 60
~~~

The receiver needs rsync and an SSH alias with a verified host key and key authentication. To recover, set BACKUP_DIR to the parent of the verified formal directory, run "bash run_server.sh restore --profile formal", then resume with matching software and inputs.

## 4. Attribution and provenance

[attribute.py](attribution/attribute.py) computes gene-wise integrated gradients for three historical gated checkpoints. [summarize.py](attribution/summarize.py) checks the target by feature grid, ranks the mean normalized profiles and compares reference choices. The analysis uses the archived training indices at each checkpoint. The negative reference includes only indexed training negatives. Unindexed genes have no role in either mean. The original checkpoint weights, target mapping and legacy attribution files are required under attribution/inputs for a new integration. The [aggregate profiles](../results/repeated/attribution/mean_profiles.csv) accompany this code. The [diagnostic guide](diagnostics/README.md) describes the frozen-gate experiments and the retrospective groups. New cross-validation checkpoints are a different population of models.

The [reference model](reference/model.py) is an adaptation of the [EMGNN source](https://github.com/zhanglab-aim/EMGNN/blob/4e03998505dda9b4334b2b85c380e599c9dd42cf/model.py). The header identifies the changes. Its [GPLv3 license](reference/LICENSE) is included. The benchmark loader follows the earlier project implementation. Upstream software and data retain their respective terms. OpenAI Codex assisted with the code, verification and documentation.
