# Gate interventions and disagreement analyses

The [exploratory plan](../../results/repeated/gate/analysis_plan.md) was written after inspecting the initial repeated-evaluation results. The tests reuse the same dynamic-gate models and held-out genes. The independently [trained controls](../../controls/README.md) were fitted later.

From the repository root, use the public tables to verify the reported group totals, intervention contrasts, rankings and uncertainty estimates.

~~~sh
python3 -m pip install -r results/repeated/requirements.txt
python3 results/repeated/check_gate.py
~~~

## Full replay from study archives

This requires the original [evaluation environment](../README.md), six reconstructed matrices, the original 210 job archives and their reports under `evaluation/runs/formal`. The independent graph check also needs the original crosswalk at `evaluation/splits_v1/identifier_groups.csv`. Those inputs are outside the public release. Work on a copy, since replay regenerates local files under `evaluation/diagnostics/work` and `evaluation/diagnostics/tables`.

~~~sh
python3 evaluation/diagnostics/intervene.py
python3 evaluation/diagnostics/strata.py
python3 evaluation/diagnostics/verify.py
~~~

The [interventions](intervene.py) keep the selected weights fixed in each of the 30 gate models. They replace gate vectors by per-network channel means, reassign them inside degree bins, or force the smoothed branch alone. The three reassignments use seeds 7001–7003. Metrics are averaged after scoring each permutation. The all-smoothed intervention is an extreme diagnostic.

The [subgroup analysis](strata.py) pools unique one-hop training representatives across the six networks. It forms the upper and lower thirds of disagreement within each test class using fractional weights for ties. The main rule requires five training neighbours. These groups use test labels retrospectively. The [independent check](verify.py) rebuilds neighbourhoods from the source matrices and verifies 810 weighted AP values and five interaction estimates.

[Intervention results](../../results/repeated/gate/intervention_summary.csv) · [Group AP](../../results/repeated/gate/group_summary.csv) · [Interaction estimates](../../results/repeated/gate/interactions.csv)

## Historical enrichment

[check_background.py](check_background.py) recomputes the original and filtered over-representation analyses with an archived ranking, identifier crosswalk and Hallmark gene sets. Pass the paths to those files and a local output folder in that order. The supplied [original](../../results/repeated/diagnostics/hallmark_ora.csv) and [filtered](../../results/repeated/diagnostics/ora_filtered.csv) summaries use the same top 200 symbols. The raw per-gene ranking and gene set library are excluded.

OpenAI Codex assisted with programming, execution, checks and documentation.
