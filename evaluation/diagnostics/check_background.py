"""Sensitivity of archived over-representation estimates to indexed gene symbols.

Supply the study ranking CSV, the labelled-record identifier crosswalk, the
archived Hallmark GMT file and an output directory. No network requests.
"""

import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.stats import hypergeom, false_discovery_control


def normalized(name):
    return name.strip().upper()


def evaluate(names, pathways):
    population = set(names)
    selected = set(names[:200])
    assert len(population) == len(names) and len(selected) == 200
    rows = []
    for term, genes in pathways.items():
        size = len(genes & population)
        hits = len(selected & genes)
        p = hypergeom.sf(hits - 1, len(names), size, 200)
        rows.append(
            dict(
                term=term,
                overlap_count=hits,
                selected_count=200,
                term_size_in_universe=size,
                universe_size=len(names),
                p_value=p,
            )
        )
    for row, q in zip(
        rows, false_discovery_control([r["p_value"] for r in rows], method="bh")
    ):
        row["fdr_bh"] = q
    return sorted(rows, key=lambda x: (x["fdr_bh"], x["p_value"], x["term"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["ranked", "groups", "gmt", "out"]:
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    with args.groups.open() as f:
        labelled = list(csv.DictReader(f))
    known = {normalized(r["symbol"]) for r in labelled}
    positive = {normalized(r["symbol"]) for r in labelled if int(r["label"]) == 1}
    with args.ranked.open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r["consensus_rank"]) for r in rows] == list(range(1, 15158))
    names = list(dict.fromkeys(normalized(r["Name"]) for r in rows))
    trimmed = [x for x in names if x not in known]
    print(
        "Names, labelled matches, positive matches, retained, top 200 unchanged:",
        len(names),
        len(set(names) & known),
        len(set(names) & positive),
        len(trimmed),
        trimmed[:200] == names[:200],
    )
    pathways = {}
    for line in args.gmt.read_text().splitlines():
        term, _, *genes = line.split("\t")
        pathways[term] = {normalized(g) for g in genes if g}
    assert len(pathways) == 50 and len(labelled) == 8640
    args.out.mkdir(exist_ok=True, parents=True)
    for folder, ns in [("all", names), ("filtered", trimmed)]:
        result = evaluate(ns, pathways)
        print(folder, sum(r["fdr_bh"] < 0.05 for r in result), result[0])
        with (args.out / f"ora_{folder}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(result[0]))
            writer.writeheader()
            writer.writerows(result)


if __name__ == "__main__":
    main()
