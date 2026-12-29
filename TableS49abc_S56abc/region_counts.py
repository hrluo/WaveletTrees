"""Rebuild the S56a–c win counts from unrounded paired regional differences."""
import csv
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REGIONS = ["all", "high_sharp", "small_flat"]
QUANTITIES = ["mse", "squared_bias", "variance"]


def build(output, differences=HERE / "regional_paired_differences.csv"):
    groups = defaultdict(dict)
    with differences.open() as f:
        for row in csv.DictReader(f):
            key = (row["rho"], row["label"], row["region"])
            if row["signal"] in groups[key]:
                raise ValueError(f"Duplicate signal in {key}")
            groups[key][row["signal"]] = [float(row[q]) for q in QUANTITIES]
    counts = {}
    for key, signals in groups.items():
        if set(signals) != {f"{s}{i}" for s in "ABC" for i in (1, 2, 3)}:
            raise ValueError(key)
        counts[key] = [sum(x > 0 for x in column) for column in zip(*signals.values())]
    with (output / "regional_win_counts.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rho", "comparator", "region", *QUANTITIES])
        for key, values in counts.items():
            writer.writerow([*key, *values])
    templates = (HERE.parents[1] / "tables/templates/region_counts.tex").read_text()
    seen = set()
    for noise, block in zip(("0.1", "0.3", "0.5"), re.findall(r"\\begin\{table\}.*?\\end\{table\}", templates, re.S), strict=True):
        for line in block.splitlines():
            cells = line.removesuffix(r"\\").strip().split(" & ")
            if len(cells) != 4 or " / " not in cells[1]:
                continue
            label = cells[0].replace(r"\'e", "é").removeprefix("Unrotated ")
            for region, printed in zip(REGIONS, cells[1:]):
                key = (noise, label, region)
                if key in seen or counts[key] != [int(x) for x in printed.split("/")]:
                    raise ValueError(key)
                seen.add(key)
    if len(seen) != 117 or seen != set(counts):
        raise ValueError("Expected 13 comparators in 3 regions at 3 noise levels")

