"""Build the four-column setting tables from matched outer-test scores."""
import csv
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import math
import re
import statistics

ROOT = Path(__file__).resolve().parents[1]
METHODS = {
    "boost": "Boost", "rrb": "RR Boost", "rre": "RR Forest", "spca": "SPCA Forest",
    "frechet_forest": r"Fr\'echet Forest", "frechet_boost": r"Fr\'echet Boost",
    "rr_frechet_forest": r"RR Fr\'echet Forest", "rr_frechet_boost": r"RR Fr\'echet Boost",
    "spherical_gp": "Spherical GP", "spherical_krr": "KRR", "ordinary_kriging": "Kriging",
    "wahba_spline": "TPS Wahba", "sphere_tps": "TPS Chordal", "spherical_harmonic_regression": "Harmonics",
}
TABLE = re.compile(r"\\begin\{table\}.*?\\end\{table\}", re.S)
LABEL = re.compile(r"\\label\{supp:tab:union-([^}]+)\}")
BODY = re.compile(r"(\\midrule\n)(.*?)(\n\\bottomrule)", re.S)


def scores(source=None):
    by_case = defaultdict(lambda: defaultdict(dict))
    with (source or ROOT / "benchmark/reference/replication_mse.csv").open() as f:
        for row in csv.DictReader(f):
            items = by_case[row["case_id"]][row["method"]]
            rep = int(row["replication"])
            value = float(row["test_mse"])
            if rep in items or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid or duplicate test score: {row}")
            items[rep] = value
    if len(by_case) != 43:
        raise ValueError("Expected 43 cases")
    for case, methods in by_case.items():
        if set(methods) != set(METHODS) or any(set(v) != set(range(20)) for v in methods.values()):
            raise ValueError(f"Incomplete matched scores for {case}")
    return by_case


def scaled_display(value, digits, scale_power):
    number = Decimal(str(value)).scaleb(scale_power)
    if not number:
        return "0"
    unit = Decimal(1).scaleb(number.adjusted() + 1 - digits)
    rounded = number.quantize(unit, rounding=ROUND_HALF_UP)
    unit = Decimal(1).scaleb(rounded.adjusted() + 1 - digits)
    return format(rounded.quantize(unit), "f")


def significant_cells(row):
    # A few entries omit a trailing decimal zero. Compare the numbers exactly
    # while still checking the TeX macros, method labels, boldface and win counts.
    return re.sub(r"\{(-?\d+\.\d+)\}", lambda m: "{" + format(Decimal(m[1]).normalize(), "f") + "}", row)


def render_rows(case, methods):
    simulated = "_noise" in case
    scale = 3 if simulated or case.startswith("giss_") else -3 if case.startswith("etopo_") else 0
    macro = r"\simulationpair" if simulated else r"\observedpair"
    best = min(methods, key=lambda key: statistics.mean(methods[key].values()))
    for key, label in METHODS.items():
        mse = [methods[key][i] for i in range(20)]
        gaps = [x - methods["rrb"][i] for i, x in enumerate(mse)]
        mean, sd = statistics.mean(mse), statistics.stdev(mse)
        delta, se = statistics.mean(gaps), statistics.stdev(gaps) / math.sqrt(len(gaps))
        def fmt(x, digits):
            return scaled_display(x, digits, scale)
        first = macro + "{" + fmt(mean, 3) + "}{" + fmt(sd, 2) + "}"
        second = macro + "{" + fmt(delta, 3) + "}{" + fmt(se, 2) + "}"
        wins = sum(x > 0 for x in gaps)
        line = [r"\textbf{" + label + "}" if key == best else label, first,
                "Reference" if key == "rrb" else second, "--" if key == "rrb" else f"{wins}/20"]
        yield " & ".join(line) + r" \\", [case, key, 10.0**scale, mean, sd, delta, se, wins if key != "rrb" else ""]


def build(output, verify=True, source=None):
    raw = scores(source)
    templates = (ROOT / "tables/templates/setting_tables.tex").read_text()
    target = output / "setting_tables"
    target.mkdir()
    seen = set()
    with (output / "setting_statistics.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case_id", "method", "display_multiplier", "mean_mse", "mse_sd",
                         "mean_comparator_minus_rrb", "paired_mcse", "rrb_wins"])
        for n, table in enumerate(TABLE.findall(templates), 4):
            case = LABEL.search(table)[1]
            if case in seen:
                raise ValueError(case)
            seen.add(case)
            rows = []
            for row, numerical in render_rows(case, raw[case]):
                rows.append(row)
                writer.writerow(numerical)
            body = BODY.search(table)
            if not body:
                raise ValueError(f"Missing table body: {case}")
            generated = "\n".join(rows)
            if verify and significant_cells(generated) != significant_cells(body[2]):
                pairs = zip(rows, body[2].splitlines())
                first = next(((a, b) for a, b in pairs if significant_cells(a) != significant_cells(b)), ("unexpected row count", ""))
                raise ValueError(f"Table S{n} ({case}): generated {first[0]!r}; printed {first[1]!r}")
            # Preserve the typesetter’s optional trailing zeros only after an
            # exact numeric and structural comparison against the computed row.
            if significant_cells(generated) == significant_cells(body[2]):
                precision = iter(re.findall(r"\{(-?\d+(?:\.\d+)?)\}", body[2]))
                def match_decimals(m):
                    token = next(precision)
                    places = len(token.partition(".")[2])
                    return "{" + format(Decimal(m[1]), f".{places}f") + "}"
                generated = re.sub(r"\{(-?\d+(?:\.\d+)?)\}", match_decimals, generated)
            (target / f"S{n:02d}_{case}.tex").write_text(table[:body.start(2)] + generated + table[body.end(2):] + "\n")
    if seen != set(raw):
        raise ValueError("Some setting tables are missing")

