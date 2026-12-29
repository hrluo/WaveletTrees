"""Tables 1 and 2. Simulated signals and observed maps, ranked by mean test MSE."""
from pathlib import Path
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
import paper

def draw(report, out):
    paper.copy(report/"tables",out,["table1.csv","table2.csv","paired_by_split.csv","all_methods.csv"])
    import csv
    for name,n in [("table1",27),("table2",16)]:
        with (out/(name+".csv")).open() as f:
            rows=list(csv.DictReader(f))
            assert len(rows)==n and len({r["case_id"] for r in rows})==n


if __name__ == "__main__":
    paper.study(__doc__, draw, ('benchmark',), plots=False)
