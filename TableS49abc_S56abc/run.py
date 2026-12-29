"""Tables S49a–c and S56a–c. Regional errors, edges and win counts."""
from pathlib import Path
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
import paper

def draw(report, out):
    paper.copy(report,out,[f"numerical/tableS{n}{letter}.csv" for n in (49,56) for letter in "abc"])
    paper.copy(report,out,["regions","edges"])


if __name__ == "__main__":
    paper.study(__doc__, draw, ('designs', 'spatial'), plots=False)
