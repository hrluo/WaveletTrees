"""Tables S47–S48. Matched KRR kernel sensitivity for simulations and maps."""
from pathlib import Path
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
import paper

def draw(report, out):
    paper.copy(report,out,["numerical/tableS47.csv","numerical/tableS48.csv","supplement/krr_pairs.csv"])


if __name__ == "__main__":
    paper.study(__doc__, draw, ('krr',), plots=False)
