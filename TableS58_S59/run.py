"""Tables S58–S59. Fréchet boosting with all three candidate coordinates."""
from pathlib import Path
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
import paper

def draw(report, out):
    paper.copy(report,out,["numerical/tableS58.csv","numerical/tableS59.csv","supplement/fixed3_comparison.csv"])


if __name__ == "__main__":
    paper.study(__doc__, draw, ('fixed3',), plots=False)
