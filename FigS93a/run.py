"""Figure S93a. B3 shared first tree. Use --fit shared to fit, rescore and draw the stage-wise diagnostic."""
from pathlib import Path
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
import paper

def draw(report, out):
    paper.copy(report,out,["B3","aligned/B3_regions.csv","aligned/B3_paired_noise_changes.csv","supplement/B3_tuning_medians.csv"])
    print("Use --fit shared --work PATH for the full shared-tree plot. The report contains B3 summaries only.")


if __name__ == "__main__":
    paper.study(__doc__, draw, ('shared', 'fixed1'), plots=False)
