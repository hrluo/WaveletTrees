"""Figures S5–S6 and Tables S2, S3 and S3a. Tuning and first-place counts."""
from pathlib import Path
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
import paper

def draw(report, out):
    import csv, json, zipfile
    paper.copy(report,out,[("supplement/selected_counts_overall.pdf","FigS5.pdf"),
                           ("supplement/selected_counts_learning_rate.pdf","FigS6.pdf"),
                           ("supplement/mtry_counts.csv","tableS3.csv"),"tables/tableS3a.csv"])
    with zipfile.ZipFile(paper.SHARED/"inputs.zip") as z:
        templates=json.loads(z.read("experiments/benchmark.json"))["tree"]["templates"]
    assert len(templates)==7
    with (out/"tableS2.csv").open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["max_depth","min_points","sigma_multiplier","tau","method"])
        writer.writeheader()
        writer.writerows(templates)


if __name__ == "__main__":
    paper.study(__doc__, draw, ('benchmark',), plots=True)
