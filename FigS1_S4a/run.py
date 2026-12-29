"""Figures S1–S4a. Pass a figure label to refit it or use --report to extract the saved-score plots."""
from pathlib import Path
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
import paper

if __name__ == "__main__":
    if "--report" not in sys.argv:
        paper.execute("images",*sys.argv[1:])
    else:
        import argparse
        from pypdf import PdfReader, PdfWriter
        p=argparse.ArgumentParser(description=__doc__)
        p.add_argument("--report",required=True,type=Path)
        p.add_argument("--output",required=True,type=Path)
        a=p.parse_args()
        paper.inventory()
        src=a.report/"images"
        pages=PdfReader(src/"images.pdf").pages
        a.output.mkdir(parents=True)
        for label,subset in [("S1",[pages[0]]),("S2",pages[1:-2]),("S4",[pages[-2]]),("S4a",[pages[-1]])]:
            pdf=PdfWriter()
            for page in subset: pdf.add_page(page)
            with (a.output/("Fig"+label+".pdf")).open("xb") as f: pdf.write(f)
        paper.copy(src,a.output,[f.name for f in sorted(src.glob("S*"))])
        print("Figure S3 scores are included. Image panels require the local BSDS inputs.")
