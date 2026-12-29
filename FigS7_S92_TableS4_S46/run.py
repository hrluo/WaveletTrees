"""Figures S7–S92 and Tables S4–S46. One paired comparison and table per setting. Use --fit benchmark with split 0 for maps."""
from pathlib import Path
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
import paper

def draw(report, out):
    import csv
    from pypdf import PdfReader, PdfWriter
    src=report/"tables"
    pages=PdfReader(src/"paired_comparisons.pdf").pages
    tables=sorted((src/"setting_tables").glob("S*.tex"))
    assert len(pages)==len(tables)==43
    paper.copy(src,out,["setting_statistics.csv","paired_by_split.csv"])
    with (out/"index.csv").open("x",newline="") as f:
        index=csv.writer(f)
        index.writerow(["figures","table","case_id"])
        for i,(tab,page) in enumerate(zip(tables,pages)):
            label,case=tab.stem.split("_",1)
            assert int(label[1:])==4+i
            assert case in "".join(page.extract_text().split()), (case,i)
            pair=f"S{7+2*i}_S{8+2*i}"
            index.writerow([pair,f"S{4+i}",case])
            paper.copy(tab.parent,out,[tab.name])
            pdf=PdfWriter()
            pdf.add_page(page)
            with (out/f"Fig{pair}_{case}_paired.pdf").open("xb") as g:
                pdf.write(g)
    print("Saved scores give paired plots. Use a new fit including replication 0 for the sphere panels.")


if __name__ == "__main__":
    paper.study(__doc__, draw, ('benchmark',), plots=True)
