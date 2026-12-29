"""Tables S1 and S1a. Export the two descriptive tables, which do not involve model fits."""
from pathlib import Path
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
import paper

import argparse
import csv

COSTS=[
    ("Method","Training cost per fitted configuration"),
    ("balance, balance4 or adapt","O(D(n+C1)) = O(Dn(1+L))"),
    ("adapt_vertex","O(D(n^2+C2)) <= O(D n^2 (1+L))"),
    ("Random Rotation Forest","O(M(D^3+nD^2+T_tree))"),
    ("Rotation Forest (Euclidean block PCA)","O(M(bnD^2/K+D^3/K^2+nD^2/K+T_tree))"),
    ("SPCA Forest (D=3)","O(M(n+T_tree))"),
    ("Dense spherical GP","O(n^3) per candidate fit for fixed D")]
FAMILIES=[
    ("Method","Key reference","Domain","Data-driven partition","Base measure","Ensemble diversity"),
    ("Dyadic wavelets","Daubechies (1992), Donoho et al. (1995)","Images","No","Lebesgue","None"),
    ("SHAH","Fryzlewicz and Timmermans (2016)","Images","Yes*","Counting","None"),
    ("WARP","Li and Ma (2022)","Images","Yes*","Counting","Cyclic spinning"),
    ("Random Forest","Breiman (2001)","Euclidean","Yes","Empirical","Stochastic splits"),
    ("BART","Chipman, George, and McCulloch (2010)","","","",""),
    ("UHWT","This work","Triangulable","Yes","Empirical","None"),
    ("UHWT boost","This work","Triangulable","Yes","Empirical","Boosting"),
    ("RRE (with UHWT)","Blaser and Fryzlewicz (2016)","Sphere","Yes","Empirical","QR rotations"),
    ("RotF (with UHWT)","Rodriguez, Kuncheva, and Alonso (2006)","Surface","Yes","Empirical","PCA rotations"),
    ("RotF (with sPCA)","Rodriguez, Kuncheva, and Alonso (2006), Luo, Purvis, and Li (2024)","Sphere","Yes","Empirical","sPCA rotations")]

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    out=p.parse_args().output
    paper.inventory()
    out.mkdir(parents=True)
    (out/"notes.txt").write_text("In Table S1a, * means that only the split dimension is data-driven. RotF denotes Rotation Forest. In Table S1, T_tree is the cost of fitting all root trees, b is the bootstrap fraction, and K is the number of coordinate blocks.\n")
    for name,rows in [("tableS1",COSTS),("tableS1a",FAMILIES)]:
        with (out/(name+".csv")).open("x",newline="") as f:
            csv.writer(f).writerows(rows)
