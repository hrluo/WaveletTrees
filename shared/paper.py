"""Prepare study inputs, check results, build a report, or fit models.

Each figure/table folder also has a run.py that works from any directory.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile

SHARED = Path(__file__).resolve().parent
ROOT = SHARED.parent
BUNDLES = ["shared/inputs.zip", "shared/checks.zip", "FigS101_S109b_TableS57/protocols.zip"]
TESTS = ("check_scores", "smoke_images", "smoke_benchmark", "audit_inputs", "report_plots", "smoke_frechet")
os.environ.update(PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")
sys.dont_write_bytecode = True


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inside(parent, name):
    dst = parent / name
    if Path(name).is_absolute() or ".." in Path(name).parts or not dst.resolve().is_relative_to(parent):
        raise ValueError(f"Unsafe relative path {name}")
    return dst


def inventory(full=False):
    if not __debug__:
        raise RuntimeError("Run without -O so numerical checks remain enabled.")
    names = set()
    for name in ["SHA256SUMS"]:
        for line in (SHARED / name).read_text().splitlines():
            expected, rel = line.split("  ", 1)
            if not full and (rel.startswith((".", "shared/LICENSES/")) or rel in ("README.md","CITATION.cff","LICENSE")):
                continue
            p = inside(ROOT, rel)
            if rel in names or p.is_symlink() or not p.is_file() or sha(p) != expected:
                raise ValueError(f"Missing, repeated or modified file {rel}")
            names.add(rel)
    if full:
        names.add("shared/SHA256SUMS")
        if (ROOT / ".git").exists():
            tracked = set(subprocess.check_output(["git","ls-files","-z"], cwd=ROOT).decode().split("\0")) - {""}
            if tracked != names:
                raise ValueError(f"Unexpected Git inventory {tracked ^ names}")
        assert [f for f in names if f.lower().endswith(".md")] == ["README.md"]
        for url in re.findall(r"\]\(([^)]+)\)", (ROOT/"README.md").read_text()):
            if "://" not in url and not url.startswith("#"):
                assert inside(ROOT,url.split("#")[0]).exists(), url
        for n in names:
            assert (ROOT/n).stat().st_size < 25_000_000
            if n.endswith(".zip"):
                with ZipFile(ROOT/n) as z:
                    assert not z.testzip() and len(z.namelist()) == len(set(z.namelist()))
                    for k in z.namelist():
                        inside(ROOT,k)
                        assert Path(k).suffix.lower() not in {".md",".nc",".jpg",".png",".fits",".tif",".jpeg",".tiff",".pyc"}
        print(f"Verified {len(names)} files, archives and README links.",flush=True)
    return names


def environment():
    env = os.environ.copy()
    # Inputs must persist across commands even when the execution directory is temporary.
    env["WAVELET_DATA"] = str(Path(env.get("WAVELET_DATA",ROOT/".local-data")).expanduser().resolve())
    return env


@contextmanager
def runtime():
    """Give the study drivers their own temporary, checksum-verified import tree."""
    names = inventory()
    with tempfile.TemporaryDirectory(prefix="wavelet-") as tmp:
        base = Path(tmp).resolve()
        def add(rel, raw):
            dest = inside(base,rel)
            dest.parent.mkdir(exist_ok=True, parents=True)
            with dest.open("xb") as f:
                f.write(raw)
        for rel, src in json.loads((SHARED/"paths.json").read_text()).items():
            if src not in names:
                raise ValueError(src)
            add(rel,(ROOT/src).read_bytes())
        for archive in BUNDLES:
            if archive not in names:
                raise ValueError(archive)
            with ZipFile(ROOT/archive) as z:
                for member in z.infolist():
                    add(member.filename,z.read(member))
        manifest = "".join(sha(f)+"  "+f.relative_to(base).as_posix()+"\n"
                           for f in sorted(base.rglob("*")) if f.is_file())
        add("SHA256SUMS",manifest.encode())
        yield base


def verify(base):
    import io
    import numpy as np
    import yaml
    sys.path.insert(0,str(base))
    from data.design_checks import load_reference
    from data.local_inputs import EXPECTED, MAPS
    layout = json.loads((base/"data/layout.json").read_text())
    sources = {dst:base/src for src,dst in layout.items()}
    assert len(sources)==len(layout) and all(p.is_file() for p in sources.values())
    stages = json.loads((base/"experiments/splits/stage.json").read_text())
    assert {v["block"] for v in stages} == {"low_noise_a","low_noise_bc","higher_noise"}
    for row in stages:
        assert sha(sources[row["source"]])==row["sha256"],row
    with ZipFile(base/"data/designs.zip") as z:
        rows=json.loads(z.read("index.json"))
        assert len(rows)==860
        load_reference(rows)
        maps={Path(n).stem:n for n in z.namelist() if n.startswith("maps/")}
        assert len(maps)==8 and set(MAPS)<=set(maps)
        for name,entry in maps.items():
            with np.load(io.BytesIO(z.read(entry)),allow_pickle=False) as m:
                assert ("truth" in m.files)==(name not in MAPS)
                if name in MAPS:assert set(m.files)=={"X","pixel"}
    assert [len(EXPECTED[k]) for k in ("oct","bsds","s3","maps")]==[36,200,6,3]
    for f in base.rglob("*.zip"):
        with ZipFile(f) as z:
            assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
            for member in z.namelist():
                inside(base,member)
                assert Path(member).suffix.lower() not in {".md",".nc",".jpg",".png",".fits",".tif",".jpeg",".tiff",".pyc"}
    giss = [t for t in (base/"analysis/setting_tables.tex").read_text().split(r"\end{table}")
            if r"\label{supp:tab:union-giss_" in t]
    assert len(giss)==2 and all(r"Error statistics in $10^{-3}$~K$^2$" in t for t in giss)
    cff=yaml.safe_load((ROOT/"CITATION.cff").read_text())
    assert cff["cff-version"]=="1.2.0" and cff["preferred-citation"]["doi"]=="10.48550/arXiv.2601.20254"
    assert cff["authors"]==cff["preferred-citation"]["authors"]
    lock=json.loads((SHARED/"renv.lock").read_text())
    assert lock["R"]["Version"]=="4.5.2"
    assert {"renv","Rcpp","filelock","jsonlite","stringr","RcppArmadillo","BART","mgcv"}<=lock["Packages"].keys()
    for k,v in lock["Packages"].items():
        assert v["Package"]==k and v["Version"] and v["Source"]=="Repository" and v["Repository"]=="CRAN"
    print(f"Verified 860 designs, {len(stages)} protocol entries, data inventory, R versions and citation.")


def call(path, args):
    subprocess.run([sys.executable,"-B",str(path),*map(str,args)],check=True,env=environment())


def execute(action,*args):
    with runtime() as base:
        if action=="verify":
            inventory(True)
            verify(base)
        elif action=="test":
            if not args or args[0] not in TESTS:
                raise SystemExit("Choose a test from " + ", ".join(TESTS))
            call(base/"tests"/(args[0]+".py"),args[1:])
        elif action=="acquire":
            call(base/"data/acquire.py",args)
        elif action=="images":
            call(base/"experiments/images.py",args)
        elif action=="summary":
            call(base/"experiments/B3/summarize.py",args)
        else:
            call(base/"run.py",[action,*args])


def copy(report,out,items):
    """Copy selected report products, allowing paper labels as destination names."""
    for spec in items:
        old,new = spec if isinstance(spec,tuple) else (spec,Path(spec).name)
        src,dst=report/old,out/new
        if not src.exists():
            raise FileNotFoundError(f"Missing {src}. Use a complete report with plots.")
        if src.is_dir():
            shutil.copytree(src,dst)
        else:
            with src.open("rb") as stream,dst.open("xb") as dest:
                shutil.copyfileobj(stream,dest)


def study(description, draw, families=(), plots=False):
    """Read a report once or build one on demand. Refit only on explicit request."""
    p=argparse.ArgumentParser(description=description)
    p.add_argument("--output",type=Path,required=True,help="New output directory")
    g=p.add_mutually_exclusive_group()
    g.add_argument("--report",type=Path,help="Existing shared report directory")
    if families:
        g.add_argument("--fit",choices=families,help="Run the named study in a prepared workspace")
        p.add_argument("--work",type=Path,help="Directory created by shared/paper.py prepare")
        p.add_argument("--workers",type=int,default=2)
    a,more=p.parse_known_args()
    out=a.output.resolve()
    if out.exists() and "--resume" not in more:p.error(f"{out} already exists. Choose a new output directory.")
    if families and a.fit:
        if not a.work or not (a.work/"READY").is_file():p.error("--fit requires --work with prepared inputs")
        if a.workers<1:p.error("Choose a positive worker count")
        if more and a.fit!="benchmark":p.error("Unexpected arguments: "+" ".join(more))
        if a.fit=="benchmark" and more:
            with runtime() as base:
                if sha(base/"SHA256SUMS")!=(a.work/"READY").read_text().strip():
                    p.error("Different study inputs. Prepare a new workspace.")
            inventory()
            if (a.work/"SIMULATIONS_ONLY").exists() and not any(x.split("=")[0] in ("--cases","--resume") for x in more):
                p.error("Choose simulated --cases in a simulation-only workspace")
            call(a.work.resolve()/"benchmark/run_benchmarks.py",["--workers",a.workers,"--output",out,*more])
        else:
            execute("fit","--work",a.work,"--workers",a.workers,"--family",a.fit,"--output",out)
        if a.fit=="shared":
            execute("summary",out/"fit-shared/fit",out/"figure")
        return
    if more or (families and (a.work or a.workers!=2)):
        p.error("Use --fit for refitting options: "+" ".join(more))
    inventory()
    with tempfile.TemporaryDirectory(prefix="figure-") as tmp:
        report=a.report
        if report is None:
            report=Path(tmp)/"report"
            execute("report","--output",report,*(() if plots else ("--no-plots",)))
        if not (report/"tables/all_methods.csv").is_file():p.error(f"Invalid report directory {report}")
        out.mkdir(parents=True,exist_ok=False)
        draw(report,out)
        print("Wrote",out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__,epilog="Tests: "+", ".join(TESTS))
    p.add_argument("action",choices=["verify","check","report","acquire","prepare","fit","audit","test"])
    p.add_argument("arguments",nargs=argparse.REMAINDER)
    a=p.parse_args()
    if a.action=="verify" and a.arguments:p.error("verify takes no options")
    execute(a.action,*a.arguments)

