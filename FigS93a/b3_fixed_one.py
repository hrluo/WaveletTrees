"""Regenerate the four B3 error Gram matrices, with validation or saved choices."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / "studies/bias_variance/ensembles/design"


def refit(out, source, workers, mode):
    out.mkdir(parents=True, exist_ok=False)
    jobs = pd.read_csv(DESIGN/"B3_fixed_one.csv", float_precision="round_trip")
    truth = np.load(ROOT/"plots/FigS93_S100/B3_shared_first/canonical_grid.npz")["B3"]
    with tempfile.TemporaryDirectory(dir=out) as workspace:
        work = Path(workspace)
        shutil.copytree(ROOT/"benchmark/src/code", work/"code")
        jobs.drop(columns="grid_mse").to_csv(work/"jobs.csv", index=False)
        for key in jobs.key.unique():
            dest = work/key
            dest.mkdir()
            data = source/"benchmark/data/inputs"/key
            rep = int(key[-2:])
            meta = json.loads((data/"metadata.json").read_text())
            assert not meta["scale_response"] and (jobs.loc[jobs.key==key,"seed"] == meta["seed"]).all()
            with np.load(data/"input.npz") as a:
                train = a["train"]
                assert len(train)==1000
                a["X"][train].astype("<f8").ravel(order="F").tofile(dest/"X")
                a["y"][train].astype("<f8").tofile(dest/"y")
            folds = json.loads((data/"folds.json").read_text())
            assert len(folds)==1
            (dest/"fold.json").write_text(json.dumps(folds[0]))
            shutil.copyfile(source/f"analysis_inputs/rotated_grid/AB_{rep:02d}.bin", dest/"Q")
        subprocess.run(["Rscript", "--vanilla", str(Path(__file__).with_suffix(".R")),
                        mode, str(workers)], cwd=work, check=True)
        choices = pd.read_csv(work/"choices.csv")
        pd.testing.assert_frame_equal(choices,jobs.drop(columns="grid_mse"),check_dtype=False)
        errors = np.stack([np.fromfile(work/f"{i+1}.bin","<f8")-truth for i in range(len(jobs))])
    choices["grid_mse"] = np.mean(errors**2, axis=1)
    choices.to_csv(out/"choices.csv", index=False)
    np.testing.assert_allclose(choices.grid_mse, jobs.grid_mse, atol=1e-11, rtol=1e-10)
    grams = {}
    for (method,case), subset in jobs.groupby(["method", jobs.key.str.split("_rep").str[0]]):
        ordered = subset.sort_values("key")
        assert list(ordered.key)==[f"{case}_rep{r:02d}" for r in range(20)]
        e = errors[ordered.index]
        grams[method+"_"+case[-3:]] = e @ e.T / len(truth)
    with np.load(DESIGN/"B3_fixed_one_grams.npz") as ref:
        assert set(ref.files)==set(grams)
        for k,v in grams.items():
            np.testing.assert_allclose(v,ref[k],atol=1e-11,rtol=1e-10)
    np.savez_compressed(out/"grams.npz", **grams)
    print(f"Verified all 80 fixed-one B3 fits ({mode}) and four 20 by 20 error Gram matrices.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--mode", choices=["retune","selected"], default="retune")
    args=parser.parse_args()
    if args.workers<1: parser.error("Choose at least one worker")
    refit(args.output.resolve(), args.data_root.resolve(), args.workers, args.mode)
