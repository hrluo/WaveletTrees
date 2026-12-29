"""Cross-check the spherical studies and recalculate contrasts from matched rows."""
import argparse
from itertools import combinations
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
ST=ROOT/"studies"
GAL=ST/"galactic_frames"
SPLIT=ST/"splitting_rules/main_protocol/results"


def read(p):
    return pd.read_csv(p,float_precision="round_trip")


def match(a,b):
    np.testing.assert_allclose(a,b,rtol=2e-8,atol=2e-10,equal_nan=False)


def paired(x,keys,columns):
    return x.groupby(keys)[columns].agg(["mean","sem","size"]).stack(0).rename(
        columns={"sem":"mcse","size":"replications"}).rename_axis(index=keys+["contrast"]).reset_index()


def frame_data():
    return read(ROOT/"summaries/synthesis/frame_designs.csv")
