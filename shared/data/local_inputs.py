"""Resolve locally prepared inputs and check their scientific contents."""
from pathlib import Path
import hashlib
import json
import os
import zipfile

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("WAVELET_DATA", HERE.parent/".local-data")).expanduser().resolve()
EXPECTED = json.loads((HERE/"input_hashes.json").read_text())
MAPS = ("planck", "iris", "haslam")


def path(key):
    return CACHE/(key+(".npy" if key in MAPS else ".zip"))


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def check_map(name, values):
    if values.shape != (12288,) or digest(values.astype("<f8").tobytes()) != EXPECTED["maps"][name]:
        raise ValueError(f"Unexpected {name} responses after aggregation")


def verify(key, source=None):
    """Check pixels and numerical arrays independently of container encoding."""
    p = Path(source) if source else path(key)
    if not p.is_file():
        opt = " --accept-research-terms" if key in ("bsds","oct","s3") else ""
        if key=="s3":
            opt += " --supplement /path/to/supplement.pdf"
        raise FileNotFoundError(f"Missing {p.name}. Run python shared/paper.py acquire {key}{opt}")
    if key in MAPS:
        import numpy as np
        check_map(key,np.load(p,allow_pickle=False))
    else:
        from PIL import Image
        size = (1024,512) if key=="oct" else (256,256)
        with zipfile.ZipFile(p) as z:
            if sorted(z.namelist())!=sorted(EXPECTED[key]):
                raise ValueError(f"Wrong inventory in {p.name}")
            for item,sha in EXPECTED[key].items():
                with Image.open(z.open(item)) as im:
                    if im.mode!="L" or im.size!=size or digest(im.tobytes())!=sha:
                        raise ValueError(f"Pixel mismatch in {item}")
    return p


def have_panels():
    return path("s3").is_file() and path("bsds").is_file()
