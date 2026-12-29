"""Prepare and verify inputs from provider downloads, local source files or the matching supplement PDF."""
import argparse
import hashlib
import io
import os
from pathlib import Path
import subprocess
import tempfile
import zipfile

from local_inputs import CACHE, EXPECTED, MAPS, digest, path, verify

REV = "26a5b2eac7674ea6939232fee2f30d6e3358dcb4"
SOURCES = {
    "oct": ("https://people.duke.edu/~sf59/Datasets/Final_Publication_2013_SBSDI.zip",
            "681a89e61e7f1587f704930861c4b96429f05f923f200d3b5dd68a5ea3385706"),
    "bsds": (f"https://codeload.github.com/hrluo/WaveletTrees/zip/{REV}", None),
    "planck": ("https://irsa.ipac.caltech.edu/data/Planck/release_3/all-sky-maps/maps/HFI_SkyMap_353_2048_R3.01_full.fits",
               "88b7833178864fc454cb4f1047e0c701fa7abdf461d9dbc77512383858cf1b93"),
    "iris": ("https://lambda.gsfc.nasa.gov/data/iras/third_party/iris/IRIS_nohole_4_1024.fits",
             "e7038e8dad0517ed077a9c379ec388dd85e434f0422bcd8628ec611fcb4b8e71"),
    "haslam": ("https://lambda.gsfc.nasa.gov/data/foregrounds/haslam_2014/haslam408_dsds_Remazeilles2014.fits",
               "a1d36df6305fa39fd461de462990bdc19b1e9bbbe438125b0eef5956b07c8e3e"),
}


def obtain(key, args, temp):
    url,sha = SOURCES[key]
    filename = f"WaveletTrees-{REV}.zip" if key=="bsds" else url.rsplit("/",1)[1]
    if args.source_dir:
        f = args.source_dir/filename
        if not f.is_file():
            raise FileNotFoundError(f"Offline source missing: {f}")
    else:
        f = temp/filename
        print("Downloading",url,flush=True)
        subprocess.run(["curl","--disable","--fail","--silent","--show-error","--location",
                        "--proto","=https","--proto-redir","=https","--retry","2",
                        "--connect-timeout","30","--max-time","2400","--output",str(f),url],check=True)
    if sha:
        with f.open("rb") as stream:
            if hashlib.file_digest(stream,"sha256").hexdigest()!=sha:
                raise ValueError(f"Provider checksum mismatch for {filename}")
    # GitHub can recompress a commit archive. Verify the 200 decoded images
    # by content instead of relying on a specific ZIP representation.
    return f


def png(im):
    buf = io.BytesIO()
    im.save(buf,format="PNG")
    return buf.getvalue()


def image_set(key, source, dest):
    from PIL import Image
    with zipfile.ZipFile(source) as z, zipfile.ZipFile(dest,"x") as output:
        for name in EXPECTED[key]:
            if key=="bsds":
                raw = z.read(f"WaveletTrees-{REV}/Fig6_7_8/train_noiseless/"+Path(name).name)
            else:
                src = ("Final_Publication_2013_SBSDI_sourcecode_withpcode/"
                       "For synthetic experiments/"+name[4:-3]+"tif")
                with Image.open(io.BytesIO(z.read(src))) as im:
                    expected = (900,401) if name.startswith('oct/9/') else (900,450)
                    if im.size!=expected or im.mode!="L":
                        raise ValueError(f"Unrecognized OCT scan {src}")
                    raw = png(im.resize((1024,512),Image.Resampling.BICUBIC))
            output.writestr(name,raw)


def panels(pdf, dest):
    from pypdf import PdfReader
    names = {sha:k for k,sha in EXPECTED["s3"].items()}
    found = {}
    pages = PdfReader(str(pdf)).pages
    # Check the current supplement page first and allow later repagination.
    for i in sorted(range(len(pages)),key=lambda i: abs(61-i)):
        page = pages[i]
        if len(page.images)<6:
            continue
        for obj in page.images:
            im = obj.image
            if im.size!=(256,256):
                continue
            im = im.convert("L")
            key = names.get(digest(im.tobytes()))
            if key:
                found[key] = png(im)
        if len(found)==len(names):
            break
    if len(found)!=len(names):
        raise ValueError(f"Found {len(found)} of six matching Figure S3 panels. Use the matching supplement PDF.")
    with zipfile.ZipFile(dest,"x") as z:
        for name in sorted(found):
            z.writestr(name,found[name])


def sky(key, source):
    import numpy as np
    from astropy.io import fits
    with fits.open(source,memmap=True) as hdus:
        hdu = hdus[1]
        h = hdu.header
        nside = {"planck":2048,"iris":1024,"haslam":512}[key]
        order = h["ORDERING"].strip()
        if h["NSIDE"]!=nside or order not in ("RING","NESTED"):
            raise ValueError("Unrecognized HEALPix ordering or resolution")
        if key=="iris" and "TTYPE1" not in h:
            if h["TFORM1"].strip()!="1024E" or h["NAXIS1"]!=4096:
                raise ValueError("Unrecognized IRIS record format")
            raw = np.fromfile(source,dtype=">f4",count=h["NAXIS2"]*1024,
                              offset=hdu.fileinfo()["datLoc"]).astype(float)
        else:
            raw = np.asarray(hdu.data.field(0)).reshape(-1)
        if raw.size!=12*nside*nside:
            raise ValueError("Wrong map length")
        children = (nside//32)**2
        if key=="planck":
            if order!="NESTED" or hdu.columns.names[0].upper()!="I_STOKES":
                raise ValueError("Wrong Planck intensity field")
            x = raw.reshape(12288,children)
            good = np.isfinite(x)&(x>-.9e30)
            counts = good.sum(axis=1)
            sums = np.where(good,x,0).sum(axis=1,dtype=np.float64)
        else:
            import healpy as hp
            raw = raw.astype(float,copy=False)
            good = np.isfinite(raw)&(raw>-.9e30)&(raw!=-32768)
            ids = np.arange(len(raw))
            parent = (hp.ring2nest(nside,ids) if order=="RING" else ids)//children
            counts = np.bincount(parent[good],minlength=12288)
            sums = np.bincount(parent[good],weights=raw[good],minlength=12288)
        if not (counts>=.99*children).all():
            raise ValueError("Changed sky coverage")
        return sums/counts*(1000 if key=="planck" else 1)


def build(key, args):
    target = path(key)
    if target.exists():
        verify(key)
        # A cached archive alone cannot establish that a newly supplied PDF matches.
        if key=="s3" and args.supplement:
            with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
                candidate = Path(tmp)/target.name
                panels(args.supplement,candidate)
                verify(key,candidate)
            print("Verified all six Figure S3 panels in the supplied PDF.",flush=True)
        print("Verified existing",target.name,flush=True)
        return
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        temp = Path(tmp)
        result = temp/target.name
        if key=="s3":
            panels(args.supplement,result)
        elif key in MAPS:
            import numpy as np
            values = sky(key,obtain(key,args,temp))
            np.save(result,values,allow_pickle=False)
        else:
            image_set(key,obtain(key,args,temp),result)
        verify(key,result)
        # Source and destination share a filesystem. Exclusive creation also
        # protects a verified cache if another process publishes first.
        os.link(result,target)
        print("Prepared and verified",target.name,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sets",nargs="+",choices=[*SOURCES,"maps","s3"])
    p.add_argument("--source-dir",type=Path,help="Read provider files from this directory without networking")
    p.add_argument("--supplement",type=Path,help="Local matching supplement for the S3 panel check")
    p.add_argument("--accept-research-terms",action="store_true",
                   help="Confirm permitted research use and acceptance of the source terms in the top-level README")
    args = p.parse_args()
    keys = list(dict.fromkeys(k for name in args.sets for k in (MAPS if name=="maps" else [name])))
    if any(k in keys for k in ("oct","bsds","s3")) and not args.accept_research_terms:
        p.error("Read the provider terms in the top-level README. Confirm permitted research use with --accept-research-terms.")
    if "s3" in keys and not (args.supplement or path("s3").is_file()):
        p.error("For s3 supply --supplement PATH to the matching supplement PDF.")
    if args.supplement and "s3" not in keys:
        p.error("Use the s3 dataset to check a supplement PDF.")
    CACHE.mkdir(exist_ok=True,parents=True)
    for key in keys:
        build(key,args)


if __name__=="__main__":
    main()
