#!/usr/bin/env python3
"""Review saved estimates, rebuild the input designs, or launch a matched refit."""
import argparse, hashlib, json, os, shutil, subprocess, sys, tempfile, zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent
FAMILIES=['benchmark','krr','fixed3','designs','spatial','shared','fixed1','splits','frames']
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
os.environ.update(PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg')
for key in ('WAVELET_DERIVED','WAVELET_FRESH_BENCHMARK'):os.environ.pop(key,None)
sys.dont_write_bytecode=True

def check():
    """Check the computational manifest. The release test also verifies metadata."""
    hashes=(ROOT/'SHA256SUMS').read_text().splitlines()
    for entry in hashes:
        expected,rel=entry.split('  ',1)
        path=ROOT/rel
        if path.resolve().is_relative_to(ROOT) and path.is_file():
            with path.open('rb') as fp:
                if hashlib.file_digest(fp,'sha256').hexdigest()==expected:continue
        raise ValueError(f'Missing or modified file: {rel}')
    print(f'Checked {len(hashes)} computational files.',flush=True)

def stage(work,full,simulations_only=False):
    layout=json.loads((ROOT/'data/layout.json').read_text())
    for src,dst in layout.items():
        target=work/dst
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('xb') as fp:fp.write((ROOT/src).read_bytes())
    bundles={'results/scores':'.','results/controls':'.','results/contrasts':'.','results/redraws':'.'}
    if full:bundles.update({'vendor/FrechForest':'benchmark/vendor','vendor/WARP':'vendor'})
    for item,where in bundles.items():
        with zipfile.ZipFile(ROOT/(item+'.zip')) as z:
            for name in z.namelist():
                target=work/where/name
                if not target.resolve().is_relative_to(work):raise ValueError(name)
                target.parent.mkdir(parents=True,exist_ok=True)
                with target.open('xb') as fp:fp.write(z.read(name))
    if full:
        from data.prepare import prepare
        prepare(work,simulations_only)
        if simulations_only:
            (work/'SIMULATIONS_ONLY').touch()
        (work/'READY').write_text(hashlib.sha256((ROOT/'SHA256SUMS').read_bytes()).hexdigest())

def launch(work,*cmd):
    subprocess.run([sys.executable,'-B',*map(str,cmd)],check=True,cwd=work)

def tables(work,out,plots,fresh=False):
    launch(work,'reproduce.py','--output',out/'tables',*(['--plots'] if plots else []))
    launch(work,'supplement.py','--output',out/'supplement',*([] if plots else ['--no-plots']))
    if fresh:
        shutil.copytree(out/'fit-designs/redraws',out/'redraws')
        launch(work,'galactic.py','--output',out/'galactic')
    else:
        launch(work,'tools/redraws.py','--saved','--output',out/'redraws')
        # The maps need not be expanded for a score-only report.
        for name in ['aligned','regions','edges','synthesis','galactic','B3']:
            shutil.copytree(work/'summaries'/name,out/name)
    launch(work,'tools/spherical_tables.py','--run',out,'--output',out/'numerical')
    if not fresh:
        import pandas as pd
        targets=sorted((work/'summaries/numerical').glob('*.csv'))
        assert len(targets)==26
        for original in targets:
            pd.testing.assert_frame_equal(pd.read_csv(original),pd.read_csv(out/'numerical'/original.name),
                                          check_dtype=False,rtol=1.e-9,atol=1.e-11)
        print('Checked the contents of all 26 supplementary numerical tables.',flush=True)
        from analysis.figures import images
        images(work,out/'images',plots)
    from analysis.figures import splits
    splits(out/'derived' if fresh else work,out/'splitting',plots)
    (out/'SOURCE.txt').write_text(('Fresh matched spherical fits and checks.\n' if fresh else
        'Saved split and image scores plus stored sufficient statistics and summaries.\n'
        'No models were refitted. Aligned, regional, edge, frame and B3 summary inputs are included for inspection.\n'))

def fit(work,out,family,workers):
    if (work/'READY').read_text()!=hashlib.sha256((ROOT/'SHA256SUMS').read_bytes()).hexdigest():
        raise ValueError('The computational manifest has changed. Prepare a new workspace.')
    families=FAMILIES if family=='all' else [family]
    (out/'plan.json').write_text(json.dumps(dict(refits=families,benchmark_run=None,workers=workers),indent=2))
    for name in families:
        print('Starting',name,flush=True)
        dest=out/('fit-'+name)
        launch(work,'tools/spherical_fits.py',name,'--output',dest,'--workers',workers)
        if name=='benchmark':os.environ['WAVELET_FRESH_BENCHMARK']=str(dest)
    if family!='all':return
    launch(work,'tools/spherical_fits.py','validate','--output',out)
    aligned=out/'fit-designs/aligned'
    launch(work,'aligned_grid.py','--inputs',aligned,'--output',out/'aligned')
    launch(work,'tools/b3.py','--aligned',aligned,'--shared',out/'fit-shared/fit',
           '--selections',out/'fit-benchmark/selected_parameters.csv','--grams',out/'fit-fixed1/fit/grams.npz','--output',out/'B3')
    view=out/'grid-inputs/analysis_inputs'
    view.mkdir(parents=True)
    (view/'aligned').symlink_to(aligned,target_is_directory=True)
    (view/'rotated_grid').symlink_to(work/'analysis_inputs/rotated_grid',target_is_directory=True)
    reg='studies/bias_variance/regions/'
    launch(work,reg+'edges.py','--data-root',view.parent,'--output',out/'edges')
    launch(work,reg+'regional.py','--data-root',view.parent,'--spatial',out/'fit-spatial/fit','--output',out/'regions')
    launch(work,'tools/spherical_views.py','--run',out,'--output',out/'derived')
    os.environ['WAVELET_DERIVED']=str(out/'derived')
    tables(work,out,True,True)

def main():
    if not __debug__:raise RuntimeError('Run without Python optimization to enable all consistency checks.')
    p=argparse.ArgumentParser(description=__doc__)
    commands=p.add_subparsers(dest='action',required=True)
    checks=commands.add_parser('check')
    checks.add_argument('--giss-source',type=Path,metavar='FILE',
        help='Also compare the 9,707 observations to the original June 2024 GISTEMP NetCDF')
    checks.add_argument('--require-inputs',action='store_true',
        help='Also require all external images, panels and sky maps')
    for name in ['report','prepare','fit','audit']:
        q=commands.add_parser(name)
        q.add_argument('--output',required=True,type=Path)
        if name=='prepare':
            q.add_argument('--simulations-only',action='store_true',help='Prepare 540 simulated designs without sky downloads')
        if name=='report':q.add_argument('--no-plots',action='store_true',help='Write the numerical report without any figures')
        if name=='audit':
            q.add_argument('--suite',default='quick',choices=['quick','all','wavelet','streaming','edges','paths','replay','impact','inventory','split','wahba','krr','redraws','signals'])
            q.add_argument('--exact-inputs',action='store_true',
                help='Require byte-identical reconstructed Fréchet audit payloads, including simulated X and y')
            q.add_argument('--ids',nargs='+',type=int)
            q.add_argument('--only',nargs='+')
        if name=='fit':q.add_argument('--family',required=True,choices=FAMILIES+['all'])
        if name in ('fit','audit'):
            q.add_argument('--work',required=True,type=Path)
            q.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    if a.action=='audit' and a.exact_inputs and a.suite not in ('quick','all','inventory','replay','impact'):
        p.error('--exact-inputs applies to quick, all, inventory, replay and impact.')
    check()
    if a.action=='check':
        from data.giss import check as check_giss
        check_giss(a.giss_source)
        if a.require_inputs:
            from data.local_inputs import MAPS, verify
            for key in (*MAPS,'bsds','oct','s3'):
                print('Verified local input',verify(key).name)
        launch(ROOT,'tests/check_scores.py')
        return
    if a.action=='prepare' and not a.simulations_only:
        from data.local_inputs import MAPS, verify, path as local_path
        for key in MAPS:
            if not local_path(key).is_file():
                p.error('Run python shared/paper.py acquire maps first, or prepare with --simulations-only.')
            verify(key)
    if a.action in ('fit','audit') and (a.work/'SIMULATIONS_ONLY').exists():
        allowed = (a.family in ('splits','designs','shared','fixed1','spatial') if a.action=='fit'
                   else a.suite in ('redraws','split','krr','wahba'))
        if not allowed:p.error('This workflow requires full preparation with the observed maps.')
    out=a.output.resolve()
    if a.action in ('fit','audit') and a.workers<1:p.error('Choose positive workers.')
    out.mkdir(parents=True,exist_ok=False)
    if a.action=='report':
        with tempfile.TemporaryDirectory(prefix='wavelet-report-') as tmp:
            work=Path(tmp).resolve()
            stage(work,False)
            tables(work,out,not a.no_plots)
    elif a.action=='prepare':stage(out,True,a.simulations_only)
    elif a.action=='audit':
        work=a.work.resolve()
        if (work/'READY').read_text()!=hashlib.sha256((ROOT/'SHA256SUMS').read_bytes()).hexdigest():
            raise ValueError('The computational manifest has changed. Prepare a new workspace.')
        if a.suite in ('quick','all','inventory','replay','impact'):
            for rel in ('audits/frechet_inputs.zip','audits/fidelity.py','audits/run_checks.py',
                        'data/__init__.py','data/designs.zip','data/design_checks.py','data/design_hashes.json'):
                if (work/rel).read_bytes()!=(ROOT/rel).read_bytes():
                    raise ValueError(f'Changed audit source: {rel}. Prepare a new workspace.')
        launch(work,'audits/run_checks.py',a.suite,'--workers',a.workers,'--output',out,
               *(['--exact-inputs'] if a.exact_inputs else []),
               *(['--ids',*a.ids] if a.ids else []),*(['--only',*a.only] if a.only else []))
    else:fit(a.work.resolve(),out,a.family,a.workers)
    print('Finished',out)

if __name__=='__main__':main()

