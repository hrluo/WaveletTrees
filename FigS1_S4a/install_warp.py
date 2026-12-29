"""Build WARP in a fresh copy of the bundled source."""
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--library',required=True,type=Path,help='Destination R package library')
p.add_argument('--work',required=True,type=Path,help='New directory for build source and logs')
a=p.parse_args()
work=a.work.resolve();work.mkdir(parents=True,exist_ok=False)
library=a.library.resolve();library.mkdir(parents=True,exist_ok=True)
if (library/'WARP').exists():raise FileExistsError('Choose a library without an existing WARP installation')
shutil.copytree(ROOT/'vendor/WARP',work/'WARP',ignore=shutil.ignore_patterns('*.o','*.so','*.dll','*.dylib'))
env=os.environ.copy();adaptations=[]
if sys.platform=='darwin':
    clt=Path('/Library/Developer/CommandLineTools')
    if clt.is_dir() and 'DEVELOPER_DIR' not in env:
        env['DEVELOPER_DIR']=str(clt);adaptations.append('Use installed Apple Command Line Tools')
    rhome=Path(subprocess.check_output(['R','RHOME'],text=True,env=env).strip())
    flibs=[rhome/'lib/libgfortran.5.dylib',rhome/'lib/libquadmath.0.dylib']
    # CRAN macOS R ships these runtimes even when its configured /opt/gfortran
    # compiler directory is absent. WARP contains C++ only, so linking the
    # supplied dynamic runtimes needs no Fortran compiler or numerical changes.
    if all(f.is_file() for f in flibs):
        makevars=work/'Makevars';makevars.write_text('FLIBS = '+' '.join('"'+str(f)+'"' for f in flibs)+'\n')
        env['R_MAKEVARS_USER']=str(makevars)
        adaptations.append('Link the Fortran runtime libraries supplied with this R installation')
command=['R','CMD','INSTALL','--library='+str(library),str(work/'WARP')]
with (work/'install.log').open('x') as log:
    result=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT)
(work/'BUILD.json').write_text(json.dumps({'command':command,'platform':sys.platform,'adaptations':adaptations,'exit_code':result.returncode,'numerical_source_changed':False},indent=2)+'\n')
if result.returncode:
    print((work/'install.log').read_text()[-6000:]);raise SystemExit(result.returncode)
print('Installed WARP in',library)
