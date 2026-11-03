"""Install only a missing Polars binary runtime into workspace .deps; preserve CUDA PyTorch."""
import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.deps'))
from packaging.requirements import Requirement
requirements=importlib.metadata.requires('polars') or []
for text in requirements:
    req=Requirement(text)
    if req.marker and not req.marker.evaluate({'extra':''}):continue
    if not req.name.startswith('polars-runtime'):continue
    try:present=importlib.metadata.version(req.name) in req.specifier
    except importlib.metadata.PackageNotFoundError:present=False
    if not present:
        subprocess.run([sys.executable,'-m','pip','--isolated','install','--target',str(ROOT/'.deps'),
                        '--no-deps','--index-url','https://pypi.org/simple',str(req)],check=True)
# Verify in a fresh interpreter so a prior failed import cannot poison module state.
env=dict(os.environ,PYTHONPATH=str(ROOT/'.deps')+os.pathsep+os.environ.get('PYTHONPATH',''))
subprocess.run([sys.executable,'-c',"import polars as pl; assert pl.DataFrame({'x':[1]}).height == 1; print('Polars runtime OK')"],env=env,check=True)
