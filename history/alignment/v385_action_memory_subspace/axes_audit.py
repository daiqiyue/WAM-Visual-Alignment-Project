"""Independently check stored action directions against equal-rank variance directions."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
MODES = ((0,0), *((y,x) for y in range(3) for x in range(3) if x or y),
         *((y,x) for y in range(5) for x in range(5) if max(y,x)>=3))
METHODS = ("action_subspace", "variance_subspace")


def sha(path):
    digest = sha256()
    with Path(path).open("rb") as source:
        for data in iter(lambda:source.read(4*1024**2), b""):
            digest.update(data)
    return digest.hexdigest()


def spectrum(path):
    axis = (np.arange(14)[:,None]+.5) * (np.arange(5)[None,:]*np.pi/14)
    axis = np.cos(axis)*np.sqrt(np.array([1.,2.,2.,2.,2.])/14)
    modes = np.stack([(axis[:,y,None]*axis[None,:,x]).flatten() for y,x in MODES],axis=0)
    poses = np.load(path,mmap_mode="r",allow_pickle=False)
    assert poses.shape==(16,8*2*196*2048) and poses.dtype==np.float16
    grams = np.zeros((8,2,16,16))
    bands = np.zeros((3,16,16))
    for reader in range(8):
        for cam in range(2):
            index = reader*2+cam
            values = poses[:,index*196*2048:(index+1)*196*2048].astype(np.float64)
            assert np.isfinite(values).all()
            grams[reader,cam] = values @ values.T
            grid = values.reshape(16,196,2048).transpose(1,0,2).reshape(196,-1)
            coeff = (modes@grid).reshape(25,16,2048).transpose(1,0,2)
            for i,sl in enumerate((slice(0,1),slice(1,9),slice(9,25))):
                block = coeff[:,sl].reshape(16,-1)
                bands[i] += block@block.T
    full = grams.sum((0,1))
    whiten = np.linalg.solve(np.linalg.cholesky(full),np.eye(16))
    g = lambda x:np.trace(whiten @ x @ whiten.T,axis1=-2,axis2=-1)/16
    spatial = g(bands).tolist()
    return dict(energy_by_reader_and_camera=g(grams).tolist(),
                spatial_energy_fraction=dict(dc=spatial[0],coarse=spatial[1],mid=spatial[2],detail=1-sum(spatial)),
                stored_gram_max_error=float(np.abs(full-np.eye(16)).max())),poses,whiten


def run(job):
    p = BASE/f"GPU_{job}/fit_completed.json"
    proof = json.loads((BASE/"verified.json").read_text())
    assert sha(p)==proof["fit_sha256"] and proof["job"]==job
    fit = json.loads(p.read_text()); results,arrays,whiten = {},{},{}
    for method in METHODS:
        axis,digest = next((f,h) for f,h in fit["assets"][method].items() if f.endswith(".npy"))
        assert sha(axis)==digest
        results[method],arrays[method],whiten[method] = spectrum(axis)
    a,b = (arrays[k] for k in METHODS)
    cross = np.zeros((16,16))
    for start in range(0,a.shape[1],196*2048):
        end = start+196*2048
        cross += a[:,start:end].astype(np.float64) @ b[:,start:end].astype(np.float64).T
    singular = np.linalg.svd(whiten[METHODS[0]] @ cross @ whiten[METHODS[1]].T,compute_uv=False)
    report = dict(scope="stored directions; action sensitivity estimated exclusively from clean fit episodes",fit_job=job,
                  fit_sha256=proof["fit_sha256"],rank=16,basis=results,principal_cosines=singular.tolist(),
                  mean_squared_overlap=float(np.mean(singular**2)))
    with (BASE/"independent_axes.json").open("x") as handle:
        json.dump(report,handle,indent=2); handle.write("\n")
    print(report,flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__); cli.add_argument("job"); run(cli.parse_args().job)
