"""Frozen V-JEPA2 readout targets for means of actual current action K/V.

This module is a training-loss helper, never an action-model input or head.
The predictor was fitted to clean C0 means; its buffers are not optimizer
parameters. Current normalized-space MSE has no direct future-token target.
"""
from contextlib import contextmanager
import hashlib
from pathlib import Path

import numpy as np
import torch

from v97_temporal_correspondence.objective import native_fields

READERS=(4,5,6,7)
KINDS=('k','v')


def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):value.update(block)
    return value.hexdigest()


def current_means(outputs):
    assert set(outputs)=={(r,k) for r in READERS for k in KINDS}
    rows=[]
    for reader in READERS:
        kinds=[]
        for kind in KINDS:
            value=outputs[reader,kind]
            assert value.ndim==3 and value.shape[:2]==(4,784)
            assert all(torch.equal(value[0],copy) for copy in value[1:])
            kinds.append(native_fields(value[:1])[:,0].mean(-2))
        rows.append(torch.stack(kinds,dim=-2))
    return torch.stack(rows,dim=2)  # [1,view2,reader4,kind2,channel]


class FrozenMeanReadout:
    """Plain object with frozen tensors, deliberately outside policy modules."""
    def __init__(self,receipt,device,dtype=torch.float32):
        assert dtype in (torch.float32,torch.float64)
        assert Path(receipt['path']).stat().st_size==receipt['bytes']
        assert sha(receipt['path'])==receipt['sha256']
        self.device=torch.device(device);self.dtype=dtype;self.receipt=receipt
        self.buffers={}
        with np.load(receipt['path'],allow_pickle=False) as archive:
            expected={f'view{v}_{k}' for v in (0,1) for k in ('coef','task_x','task_y','x_scale','y_scale')}
            assert set(archive.files)==expected
            for name in expected:
                data=archive[name]
                assert data.dtype==np.float64 and np.isfinite(data).all()
                self.buffers[name]=torch.as_tensor(data,device=self.device,dtype=dtype).detach()
        response=self.buffers['view0_coef'].shape[1]
        assert response%8==0
        self.channels=response//8
        for view in (0,1):
            assert self.buffers[f'view{view}_coef'].shape==(1024,response)
            assert self.buffers[f'view{view}_task_x'].shape==(10,1024)
            assert self.buffers[f'view{view}_task_y'].shape==(10,response)
            for name,dim in [('x_scale',1024),('y_scale',response)]:
                value=self.buffers[f'view{view}_{name}']
                assert value.shape==(dim,) and (value>0).all()
        assert all(not value.requires_grad for value in self.buffers.values())

    @contextmanager
    def precision(self):
        old=torch.backends.cuda.matmul.allow_tf32
        if self.device.type=='cuda':torch.backends.cuda.matmul.allow_tf32=False
        try:
            with torch.autocast(self.device.type,enabled=False):yield
        finally:
            if self.device.type=='cuda':torch.backends.cuda.matmul.allow_tf32=old

    def tasks(self,tasks,batch):
        tasks=torch.as_tensor(tasks,device=self.device,dtype=torch.long).reshape(-1)
        assert tasks.shape==(batch,) and ((tasks>=0)&(tasks<10)).all()
        return tasks

    @torch.no_grad()
    def target(self,teacher_means,tasks):
        assert teacher_means.ndim==3 and teacher_means.shape[1:]==(2,1024)
        assert not teacher_means.requires_grad,'Teacher must be a detached loss target'
        ids=self.tasks(tasks,teacher_means.shape[0]);result=[]
        with self.precision():
            for view in (0,1):
                x=teacher_means[:,view].to(self.dtype)
                x=(x-self.buffers[f'view{view}_task_x'][ids])/self.buffers[f'view{view}_x_scale']
                value=x@self.buffers[f'view{view}_coef']
                result.append(value.reshape(-1,4,2,self.channels))
        target=torch.stack(result,dim=1)
        assert torch.isfinite(target).all() and not target.requires_grad
        return target

    def normalize_student(self,means,tasks):
        assert means.ndim==5 and means.shape[1:]==(2,4,2,self.channels)
        ids=self.tasks(tasks,means.shape[0]);result=[]
        with self.precision():
            for view in (0,1):
                values=means[:,view].reshape(means.shape[0],-1).to(self.dtype)
                values=(values-self.buffers[f'view{view}_task_y'][ids])/self.buffers[f'view{view}_y_scale']
                result.append(values.reshape(-1,4,2,self.channels))
        normalized=torch.stack(result,dim=1)
        assert torch.isfinite(normalized).all()
        return normalized

    def loss(self,means,teacher_means,tasks):
        prediction=self.normalize_student(means,tasks)
        target=self.target(teacher_means,tasks)
        assert prediction.shape==target.shape
        return (prediction-target).square().mean()
