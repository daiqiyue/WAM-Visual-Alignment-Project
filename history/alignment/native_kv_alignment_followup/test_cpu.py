"""Small real-autograd tests of update ordering, zero-weight parity and restore.

These are CPU fixtures, not Cosmos training or GPU qualification.
"""

import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from v6.checkpoint import rng
from v34.verify_training import same_values
from v92_checkpoint_io.checkpoint import load, save

from . import update as implementation


class Tiny:
    def __init__(self):
        self.model = nn.Module()
        self.model.encoder = nn.Linear(3,3)
        self.model.action_model = nn.Module()
        self.model.action_model.bridge = nn.Linear(3,3)
        self.e = SimpleNamespace(transformer=self.model.encoder)
        self.initialization = {'fixture_only':True}

    def train_mode(self):
        self.model.train()

    def action_conditioning_pass(self, current, seed):
        return {17:self.model.encoder(current)}, {'GT_future_in_condition':False,'camera_order':['external','wrist']}

    def memories(self, features, current):
        return [self.model.action_model.bridge(features[17])]*8

    def action_loss(self, memories, item):
        return (memories[-1]-torch.randn_like(memories[-1])).square().mean()

    def video_training_pass(self, current, future, seed):
        return (self.model.encoder(current)-future).square().mean()


class Data:
    split = 'train'
    def at(self, window):
        return dict(current=torch.tensor([[.2,.3,.4]]),future_rgb=torch.tensor([[.6,.7,.8]]),
                    future_valid=np.array([True]*4),key='fixture',split='train')


class Target:
    def current(self, item, data):
        assert item['split'] == 'train'
        return torch.zeros(1,3)


def optimize(rt):
    return torch.optim.AdamW(rt.model.parameters(),lr=1e-5,betas=(.9,.95),weight_decay=1e-8)


def record(rt, opt):
    return copy.deepcopy(dict(parameters=rt.model.state_dict(),optimizer=opt.state_dict(),rng=rng()))


def original(rt, opt, ds, row):
    i = row['index']
    item = ds.at(row['window'])
    rt.train_mode()
    opt.zero_grad(set_to_none=True)
    f,_ = rt.action_conditioning_pass(item['current'],100000+i)
    m = rt.memories(f,item['current'])
    with implementation.action_seed(i):
        fm = rt.action_loss(m,item)
    fm.backward()
    if item['future_valid'].all():
        rt.video_training_pass(item['current'],item['future_rgb'],110000+i).backward()
    torch.nn.utils.clip_grad_norm_(list(rt.model.parameters()),1.)
    opt.step()


def tests():
    torch.set_num_threads(2)
    torch.manual_seed(517)
    a = Tiny()
    b = copy.deepcopy(a)
    ao,bo = optimize(a),optimize(b)
    row = dict(index=10000,window={},reference=dict(key='fixture'))
    def same_forward(rt,mem,item,target):
        return rt.action_loss(mem,item), None if target is None else (mem[-1]-target).square().mean()
    with patch.object(implementation,'action_and_alignment',same_forward):
        before = rng()
        original(a,ao,Data(),row)
        expected = record(a,ao)
        assert same_values(before,rng())
        implementation.update(b,bo,Data(),row,0.)
        assert same_values(expected,record(b,bo))
        c = copy.deepcopy(b)
        co = optimize(c)
        co.load_state_dict(bo.state_dict())
        proof = implementation.update(c,co,Data(),row,.001,Target(),diagnostic=True)
        assert proof['gradient']['video_lora_gradient']>0 and proof['gradient']['bridge_gradient']>0
        assert not same_values(record(c,co)['parameters'],record(b,bo)['parameters'])
        with TemporaryDirectory(prefix='cosmos-kv-cpu-') as temp:
            p = dict(identity_sha256='cpu_fixture_only',sources={})
            receipt = save(Path(temp)/'fixture.pt.gz',c,co,10002,{},p)
            first = implementation.update(c,co,Data(),row,.001,Target())
            end = record(c,co)
            load(receipt,c,p,co)
            second = implementation.update(c,co,Data(),row,.001,Target())
            assert first == second and same_values(end,record(c,co))
    return dict(zero_aux_original_update_parameters_optimizer_rng_exact=True,
                joint_auxiliary_reaches_encoder_and_bridge=True,
                nonzero_adamw_lossless_checkpoint_next_update_exact=True,
                scope='Tiny CPU fixture; full Cosmos GPU qualification is separate and required.')
