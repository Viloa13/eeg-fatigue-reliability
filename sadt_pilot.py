"""Single-subject blind timing. Only source validation losses are recorded."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import csv
from copy import deepcopy
import json
from pathlib import Path
import time
import ctypes
import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from seedvig_full_classical import model, covariance_root, predict
from seedvig_blind_models import WaveNet, prefix_adabn, fit_head, prior_model

def peak_ram_gib():
    from ctypes import wintypes
    class ProcessCounters(ctypes.Structure):
        _fields_=[('cb',wintypes.DWORD),('faults',wintypes.DWORD),('peak',ctypes.c_size_t),
                  ('remaining',ctypes.c_size_t*7)]
    counters=ProcessCounters()
    counters.cb=ctypes.sizeof(counters)
    handle=ctypes.windll.kernel32.GetCurrentProcess()
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(handle),ctypes.byref(counters),counters.cb):
        raise ctypes.WinError()
    return counters.peak/2**30

def net_for(name,cls,device):
    net=WaveNet(name,3 if cls else 1)
    if name=='EEGNet':
        net.features[2]=nn.Conv2d(8,16,(30,1),groups=8,bias=False)
        size=16*(1500//4//8)
    else:
        net.features[1]=nn.Conv2d(40,40,(30,1),bias=False)
        size=40*((1500-24-75)//15+1)
    net.head=nn.Linear(size,3 if cls else 1)
    return net.to(device)

def criterion(output,y,cls):
    return nn.functional.cross_entropy(output,y) if cls else nn.functional.mse_loss(output[:,0],y)

@torch.no_grad()
def forward(net,x):
    return torch.cat([net(batch) for batch in x.split(32)])

def train(name,x,y,train_ids,val_ids,cls,lr,epochs):
    torch.manual_seed(20261203)
    net=net_for(name,cls,x.device)
    opt=torch.optim.Adam(net.parameters(),lr=lr)
    std,mu=torch.std_mean(x[train_ids],dim=(0,2),unbiased=False)
    norm=lambda batch:(batch-mu[:,None])/std[:,None].clamp_min(1e-6)
    train_ids=torch.as_tensor(train_ids,device=x.device)
    losses=[]
    best=float('inf')
    for epoch in range(epochs):
        net.train()
        for ix in train_ids[torch.randperm(len(train_ids),device=x.device)].split(32):
            opt.zero_grad(set_to_none=True)
            loss=criterion(net(norm(x[ix])),y[ix],cls)
            loss.backward()
            opt.step()
        net.eval()
        if len(val_ids):
            val=float(criterion(forward(net,norm(x[val_ids])),y[val_ids],cls))
            assert np.isfinite(val)
            losses.append(val)
            if val<best:
                best=val
                best_epoch=epoch+1
                state=deepcopy(net.state_dict())
            elif epoch+1-best_epoch>=8:
                break
    if losses:net.load_state_dict(state)
    prior=torch.bincount(y[train_ids],minlength=3).float()/len(train_ids) if cls else None
    if cls:assert (prior>0).all()
    return net,norm,prior,losses

