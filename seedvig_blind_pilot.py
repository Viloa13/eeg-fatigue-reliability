"""Run one source-tuned outer fold. Outer labels are available only inside the prefix."""
import argparse
import json
import os
from pathlib import Path
import platform
import random
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import scipy
from scipy.io import loadmat
import sklearn
from sklearn.model_selection import GroupKFold
import torch
from torch import nn

from seedvig_blind_models import WaveNet, fit_head, prefix_adabn, prior_model

SEED = 20261203
TARGET = "10_20151125_noon"
BASE_LRS = (0.001, 0.0003)
HEAD_PARAMS = ((0.01, 0.001, 10), (0.1, 0.0003, 20))
BUDGETS = ((5, 37, 38), (10, 75, 75), (15, 112, 113), (20, 150, 150))
BATCH = 32


def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def load_data(root, device, smoke):
    if smoke:
        rng = np.random.default_rng(SEED)
        names = [TARGET] + [f"{i}_synthetic" for i in (1, 2, 3, 4, 4, 5)]
        names[5] += "_repeat"
        x = torch.from_numpy(rng.normal(size=(7, 20, 17, 1600)).astype("float32"))
        y = [torch.linspace(0, 1, 20).roll(i) for i in range(7)]
        y[0] = torch.tensor([0.1, 0.1, 0.5, 0.8, 0.4, 0.7])
        return names, x.to(device), [a.to(device) for a in y]
    files = sorted((root / "Raw_Data").glob("*.mat"))
    names = [f.stem for f in files]
    if len(files) != 23 or TARGET not in names:
        raise ValueError("Expected 23 SEED-VIG Raw_Data files including " + TARGET)
    x = torch.empty((23, 885, 17, 1600), dtype=torch.float32, device=device)
    y = []
    channels = None
    for i, path in enumerate(files):
        eeg = loadmat(path, variable_names=["EEG"], squeeze_me=True,
                      struct_as_record=False)["EEG"]
        ch = tuple(str(c) for c in eeg.chn)
        if channels is None:
            channels = ch
        if eeg.data.shape != (1416000, 17) or eeg.sample_rate != 200 or ch != channels:
            raise ValueError(f"EEG shape, rate, or channel order differs in {path.name}")
        a = np.asarray(eeg.data, dtype=np.float32)
        if not np.isfinite(a).all():
            raise ValueError(f"Non-finite EEG in {path.name}")
        x[i].copy_(torch.from_numpy(a.reshape(885, 1600, 17).transpose(0, 2, 1)))
        raw = loadmat(root / "perclos_labels" / path.name, variable_names=["perclos"])["perclos"].ravel()
        if raw.shape != (885,):
            raise ValueError(f"Label length in {path.name}")
        visible = raw[:150] if path.stem == TARGET else raw
        if not np.isfinite(visible).all():
            raise ValueError(f"Non-finite training/prefix label in {path.name}")
        y.append(torch.tensor(visible.copy(), dtype=torch.float64, device=device))
    return names, x, y


def normalizer(x, ids):
    # All released experiments have the same number of samples per channel.
    means, variances = [], []
    for i in ids:
        v, m = torch.var_mean(x[i], dim=(0, 2), unbiased=False)
        means.append(m.double())
        variances.append(v.double())
    means = torch.stack(means)
    mu = means.mean(0)
    var = (torch.stack(variances) + (means-mu).square()).mean(0)
    return mu.float()[:, None], var.clamp_min(1e-12).sqrt().float()[:, None]


def train_base(name, x, y, ids, norm, lr, epochs, classification, validation=(), patience=None):
    seed_all()
    net = WaveNet(name, 3 if classification else 1).to(x.device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    block = x.shape[1]
    sources = torch.tensor(ids, dtype=torch.long, device=x.device)
    labels = torch.cat([y[i] for i in ids])
    prior = None
    if classification:
        counts = torch.bincount(labels, minlength=3)
        if (counts == 0).any():
            raise ValueError("Source training set lacks a class")
        prior = counts.float() / counts.sum()
    losses, val_losses = [], []
    best_loss, best_epoch, best_state = float("inf"), 0, None
    for _ in range(epochs):
        net.train()
        total = torch.zeros((), device=x.device)
        for idx in torch.randperm(len(labels), device=x.device).split(BATCH):
            batch = (x[sources[idx // block], idx % block] - norm[0]) / norm[1]
            out = net(batch)
            loss = (nn.functional.cross_entropy(out, labels[idx]) if classification
                    else nn.functional.mse_loss(out[:, 0], labels[idx]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.detach() * len(idx)
        losses.append(float(total / len(labels)))
        if validation:
            net.eval()
            values = []
            for i in validation:
                pred = output(net, (x[i]-norm[0])/norm[1])
                loss = (nn.functional.cross_entropy(pred, y[i]) if classification
                        else nn.functional.mse_loss(pred[:, 0], y[i]))
                values.append(float(loss))
            val_losses.append(float(np.mean(values)))
            if patience is not None:
                if val_losses[-1] < best_loss:
                    best_loss, best_epoch = val_losses[-1], len(val_losses)
                    best_state = {k:v.detach().clone() for k,v in net.state_dict().items()}
                elif len(val_losses)-best_epoch >= patience:
                    break
    if best_state is not None:
        net.load_state_dict(best_state)
    if not np.isfinite(losses + val_losses).all():
        raise ValueError("Non-finite source training loss")
    return net.eval(), prior, losses, val_losses


@torch.no_grad()
def output(net, batch):
    return torch.cat([net(b) for b in batch.split(BATCH)])


def inner_score(net, batch, labels, classification):
    pred = output(net, batch)
    if classification:
        cm = torch.bincount(3 * labels + pred.argmax(1), minlength=9).reshape(3, 3)
        denom = cm.sum(0) + cm.sum(1)
        return float((2 * cm.diag() / denom.clamp_min(1)).mean())
    return -float((pred[:, 0]-labels).square().mean().sqrt())


