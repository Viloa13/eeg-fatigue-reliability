"""Compact EEGNet and shallow filter-bank CNN for 17-channel, 8-second epochs."""
from copy import deepcopy

import torch
from torch import nn


class Square(nn.Module):
    def forward(self, x):
        return x.square()


class SafeLog(nn.Module):
    def forward(self, x):
        return x.clamp_min(1e-6).log()


class WaveNet(nn.Module):
    def __init__(self, name, outputs):
        super().__init__()
        if name == "EEGNet":
            self.features = nn.Sequential(
                nn.Conv2d(1, 8, (1, 64), padding="same", bias=False),
                nn.BatchNorm2d(8),
                nn.Conv2d(8, 16, (17, 1), groups=8, bias=False),
                nn.BatchNorm2d(16), nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(0.5),
                nn.Conv2d(16, 16, (1, 16), padding="same", groups=16, bias=False),
                nn.Conv2d(16, 16, 1, bias=False), nn.BatchNorm2d(16),
                nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(0.5), nn.Flatten(),
            )
            size = 16 * 50
        elif name == "ShallowConvNet":
            self.features = nn.Sequential(
                nn.Conv2d(1, 40, (1, 25)), nn.Conv2d(40, 40, (17, 1), bias=False),
                nn.BatchNorm2d(40), Square(), nn.AvgPool2d((1, 75), stride=(1, 15)),
                SafeLog(), nn.Dropout(0.5), nn.Flatten(),
            )
            size = 40 * 101
        else:
            raise ValueError(name)
        self.head = nn.Linear(size, outputs)

    def forward(self, x):
        return self.head(self.features(x.unsqueeze(1)))


@torch.no_grad()
def prefix_adabn(source, prefix, batch_size):
    adapted = deepcopy(source).eval()
    if not len(prefix):
        return adapted
    for index, layer in enumerate(adapted.features):
        if not isinstance(layer, nn.BatchNorm2d):
            continue
        count = 0
        for batch in prefix.split(batch_size):
            z = adapted.features[:index](batch.unsqueeze(1)).double()
            variance, mean = torch.var_mean(z, dim=(0, 2, 3), unbiased=False)
            n = z.numel() // z.shape[1]
            if count == 0:
                pooled_mean, m2 = mean, variance * n
            else:
                delta = mean - pooled_mean
                m2 = m2 + variance * n + delta.square() * (count * n / (count + n))
                pooled_mean = pooled_mean + delta * (n / (count + n))
            count += n
        layer.running_mean.copy_(pooled_mean)
        layer.running_var.copy_(m2 / count)
    return adapted


def prior_model(source, prior, labels):
    adapted = deepcopy(source).eval()
    if len(labels):
        counts = torch.bincount(labels, minlength=3)
        posterior = (counts + 75 * prior) / (len(labels) + 75)
        with torch.no_grad():
            adapted.head.bias.add_(torch.log(posterior / prior))
    return adapted


def fit_head(source, prefix, labels, prior, gamma, lr, steps):
    if not len(labels):
        return deepcopy(source).eval(), "source"
    if prior is not None and labels.unique().numel() == 1:
        return prior_model(source, prior, labels), "prior"
    adapted = deepcopy(source).eval()
    with torch.no_grad():
        features = adapted.features(prefix.unsqueeze(1))
    anchors = [p.detach().clone() for p in adapted.head.parameters()]
    optimizer = torch.optim.Adam(adapted.head.parameters(), lr=lr)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        logits = adapted.head(features)
        if prior is None:
            loss = nn.functional.mse_loss(logits[:, 0], labels)
        else:
            loss = nn.functional.cross_entropy(logits, labels)
        penalty = sum((p-a).square().sum() for p, a in zip(adapted.head.parameters(), anchors))
        (loss + 0.5 * gamma * penalty).backward()
        if prior is not None:
            optimizer.step()
            continue
        # Minimize the quadratic prefix objective along the proposed Adam step.
        parameters = list(adapted.head.parameters())
        previous = [p.detach().clone() for p in parameters]
        optimizer.step()
        with torch.no_grad():
            delta = [p-old for p, old in zip(parameters, previous)]
            change = nn.functional.linear(features, *delta)[:, 0].double()
            curvature = 2*change.square().mean() + gamma*sum(d.double().square().sum() for d in delta)
            slope = sum((p.grad.double()*d.double()).sum() for p,d in zip(parameters,delta))
            scale = (-slope/curvature.clamp_min(1e-30)).clamp(0,1)
            for p, old, d in zip(parameters, previous, delta):
                p.copy_(old + scale*d)
    return adapted, "head"

