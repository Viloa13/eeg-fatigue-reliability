"""Pre-training audit of released SEED-VIG arrays, labels and grouped fold membership."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import GroupKFold

from seedvig_raw_local_features import _load_raw_eeg
from seedvig_raw_local_features import discretize_perclos, minutes_to_epochs


def folds(names, target_sets):
    result = []
    for targets in target_sets:
        source = sorted(set(names) - set(targets))
        groups = np.array([s.split("_")[0] for s in source])
        inner = []
        for t, v in GroupKFold(3).split(source, groups=groups):
            assert set(groups[t]).isdisjoint(groups[v])
            inner.append(dict(train=[source[i] for i in t], valid=[source[i] for i in v]))
        result.append(dict(test=targets, inner=inner))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    paths = sorted((args.data / "Raw_Data").glob("*.mat"))
    assert len(paths) == 23
    series = {}
    channels = None
    for p in paths:
        wave, fs, order = _load_raw_eeg(p)
        assert fs == 200 and wave.shape == (1416000, 17) and np.isfinite(wave).all()
        if channels is None:
            channels = order
        assert channels == order
        seq = loadmat(args.data / "perclos_labels" / p.name)["perclos"].ravel()
        assert len(seq) == 885 and np.isfinite(seq).all()
        series[p.stem] = seq
        del wave
    names = sorted(series)
    groups = sorted({s.split("_")[0] for s in names}, key=int)
    manifest = dict(experiments=names, channel_order=channels, waveform_hz=200,
                    waveform_epoch_shape=[23,885,17,1600], coverage=[],
                    loeo=folds(names,[[s] for s in names]),
                    grouped=folds(names,[[s for s in names if s.split("_")[0]==g] for g in groups]))

    def qualifies(a):
        c = np.bincount(a, minlength=3)
        return c.max() <= 0.95*len(a) and np.count_nonzero(c)>=2

    for low, high in ((0.35,0.70),(0.15,0.35)):
        ys = {s:discretize_perclos(series[s],low,high) for s in names}
        for k in (5,10,15,20):
            n = minutes_to_epochs(k)
            start = (k*60+7)//8
            head = [s for s in names if np.unique(ys[s][:n]).size>=2]
            joint = [s for s in names if all(qualifies(ys[s][i:]) for i in (0,150,start))]
            manifest["coverage"].append(dict(thresholds=[low,high], minutes=k, prefix_epochs=n,
                immediate_start=start, fixed_start=150, single_class_prefix=len(names)-len(head),
                head_eligible=head, joint_qualified=joint,
                head_and_joint=sorted(set(head)&set(joint))))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(manifest,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()

