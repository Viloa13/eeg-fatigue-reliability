"""Run the blind adaptation check first, then export fold-level predictions."""
import argparse
import json
from pathlib import Path
import numpy as np
import seedvig_blind_pilot as p
from scipy.io import loadmat
import torch
from time import perf_counter

SEEDS = (20261203,20261204,20261205)
NETS = ("EEGNet","ShallowConvNet")


def tune(netname,x,y,names,fold,cls):
    fold_ids=lambda seq:[names.index(s) for s in seq]
    models=[]
    scores=[]
    audit=[]
    for lr in p.BASE_LRS:
        cached=[]; observations=[]
        for part in fold["inner"]:
            train,valid=fold_ids(part["train"]),fold_ids(part["valid"])
            assert not set(fold_ids(fold["test"])).intersection(train+valid)
            norm=p.normalizer(x,train)
            net,prior,_,loss=p.train_base(netname,x,y,train,norm,lr,20 if cls else 60,cls,valid,patience=8)
            best=int(np.argmin(loss))+1
            cached.append((net,prior,norm,valid,best))
            observations.extend(p.inner_score(net,(x[i]-norm[0])/norm[1],y[i],cls) for i in valid)
            audit.append(dict(lr=lr,validation=part["valid"],best_epoch=best,validation_loss=loss))
        models.append(cached); scores.append(float(np.mean(observations)))
    win=int(np.argmax(scores)); hs=[]
    for params in p.HEAD_PARAMS:
        values=[]
        for net,prior,norm,valid,_ in models[win]:
            for i in valid:
                z=(x[i]-norm[0])/norm[1]
                head,_=p.fit_head(net,z[:75],y[i][:75],prior,*params)
                values.append(p.inner_score(head,z[150:],y[i][150:],cls))
        hs.append(float(np.mean(values)))
    return dict(lr=p.BASE_LRS[win],epochs=int(np.median([m[-1] for m in models[win]])),
                head=p.HEAD_PARAMS[int(np.argmax(hs))],head_candidates=p.HEAD_PARAMS,
                inner_head_scores=hs,inner_base_scores=scores,inner=audit)


def check_adaptation(base,z,y,prior,params):
    prefix=z[:75]
    a=p.prefix_adabn(base,prefix,75); b=p.prefix_adabn(base,prefix,32)
    errors={}
    for key,v in a.named_buffers():
        if 'running_' in key:
            other=dict(b.named_buffers())[key]
            torch.testing.assert_close(v,other,rtol=1e-5,atol=1e-5)
            errors[key]=float((v-other).abs().max())
    u=p.output(a,z[150:]); v=p.output(b,z[150:])
    torch.testing.assert_close(u,v,rtol=1e-5,atol=1e-5)
    errors['suffix_output']=float((u-v).abs().max())
    changed=any(not torch.equal(v,dict(base.named_buffers())[k]) for k,v in a.named_buffers() if 'running_' in k)
    assert changed
    if prior is not None:
        first = p.prior_model(base, prior, y[:75])
        second = p.prior_model(base, prior, y[:75])
        assert torch.equal(first.head.bias, second.head.bias)
        assert torch.isfinite(first.head.bias).all()
    head,route=p.fit_head(base,prefix,y[:75],prior,*params)
    assert route=='head'
    assert all(torch.equal(v,head.features.state_dict()[k]) for k,v in base.features.state_dict().items())
    def loss(net):
        pred=p.output(net,prefix)
        return float(torch.nn.functional.cross_entropy(pred,y[:75]) if prior is not None else
                     torch.nn.functional.mse_loss(pred[:,0],y[:75]))
    distance=sum(float((u-v).detach().square().sum()) for u,v in zip(head.head.parameters(),base.head.parameters()))**0.5
    before,after=loss(base),loss(head)
    assert distance>0 and after<before,(distance,before,after)
    return dict(max_abs_difference=errors,head_distance=distance,prefix_loss_before=before,prefix_loss_after=after)


def save_fold(path,base,z,raw,y,prior,hp,meta):
    arrays=dict(perclos=raw.cpu().numpy(),truth=y.cpu().numpy(),epoch=np.arange(len(y)))
    meta=dict(meta,selected=hp,budgets={})
    def save(key,model,start):
        values=p.output(model,z[start:])
        if prior is not None: values=values.softmax(1)
        else: values=values[:,0]
        a=values.cpu().numpy()
        assert len(a)==len(y)-start and np.isfinite(a).all()
        if prior is not None: np.testing.assert_allclose(a.sum(1),1,atol=1e-5)
        arrays[key]=a
    save('source_0',base,0)
    meta['budgets'][0]=dict(n=0,start=0,counts=[0,0,0] if prior is not None else None,mean=None,sd=None,route='source')
    for k,n,start in p.BUDGETS:
        head,route=p.fit_head(base,z[:n],y[:n],prior,*hp['head'])
        save(f'head_{k}',head,start)
        save(f'adabn_{k}',p.prefix_adabn(base,z[:n],32),start)
        if prior is not None: save(f'prior_{k}',p.prior_model(base,prior,y[:n]),start)
        meta['budgets'][k]=dict(n=n,start=start,fixed_start=150,route=route,
            counts=torch.bincount(y[:n],minlength=3).tolist() if prior is not None else None,
            mean=float(raw[:n].mean()),sd=float(raw[:n].std(unbiased=False)))
    arrays['metadata']=np.array(json.dumps(meta,allow_nan=False))
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f: np.savez_compressed(f,**arrays)
    with np.load(tmp) as f:
        for key,value in arrays.items(): assert f[key].shape==value.shape
    tmp.replace(path)


def verify_regression_head(device):
    from inspect import getfile
    from seedvig_blind_models import WaveNet
    torch.manual_seed(20261203)
    model = WaveNet('ShallowConvNet', 1).to(device).eval()
    x = torch.randn(75, 17, 1600, device=device)
    with torch.no_grad():
        labels = p.output(model, x)[:, 0] + .01
        before = float((p.output(model, x)[:, 0] - labels).square().mean())
    head, _ = p.fit_head(model, x, labels, None, .01, .001, 10)
    after = float((p.output(head, x)[:, 0] - labels).square().mean())
    print(f'Regression head loaded from {getfile(p.fit_head)} | {device} smoke MSE {before:.8g} -> {after:.8g}', flush=True)
    if not after < before:
        raise RuntimeError('Regression head failed the startup descent check')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--out',type=Path,default=Path('full_outputs'))
    ap.add_argument('--preflight-only',action='store_true')
    ap.add_argument('--primary-only',action='store_true',help='Stop after the 23-fold primary classification and regression batch.')
    args=ap.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    verify_regression_head(torch.device('cuda'))
    inv=json.loads(Path(__file__).with_name('data_and_folds.json').read_text())
    names,x,blind_labels=p.load_data(args.data,torch.device('cuda'),False)
    torch.cuda.reset_peak_memory_stats(x.device)
    full_labels = None
    for family,task in [('preflight','primary'),('preflight','regression'),('loeo','primary'),('loeo','regression'),
                       ('loeo','old'),('grouped','primary'),('grouped','regression'),('grouped','old')]:
        if args.preflight_only and family!='preflight': break
        if args.primary_only and (task=='old' or family=='grouped'): break
        if family == 'preflight':
            raw = blind_labels
        else:
            if full_labels is None:
                full_labels = [
                    torch.tensor(loadmat(args.data/'perclos_labels'/(s+'.mat'))['perclos'].ravel(),
                                 device=x.device, dtype=torch.float64)
                    for s in names
                ]
            raw = full_labels
        cls=task!='regression'
        cuts=[.15,.35] if task=='old' else [.35,.70]
        y=[torch.bucketize(a,a.new_tensor(cuts),right=True) if cls else a.float() for a in raw]
        folds=inv['loeo'] if family=='preflight' else inv[family]
        for fold in folds:
            if family=='preflight' and fold['test']!=[p.TARGET]:continue
            ids=[names.index(s) for s in fold['test']]
            train=[i for i in range(len(names)) if i not in ids]
            seeds=SEEDS if family=='loeo' and task!='old' else SEEDS[:1]
            for name in NETS:
                def path(seed,i):
                    ext='json' if family=='preflight' else 'npz'
                    return args.out/f'{family}_{task}_{name}_{seed}_{names[i]}.{ext}'
                if family!='preflight' and all(path(s,i).exists() for s in seeds for i in ids):continue
                started = perf_counter()
                p.SEED=SEEDS[0]
                hp=tune(name,x,y,names,fold,cls)
                norm=p.normalizer(x,train)
                for seed in seeds:
                    p.SEED=seed
                    base,prior,_,_=p.train_base(name,x,y,train,norm,hp['lr'],hp['epochs'],cls)
                    for i in ids:
                        z=(x[i]-norm[0])/norm[1]
                        if family=='preflight':
                            check=check_adaptation(base,z,y[i][:75],prior,hp['head'])
                            report = dict(check=check, selected=hp, seconds=perf_counter()-started,
                                          peak_gpu_gib=torch.cuda.max_memory_allocated(x.device)/2**30)
                            path(seed,i).write_text(json.dumps(report,indent=2), encoding='utf-8')
                            print(name,task,check,flush=True)
                        else:
                            save_fold(path(seed,i),base,z,raw[i],y[i],prior,hp,
                                      dict(family=family,task=task,model=name,seed=seed,experiment=names[i],test=fold['test'],
                                           source_prior=prior.tolist() if cls else None,
                                           source_mean=float(torch.cat([raw[j] for j in train]).mean())))
                print(family,task,name,fold['test'],flush=True)

if __name__=='__main__':main()

