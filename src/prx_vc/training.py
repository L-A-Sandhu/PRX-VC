"""Staged fitting with training-only chronological cross-fitting."""
from pathlib import Path
import json,pickle,shutil
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader,TensorDataset
from data_io import flatten_y
from prr_edrvfl_core import PRREDRVFL
from .models import DCRC,ContextVAE,VCMG
from .features import set_all_seeds,make_tuned_features,fit_standardizer,apply_standardizer,residual_loss
from .context import compact_history
from .inference import PRXVC,standardizer,standardize,gate_state_features,predict_residual

def loader(*arrays):
    return DataLoader(TensorDataset(*(torch.as_tensor(a,dtype=torch.float32) for a in arrays)),
                      batch_size=256,shuffle=True,generator=torch.Generator().manual_seed(42))

def save(model,path):
    torch.save({k:v.detach().cpu().clone() for k,v in model.state_dict().items()},path)

def optimizer(model,config):
    return torch.optim.AdamW(model.parameters(),lr=config['optimizer']['learning_rate'],
                             weight_decay=config['optimizer']['weight_decay'])

def update(loss,model,opt):
    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
    opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()

def fit_backbone(ds,x,y,config,seed):
    features=make_tuned_features(ds,x,config['feature_params'])
    mean,std=fit_standardizer(features);features=apply_standardizer(features,mean,std)
    model=PRREDRVFL(features.shape[1],6,**config['backbone_params'],seed=seed).fit(features,y)
    return model,mean,std,model.predict(features).astype('float32')

def fit_residual(x,target,config,device,path,validation=None,epochs=None):
    set_all_seeds(42);model=DCRC().to(device);opt=optimizer(model,config)
    batches=loader(x,target);best=float('inf');bad=0;history=[]
    budget=epochs or config['training']['residual_max_epochs']
    for epoch in range(1,budget+1):
        model.train();total=0.;count=0
        for inputs,truth in batches:
            inputs,truth=inputs.to(device),truth.to(device);p,d,m=model(inputs)
            loss=residual_loss(p,d,m,truth,config['residual']['direction_loss_weight'],config['residual']['magnitude_loss_weight'])
            update(loss,model,opt);total+=float(loss.detach())*len(inputs);count+=len(inputs)
        value=total/count
        if validation is not None:
            vx,vy,vb=validation
            residual=predict_residual(model,vx,device)*config['gate_params']['candidate_scale']
            gamma=gate_state_features(vy,vb,residual,config['gate_params'])[2]
            value=float(np.sqrt(np.mean((vb+gamma*residual-vy)**2)))
        history.append({'epoch':epoch,'training_objective':total/count,'selection_RMSE':value})
        if epochs is not None or value<best:best=value;bad=0;save(model,path)
        else:bad+=1
        pd.DataFrame(history).to_csv(path.with_suffix('.history.csv'),index=False)
        print(f'DCRC epoch {epoch}: selection {value:.7f}',flush=True)
        if epochs is None and bad>=config['training']['residual_patience']:break
    model.load_state_dict(torch.load(path,map_location=device,weights_only=True))
    return model

def crossfit(ds,config,seed,directory,device):
    x=ds.X_train;y=flatten_y(ds.Y_train);n=len(x)
    edges=[n//2,2*n//3,5*n//6,n];ids=[];bases=[];residuals=[]
    for fold,(stop,end) in enumerate(zip(edges[:-1],edges[1:]),1):
        set_all_seeds(42)
        xm=x[:stop].mean((0,1));xs=x[:stop].std((0,1));xs=np.where(xs<1e-6,1.,xs)
        ym=y[:stop].mean();ys=max(float(y[:stop].std()),1e-6)
        xt=((x[:stop]-xm)/xs).astype('float32');xh=((x[stop:end]-xm)/xs).astype('float32')
        yt=((y[:stop]-ym)/ys).astype('float32')
        base,mean,std,bp=fit_backbone(ds,xt,yt,config,seed)
        held=apply_standardizer(make_tuned_features(ds,xh,config['feature_params']),mean,std)
        bh=base.predict(held).astype('float32')
        model=fit_residual(xt,yt-bp,config,device,directory/f'crossfit_{fold}.pt',
                           epochs=config['training']['crossfit_temporal_epochs'])
        rh=predict_residual(model,xh,device)
        bases.append(bh*ys+ym);residuals.append(rh*ys*config['gate_params']['candidate_scale'])
        ids.append(np.arange(stop,end));print(f'Cross-fit {fold}: prefix {stop}, held-out {end-stop}',flush=True)
    result={'indices':np.concatenate(ids),'base':np.concatenate(bases).astype('float32'),
            'residual':np.concatenate(residuals).astype('float32')}
    result['truth']=y[result['indices']]
    np.savez_compressed(directory/'crossfit_predictions.npz',**result)
    return result

def fit_context(physical,calendar,val_physical,val_calendar,config,directory,device,max_epochs=None):
    set_all_seeds(42);model=ContextVAE().to(device);opt=optimizer(model,config)
    batches=loader(physical,calendar);best=float('inf');bad=0;history=[]
    vx=torch.as_tensor(val_physical,device=device);vc=torch.as_tensor(val_calendar,device=device)
    def objective(x,c,sample):
        _,recon,kl=model.encode(x,c,sample)
        return (recon-x).square().mean()+.001*kl
    for epoch in range(1,(max_epochs or config['training']['context_max_epochs'])+1):
        model.train();total=0.;count=0
        for x,c in batches:
            x,c=x.to(device),c.to(device);loss=objective(x,c,True)
            update(loss,model,opt);total+=float(loss.detach())*len(x);count+=len(x)
        model.eval()
        with torch.no_grad():value=float(objective(vx,vc,False))
        history.append({'epoch':epoch,'training_objective':total/count,'validation_objective':value})
        if value<best:best=value;bad=0;save(model,directory/'context_pretrain.pt')
        else:bad+=1
        pd.DataFrame(history).to_csv(directory/'context_pretrain.history.csv',index=False)
        print(f'Context epoch {epoch}: validation {value:.7f}',flush=True)
        if bad>=config['training']['context_patience']:break
    return directory/'context_pretrain.pt'

def fit_gate(training,validation,pretrained,config,directory,device,max_epochs=None):
    set_all_seeds(42);model=VCMG().to(device)
    loaded=model.load_state_dict(torch.load(pretrained,map_location=device,weights_only=True),strict=False)
    if loaded.unexpected_keys or any(not k.startswith('gate.') for k in loaded.missing_keys):
        raise ValueError('Unexpected context initialization keys')
    opt=optimizer(model,config);batches=loader(*training)
    validation=[torch.as_tensor(a,dtype=torch.float32,device=device) for a in validation]
    def score():
        model.eval()
        with torch.no_grad():
            x,c,a,l,b,r,y=validation;gamma=model(x,c,a,l,sample=False)[0]
            return float(torch.sqrt((b+gamma*r-y).square().mean()))
    best=score();save(model,directory/'vcmg.pt');bad=0;history=[{'epoch':0,'validation_RMSE':best}]
    for epoch in range(1,(max_epochs or config['training']['gate_max_epochs'])+1):
        model.train();total=0.;count=0
        for batch in batches:
            batch=[a.to(device) for a in batch];loss,_=model.objective(*batch,sample=True)
            update(loss,model,opt);total+=float(loss.detach())*len(batch[0]);count+=len(batch[0])
        value=score();history.append({'epoch':epoch,'training_objective':total/count,'validation_RMSE':value})
        if value<best-1e-8:best=value;bad=0;save(model,directory/'vcmg.pt')
        else:bad+=1
        pd.DataFrame(history).to_csv(directory/'vcmg.history.csv',index=False)
        print(f'VCMG epoch {epoch}: validation {value:.7f}',flush=True)
        if bad>=config['training']['gate_patience']:break

def train_region(root,region,output,device='auto',stage='all',max_epochs=None):
    """Fit to training windows. Validation selects epochs; test is unused."""
    reference=PRXVC(root,region,device);ds=reference.dataset;config=reference.config
    directory=Path(output)/region;directory.mkdir(parents=True,exist_ok=False)
    device=reference.device;torch.set_num_threads(1)
    if stage=='all':
        seed=int(reference.backbone.seed)
        base,mean,std,bp=fit_backbone(ds,ds.X_train,flatten_y(ds.Y_train),config,seed)
        with (directory/'backbone.pkl').open('wb') as stream:pickle.dump(base,stream)
        np.save(directory/'feature_mean.npy',mean);np.save(directory/'feature_std.npy',std)
        vf=apply_standardizer(make_tuned_features(ds,ds.X_val,config['feature_params']),mean,std)
        vb=base.predict(vf).astype('float32')
        reference.backbone=base;reference.feature_mean=mean;reference.feature_std=std
        reference.dcrc=fit_residual(ds.X_train,flatten_y(ds.Y_train)-bp,config,device,directory/'dcrc.pt',
                                  validation=(ds.X_val,flatten_y(ds.Y_val),vb))
        oof=crossfit(ds,config,seed,directory,device)
    else:
        for name in ('backbone.pkl','feature_mean.npy','feature_std.npy','dcrc.pt'):
            shutil.copy2(Path(root)/'checkpoints'/region/name,directory/name)
        oof=dict(np.load(Path(root)/'data'/region/'crossfit_predictions.npz'))
    hist={sp:compact_history(ds,getattr(ds,'X_'+sp)) for sp in ('train','val')}
    hm,hs=standardizer(hist['train'][:,:123])
    physical={sp:standardize(h[:,:123],hm,hs) for sp,h in hist.items()}
    calendar={sp:h[:,-4:] for sp,h in hist.items()}
    aux,logit,_,_=gate_state_features(oof['truth'],oof['base'],oof['residual'],config['gate_params'])
    am,astd=standardizer(aux)
    np.savez_compressed(directory/'context_scalers.npz',history_mean=hm,history_std=hs,aux_mean=am,aux_std=astd)
    vb=reference.backbone_forecast(ds.X_val)
    vr=predict_residual(reference.dcrc,ds.X_val,device)*config['gate_params']['candidate_scale']
    vaux,vlogit,_,_=gate_state_features(flatten_y(ds.Y_val),vb,vr,config['gate_params'])
    if stage=='all':
        pretrained=fit_context(physical['train'],calendar['train'],physical['val'],calendar['val'],config,directory,device,max_epochs)
    else:
        pretrained=Path(root)/'checkpoints'/region/'context_pretrain.pt'
        shutil.copy2(pretrained,directory/'context_pretrain.pt')
    idx=oof['indices']
    training=[physical['train'][idx],calendar['train'][idx],standardize(aux,am,astd),logit,oof['base'],oof['residual'],oof['truth']]
    validation=[physical['val'],calendar['val'],standardize(vaux,am,astd),vlogit,vb,vr,flatten_y(ds.Y_val)]
    fit_gate(training,validation,pretrained,config,directory,device,max_epochs)
    (directory/'training_config.json').write_text(json.dumps(config,indent=2))
    print(f'{region}: training complete, checkpoints in {directory}',flush=True)
