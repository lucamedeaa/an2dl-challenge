"""X06/X07: DINOv2 soft self-training with a fixed heterogeneous teacher."""
import argparse, hashlib, json, os, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.metrics import f1_score
from an2dl_cnn_ensemble_lean import build_model, get_transforms, seed_all, seed_worker, metrics, save_torch, save_json, save_csv

COLS=[f'p_{i}' for i in range(10)]
MODEL='facebook/dinov2-small'
REV='ed25f3a31f01632728cabb09d1542f84ab7b0056'
MEMBERS={'R02':'tta','F04':'tta','F07':'tta','H01':'standard','H02':'tta'}

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(ok,msg):
    if not ok: raise ValueError(msg)

def splits(root,smoke):
    s=pd.read_csv(root/'data/validation_split.csv',dtype={'id':str,'group_id':str})
    require(s.id.is_unique and s.group_id.notna().all() and s.label.isin(range(10)).all(),'Invalid split')
    tr=s[s.split=='train'].copy().reset_index(drop=True); va=s[s.split=='validation'].copy().reset_index(drop=True)
    require(not set(tr.group_id)&set(va.group_id),'Group leakage')
    require(smoke or (len(tr),len(va))==(3196,799),'Wrong split size')
    for d in (tr,va): d['source']='train';d['weight']=1.
    return tr,va

class Images(Dataset):
    def __init__(self,root,rows,tf):
        self.root=root; self.rows=rows.reset_index(drop=True); self.tf=tf
        self.paths=[root/'data/raw'/r.source/f'{r.id}.png' for r in self.rows.itertuples()]
        missing=[str(p) for p in self.paths if not p.is_file()];require(not missing,f'Missing images: {missing[:3]}')
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        r=self.rows.iloc[i]
        with Image.open(self.paths[i]) as im: x=self.tf(im.convert('RGB'))
        q = (r[COLS].to_numpy(dtype=np.float32) if r.source=='test' else np.eye(10,dtype=np.float32)[int(r.label)])
        return x,int(r.label),float(r.weight),q

def make_loader(root,rows,tf,batch,workers,shuffle,seed):
    return DataLoader(Images(root,rows,tf),batch_size=batch,shuffle=shuffle,num_workers=workers,
                      worker_init_fn=seed_worker,generator=torch.Generator().manual_seed(seed),pin_memory=torch.cuda.is_available())

def pred_csv(out,rows,p,mode):
    d=pd.DataFrame({'id':rows.id,'label':rows.label,'pred':p.argmax(1)});d[COLS]=p
    save_csv(out/f'{mode}_predictions.csv',d)

def ens_report(root,va,p):
    # Optional: compare with the exact five existing predictions on the same IDs.
    arrays=[]
    for name,mode in MEMBERS.items():
        path=root/'baselines/predictions'/name/f'{mode}_predictions.csv'
        if not path.exists(): return None
        d=pd.read_csv(path,dtype={'id':str}).set_index('id');require(d.index.is_unique and set(va.id)<=set(d.index),'Baseline IDs mismatch')
        d=d.loc[va.id];require(np.array_equal(d.label,va.label),'Baseline labels mismatch');q=d[COLS].to_numpy();require(np.allclose(q.sum(1),1,atol=1e-5) and np.isfinite(q).all() and (q>=0).all(),'Invalid baseline probs');arrays.append(q)
    a=np.stack(arrays);base=a.mean(0);y=va.label.to_numpy();bp=base.argmax(1);pred=p.argmax(1);shared=(a.argmax(2)!=y).all(0)
    return {'baseline':metrics(y,bp,list(range(10))), 'six_equal':metrics(y,((5*base+p)/6).argmax(1),list(range(10))), 'recovered':int(((bp!=y)&(pred==y)).sum()),'new_errors':int(((bp==y)&(pred!=y)).sum()),'shared_errors_recovered':int((shared&(pred==y)).sum()),'shared_errors':int(shared.sum())}

DINO_MODELS={
    'X06':('facebook/dinov2-small','ed25f3a31f01632728cabb09d1542f84ab7b0056'),
    'X07':('facebook/dinov2-base','f9e44c814b77203eaa57a6bdbbd535f21ede1415')}
class Dino(nn.Module):
    def __init__(self,model_id,revision,random_init=False):
        super().__init__()
        from transformers import Dinov2Model,Dinov2Config
        self.backbone=Dinov2Model(Dinov2Config(hidden_size=64,num_hidden_layers=2,num_attention_heads=4,intermediate_size=128,patch_size=14,image_size=224)) if random_init else Dinov2Model.from_pretrained(model_id,revision=revision,use_safetensors=True)
        self.head=nn.Sequential(nn.Dropout(.3),nn.Linear(self.backbone.config.hidden_size,10))
    def forward(self,x): return self.head(self.backbone(pixel_values=x).last_hidden_state[:,0])

@torch.inference_mode()
def evaluate(model,loader,dev,tta=False):
    model.eval();ys=[];ps=[]
    for x,y,_,_ in loader:
        x=x.to(dev)
        with torch.autocast('cuda',dtype=torch.float16,enabled=dev.type=='cuda'):
            p=torch.stack([model(torch.rot90(z,k,(-2,-1))).float().softmax(1) for z in (x,x.flip(-1)) for k in range(4)]).mean(0) if tta else model(x).float().softmax(1)
        ys.extend(y.tolist());ps.append(p.cpu().numpy())
    p=np.concatenate(ps);return metrics(ys,p.argmax(1),list(range(10))),p

def training_loss(logits,y,sw,q,cw,soft):
    hard=F.cross_entropy(logits.float(),y,label_smoothing=.05,reduction='none')
    soft_per=-(q*F.log_softmax(logits.float(),dim=1)).sum(1)
    return (torch.where(sw<1,soft_per,hard)*sw).sum()/sw.sum()

def train(a,root,out,tr,va,dev):
    pseudo=True;size=224;seed=42
    model_id, revision = DINO_MODELS[a.run]
    soft=True
    epochs=20 if a.epochs is None else a.epochs
    lr=2e-5;headlr=2e-4;aug='standard';patience=7
    counts=tr.label.value_counts().reindex(range(10),fill_value=0).to_numpy();cw=None
    if pseudo:
        require((counts>0).all(),'Missing genuine class')
        ps=pd.read_csv(a.pseudo,dtype={'id':str})
        require(len(ps)>0 and ps.id.notna().all() and ps.id.is_unique and ps.label.isin(range(10)).all(),'Invalid pseudo rows')
        q=ps[COLS].to_numpy(dtype=np.float64);labels=ps.label.to_numpy(dtype=int)
        require(np.isfinite(q).all() and (q>=0).all() and np.allclose(q.sum(1),1,atol=1e-5,rtol=0),'Invalid teacher probabilities')
        require(np.array_equal(q.argmax(1),labels) and np.allclose(q.max(1),ps.confidence.to_numpy(),atol=1e-6,rtol=0),'Inconsistent pseudo labels/confidence')
        thresholds=np.array([.90]*10 if a.run!='P05' else [.90,.90,.90,.90,.90,.85,.85,.80,.90,.90])
        require((ps.confidence.to_numpy()+1e-8>=thresholds[labels]).all(),'Below policy confidence threshold')
        require(not set(ps.id)&(set(tr.id)|set(va.id)),'Pseudo ID overlap')
        ps['source']='test';ps['weight']=.5
        require(a.smoke or len(ps)==5744,'Unexpected pseudo count')
        if a.smoke:tr=tr.iloc[:32].copy();ps=ps.iloc[:16].copy()
        tr=pd.concat([tr,ps[['id','label','source','weight']+COLS]],ignore_index=True)
    if a.smoke:epochs=1
    cfg={'run':a.run,'arch':model_id.split('/')[-1],'model':model_id,'revision':revision,'size':size,'seed':seed,'epochs':epochs,'head_epochs':1 if a.smoke else 3,'batch_size':a.batch_size,'backbone_lr':lr,'fine_head_lr':headlr,'head_lr':.001,'dropout':.3,'weight_decay':1e-4,'label_smoothing':.05,'weighted':False,'pseudo_weight':.5,'pseudo_target':'soft' if soft else 'hard','pseudo_policy':'adaptive' if a.run=='P05' else 'global090','soft_temperature':1.0 if soft else None,'augmentation':aug,'train_samples':len(tr),'val_samples':len(va),'split_sha256':sha(root/'data/validation_split.csv'),'pseudo_sha256':sha(a.pseudo) if pseudo else None,'amp':dev.type=='cuda','torch':str(torch.__version__),'script_sha256':sha(__file__),'smoke':a.smoke,'random_init':a.random_init}
    if not a.smoke:
        out.mkdir(parents=True,exist_ok=True)
        if (out/'metrics.json').exists():raise FileExistsError('Run already complete')
        if (out/'config.json').exists():require(json.loads((out/'config.json').read_text())==cfg,'Resume config mismatch')
        else:save_json(out/'config.json',cfg)
    resume=not a.smoke and (out/'last.pt').exists()
    model=Dino(model_id,revision,a.random_init);head=model.head
    model.to(dev);tft,tfv=get_transforms(size,aug);vl=make_loader(root,va,tfv,a.batch_size,a.workers,False,seed)
    state=torch.load(out/'last.pt',map_location='cpu',weights_only=True) if resume else None
    if state:model.load_state_dict(state['model']);history=state['history'];best=state['best'];best_epoch=state['best_epoch'];best_phase=state['best_phase'];stale=state['stale']
    else:history=[];best=-1.;best_epoch=0;best_phase='';stale=0
    best_state=None
    for phase,num in [('head',cfg['head_epochs']),('fine_tune',epochs)]:
        if state and state['phase']=='fine_tune' and phase=='head':continue
        for par in model.parameters():par.requires_grad_(phase=='fine_tune')
        for par in head.parameters():par.requires_grad_(True)
        hids={id(p) for p in head.parameters()};groups=[{'params':list(head.parameters()),'lr':.001 if phase=='head' else headlr}]
        if phase=='fine_tune':groups.insert(0,{'params':[p for p in model.parameters() if id(p) not in hids],'lr':lr})
        opt=torch.optim.AdamW(groups,weight_decay=1e-4);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=num) if phase=='fine_tune' else None;scaler=torch.amp.GradScaler('cuda',enabled=dev.type=='cuda',init_scale=1024.)
        start=1
        if state and state['phase']==phase:
            opt.load_state_dict(state['optimizer']);scaler.load_state_dict(state['scaler']);start=state['epoch']+1
            if sched:sched.load_state_dict(state['scheduler'])
        elif phase=='fine_tune':stale=0
        for ep in range(start,num+1):
            if phase=='fine_tune' and stale>=patience:break
            epoch_seed=seed+ep+(1000 if phase=='fine_tune' else 0);seed_all(epoch_seed,False)
            tl=make_loader(root,tr,tft,a.batch_size,a.workers,True,epoch_seed);model.train(phase=='fine_tune');head.train();ys=[];preds=[];loss_sum=0.;n=0;updates=0;skips=0
            for i,(x,y,sw,q) in enumerate(tl,1):
                x,y,sw,q=x.to(dev),y.to(dev),sw.to(dev,dtype=torch.float32),q.to(dev,dtype=torch.float32);opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16,enabled=dev.type=='cuda'):
                    logits=model(x)
                    loss=training_loss(logits,y,sw,q,cw,soft)
                require(torch.isfinite(loss).item(),'Non-finite training loss');scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1.);old_scale=scaler.get_scale();scaler.step(opt);scaler.update();skipped=scaler.get_scale()<old_scale;updates+=int(not skipped);skips+=int(skipped);ys.extend(y.cpu().tolist());preds.extend(logits.detach().argmax(1).cpu().tolist());loss_sum+=loss.item()*len(y);n+=len(y)
                if i%50==0:print(f'  {i}/{len(tl)} loss={loss_sum/n:.4f}',flush=True)
                if a.smoke and i==2:break
            require(updates>0,'All AMP optimizer updates skipped')
            if sched:sched.step()
            vm,p=evaluate(model,vl,dev);tm=metrics(ys,preds,list(range(10)));row={'phase':phase,'epoch':ep,'train_loss':loss_sum/n,'optimizer_updates':updates,'amp_skips':skips,**{f'train_{k}':v for k,v in tm.items()},**{f'val_{k}':v for k,v in vm.items()}};history.append(row)
            if vm['weighted_f1']>best:
                best=vm['weighted_f1'];best_epoch=ep;best_phase=phase;stale=0
                if a.smoke:best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                else:save_torch(out/'best.pt',{'model':model.state_dict()})
            else:stale+=1
            if not a.smoke:
                save_torch(out/'last.pt',{'model':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':sched.state_dict() if sched else None,'scaler':scaler.state_dict(),'phase':phase,'epoch':ep,'history':history,'best':best,'best_epoch':best_epoch,'best_phase':best_phase,'stale':stale});save_csv(out/'history.csv',pd.DataFrame(history))
            print(json.dumps(row),flush=True)
    model.load_state_dict(best_state if a.smoke else torch.load(out/'best.pt',map_location='cpu',weights_only=True)['model']);res={'best_phase':best_phase,'best_epoch':best_epoch}
    for mode in ('standard','tta'):
        m,p=evaluate(model,vl,dev,tta=mode=='tta');res[mode]=m;res[f'{mode}_ensemble']=ens_report(root,va,p)
        if not a.smoke:pred_csv(out,va,p,mode)
    if not a.smoke:save_json(out/'metrics.json',res);(out/'last.pt').unlink(missing_ok=True)
    print(json.dumps(res,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',choices=['X06','X07'],required=True);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--out',type=Path,required=True);p.add_argument('--pseudo',type=Path);p.add_argument('--device',choices=['cpu','mps','cuda'],required=True);p.add_argument('--batch-size',type=int,default=16);p.add_argument('--workers',type=int,default=0);p.add_argument('--epochs',type=int);p.add_argument('--smoke',action='store_true');p.add_argument('--random-init',action='store_true');a=p.parse_args()
    require(not a.random_init or a.smoke,'Random init only smoke');require(a.pseudo is not None,'--pseudo required');require(a.batch_size>0 and (a.epochs is None or a.epochs>0),'Invalid hyperparameters');require(a.device!='cuda' or torch.cuda.is_available(),'CUDA unavailable');require(a.device!='mps' or torch.backends.mps.is_available(),'MPS unavailable');dev=torch.device(a.device);torch.set_num_threads(2);seed_all(42,False);root=a.root.resolve();out=a.out.resolve();tr,va=splits(root,a.smoke)
    if a.smoke:va=va.iloc[:8]
    train(a,root,out,tr,va,dev)
    if a.smoke:print('SMOKE PASSED — no files written',flush=True)
if __name__=='__main__':main()
