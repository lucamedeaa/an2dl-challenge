import os, sys, json, gc, random, math, time
from pathlib import Path
import numpy as np, pandas as pd, torch, timm
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import transforms as T
from PIL import Image
from sklearn.metrics import f1_score

W=Path('/kaggle/working/S52'); B=W/'reference'; C=[f'p_{i}' for i in range(10)]
config=json.loads((W/'paths.json').read_text()); TRAIN=Path(config['train']); TEST=Path(config['test'])
d=pd.read_csv(B/'dino_student_oof.csv').sort_values('id').reset_index(drop=True)
s=pd.read_csv(B/'siglip_student_oof.csv').sort_values('id').reset_index(drop=True)
base=.6*d[C].to_numpy()+.4*s[C].to_numpy(); y=d.label.to_numpy(); folds=d.fold.to_numpy()
test=pd.read_csv(B/'dino_student_test.csv').sort_values('id').reset_index(drop=True)
st=pd.read_csv(B/'siglip_student_test.csv').sort_values('id').reset_index(drop=True)
base_test=.6*test[C].to_numpy()+.4*st[C].to_numpy()
DEVICE='cuda'; SEED=42; SIZE=256; DIET_EPOCHS=75; FT_EPOCHS=16; WEIGHT=.2

def seed(k=SEED):
    random.seed(k); np.random.seed(k); torch.manual_seed(k); torch.cuda.manual_seed_all(k)
    torch.backends.cudnn.benchmark=False

def metric(y,p): return float(f1_score(y,p.argmax(1),average='weighted',zero_division=0))
def report(ix,p):
    y0=y[ix]; b=base[ix]; a=(1-WEIGHT)*b+WEIGHT*p
    good=b.argmax(1)==y0; ok=a.argmax(1)==y0
    shared=(d[C].to_numpy()[ix].argmax(1)!=y0)&(s[C].to_numpy()[ix].argmax(1)!=y0)
    return dict(individual=metric(y0,p),baseline=metric(y0,b),blend=metric(y0,a),delta=metric(y0,a)-metric(y0,b),corrected=int((~good&ok).sum()),introduced=int((good&~ok).sum()),shared_corrected=int((shared&ok&~good).sum()))

def export(path,frame,p):
    p=np.asarray(p); assert p.shape==(len(frame),10) and np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-4)
    x=pd.DataFrame(p,columns=C); x.insert(0,'id',frame.id.to_numpy())
    if 'label' in frame: x.insert(1,'label',frame.label.to_numpy())
    x.to_csv(path,index=False)

def save_json(p,x): p.write_text(json.dumps(x,indent=2))
def view(x,k):
    x=x.flip(-1) if k>=4 else x
    return torch.rot90(x,k%4,(-2,-1)).contiguous()

class Images(Dataset):
    def __init__(self,df,root,tf,aug=False,targets=None):
        self.ids=df.id.tolist(); self.root=root; self.tf=tf; self.aug=aug
        self.targets=np.asarray(targets if targets is not None else df.label if 'label' in df else np.zeros(len(df)),dtype=np.int64)
    def __len__(self):return len(self.ids)
    def __getitem__(self,i):
        with Image.open(self.root/(self.ids[i]+'.png')) as im:x=self.tf(im.convert('RGB'))
        if self.aug:x=view(x,random.randrange(8))
        return x,int(self.targets[i])

def loader(ds,batch,shuffle=False,k=42):
    return DataLoader(ds,batch_size=batch,shuffle=shuffle,num_workers=2,pin_memory=True,persistent_workers=True,generator=torch.Generator().manual_seed(k))

def amp(): return torch.autocast('cuda',dtype=torch.float16)
def predict(model,dl,nviews=8):
    model.eval(); out=[]
    with torch.inference_mode():
        for i,(x,_) in enumerate(dl):
            x=x.cuda(non_blocking=True)
            with amp():p=torch.stack([model(view(x,k)).float().softmax(1) for k in range(nviews)]).mean(0)
            out.append(p.cpu().numpy())
            if i and i%200==0:print('inference',i,len(dl),flush=True)
    return np.concatenate(out)

def phase(model,which):
    model.requires_grad_(which=='full'); model.eval()
    model.get_classifier().requires_grad_(True);model.get_classifier().train()
    if which=='last2':
        model.blocks[-2:].requires_grad_(True); model.blocks[-2:].train()
        model.norm.requires_grad_(True);model.norm.train()
    if which=='full':model.train()

def fit_epoch(model,dl,opt,scaler,which,smoothing,accum):
    phase(model,which);opt.zero_grad(set_to_none=True); total=0;n=0
    for i,(x,t) in enumerate(dl):
        x=x.cuda(non_blocking=True);t=t.cuda(non_blocking=True)
        with amp():loss=F.cross_entropy(model(x).float(),t,label_smoothing=smoothing)
        if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
        window=min(accum,len(dl)-(i//accum)*accum);scaler.scale(loss/window).backward()
        if (i+1)%accum==0 or i+1==len(dl):
            scaler.unscale_(opt); nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.);scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True)
        total+=loss.item()*len(t);n+=len(t)
    return total/n

def vit(n):return timm.create_model('vit_base_patch16_dinov3.lvd1689m',pretrained=True,num_classes=n,img_size=SIZE,drop_rate=.2).cuda()

def diet_one(f,adapt):
    name='diet' if adapt else 'control';out=W/name/f'fold_{f}';out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists() and (out/'best.pt').exists():return pd.read_csv(out/'val_tta.csv')[C].to_numpy()
    seed(); tr=d[d.fold!=f].reset_index(drop=True); va=d[d.fold==f].reset_index(drop=True);ix=np.flatnonzero(folds==f)
    # Draw only from this training split; instance IDs are local, not class labels.
    sub=tr.sample(n=800,random_state=SEED).reset_index(drop=True)
    model=vit(len(sub) if adapt else 10)
    cfg=timm.data.resolve_model_data_config(model); tf=T.Compose([T.Resize((SIZE,SIZE),interpolation=T.InterpolationMode.BICUBIC,antialias=True),T.ToTensor(),T.Normalize(cfg['mean'],cfg['std'])])
    cp_tf=T.Compose([T.Resize((SIZE,SIZE),interpolation=T.InterpolationMode.BICUBIC,antialias=True),T.RandomApply([T.ColorJitter(.12,.12,.1,.02)],p=.3),T.ToTensor(),T.Normalize(cfg['mean'],cfg['std'])])
    save_json(out/'config.json',dict(fold=f,seed=SEED,adapt=adapt,model='vit_base_patch16_dinov3.lvd1689m',resolution=SIZE,cp_epochs=DIET_EPOCHS if adapt else 0,cp_subset=len(sub),ft_epochs=FT_EPOCHS,preprocessing=cfg))
    if adapt:
        sub[['id']].to_csv(out/'cp_ids.csv',index=False)
        dl=loader(Images(sub,TRAIN,cp_tf,True,np.arange(len(sub))),16,True)
        phase(model,'last2'); opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4,weight_decay=.05)
        scaler=torch.amp.GradScaler('cuda'); warm=max(1,round(.1*DIET_EPOCHS));head_only=max(1,round(.05*DIET_EPOCHS))
        for ep in range(DIET_EPOCHS):
            fac=(ep+1)/warm if ep<warm else .5*(1+math.cos(math.pi*(ep-warm)/max(1,DIET_EPOCHS-warm)))
            for group in opt.param_groups:group['lr']=1e-4*fac
            loss=fit_epoch(model,dl,opt,scaler,'head' if ep<head_only else 'last2',.1,2)
            print(name,f,'CP',ep+1,DIET_EPOCHS,round(loss,5),flush=True)
        del dl,opt,scaler
    # Identical supervised head initialization, seeds and recipe in both arms.
    seed(137);model.reset_classifier(10);model.cuda();seed()
    tl=loader(Images(tr,TRAIN,tf,True),8,True);vl=loader(Images(va,TRAIN,tf),16)
    best=-1; hist=[]; bad=0
    for which,epochs in [('head',3),('full',FT_EPOCHS)]:
        phase(model,which);head=list(model.get_classifier().parameters());headids={id(p) for p in head}
        groups=[{'params':head,'lr':3e-4}]
        if which=='full':groups.insert(0,{'params':[p for p in model.parameters() if id(p) not in headids],'lr':1e-5})
        opt=torch.optim.AdamW(groups,weight_decay=.01);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=1e-7);scaler=torch.amp.GradScaler('cuda')
        for ep in range(epochs):
            loss=fit_epoch(model,tl,opt,scaler,which,.05,4);sched.step();p=predict(model,vl,1);score=metric(y[ix],p)
            hist.append(dict(phase=which,epoch=ep+1,loss=loss,val=score));save_json(out/'history.json',hist)
            if score>best:
                best=score;bad=0; torch.save(model.state_dict(),out/'best.tmp');(out/'best.tmp').replace(out/'best.pt')
            elif which=='full':bad+=1
            print(name,f,which,ep+1,round(loss,5),round(score,6),flush=True)
            if which=='full' and ep>=7 and bad>=6:break
        del opt,sched,scaler
    model.load_state_dict(torch.load(out/'best.pt',map_location='cpu',weights_only=True),strict=True);p=predict(model,vl)
    export(out/'val_tta.csv',va,p);res=report(ix,p);save_json(out/'complete.json',res);print(name,f,res,flush=True)
    del model,tl,vl;gc.collect();torch.cuda.empty_cache();return p

def full_gate(p):
    r=report(np.arange(len(d)),p); wins=sum(report(np.flatnonzero(folds==f),p[folds==f])['delta']>=0 for f in range(5))
    return r,wins,r['delta']>=.001 and wins>=3

def emit(name,p):
    export(W/f'{name}_test_tta.csv',test,p);z=(1-WEIGHT)*base_test+WEIGHT*p
    pd.DataFrame({'id':test.id,'label':z.argmax(1)}).to_csv(W/f'S52_{name}_20_students80.csv',index=False)

def diet_pilot(f):
    c=diet_one(f,False);p=diet_one(f,True);ix=np.flatnonzero(folds==f)
    print('PILOT',f,report(ix,p),'control',report(ix,c),flush=True)

def diet_infer(f):
    out=W/'diet'/f'fold_{f}';target=out/'test_tta.csv'
    if target.exists():
        q=pd.read_csv(target);assert q.id.tolist()==test.id.tolist() and len(q)==len(test);return
    m=timm.create_model('vit_base_patch16_dinov3.lvd1689m',pretrained=False,num_classes=10,img_size=SIZE,drop_rate=.2).cuda()
    m.load_state_dict(torch.load(out/'best.pt',map_location='cpu',weights_only=True),strict=True)
    cfg=json.loads((out/'config.json').read_text())['preprocessing'];tf=T.Compose([T.Resize((SIZE,SIZE),interpolation=T.InterpolationMode.BICUBIC,antialias=True),T.ToTensor(),T.Normalize(cfg['mean'],cfg['std'])]);dl=loader(Images(test,TEST,tf),8)
    p=predict(m,dl);export(target,test,p)

# Official RADIO model, frozen, no test fitting. Geometry-aware pooling is a new hypothesis.
RADIO='nvidia/C-RADIOv4-SO400M'; REV='c0457f5dc26ca145f954cd4fc5bb6114e5705ad8'
def radio_model():
    from transformers import AutoModel, CLIPImageProcessor
    proc=CLIPImageProcessor.from_pretrained(RADIO,revision=REV)
    m=AutoModel.from_pretrained(RADIO,revision=REV,trust_remote_code=True).float().cuda().eval().requires_grad_(False)
    # Respect the published processor; preserve the whole galaxy rather than center cropping.
    tf=[T.Resize((SIZE,SIZE),interpolation=T.InterpolationMode.BICUBIC,antialias=True),T.ToTensor()]
    if proc.do_rescale and abs(proc.rescale_factor-1/255)>1e-8:raise RuntimeError('Unexpected RADIO rescale factor')
    if not proc.do_rescale:raise RuntimeError('Unexpected RADIO preprocessing; inspect processor')
    if proc.do_normalize:tf.append(T.Normalize(proc.image_mean,proc.image_std))
    return m,T.Compose(tf),proc

def radio_features(m,x):
    with amp():summary,spatial=m(x)
    summary=summary.float().reshape(len(x),-1);spatial=spatial.float();h=SIZE//16
    assert spatial.ndim==3 and spatial.shape[1]==h*h,(summary.shape,spatial.shape)
    z=spatial.reshape(len(x),h,h,-1);c=z[:,h//4:3*h//4,h//4:3*h//4];central=c.mean((1,2));whole=z.mean((1,2));outer=(whole*h*h-central*(h//2)**2)/(h*h-(h//2)**2);std=spatial.std(1,unbiased=False)
    return torch.cat([summary,central,outer,std],1),summary.shape[1]

def cache(m,tf,frame,root,key):
    path=W/f'radio_{key}.npy';meta=W/f'radio_{key}.json'
    if path.exists() and meta.exists():
        q=json.loads(meta.read_text());assert q['ids']==frame.id.tolist();return np.load(path,mmap_mode='r'),q['summary_dim']
    dl=loader(Images(frame,root,tf),8);n=0;arr=None;sd=None
    with torch.inference_mode():
        for i,(x,_) in enumerate(dl):
            x=x.cuda(non_blocking=True);fs=[]
            for k in range(8):
                a,sd=radio_features(m,view(x,k));assert torch.isfinite(a).all();fs.append(a.cpu().numpy())
            v=np.stack(fs,1).astype(np.float16);assert np.isfinite(v).all()
            if arr is None:arr=np.lib.format.open_memmap(path,mode='w+',dtype='float16',shape=(len(frame),8,v.shape[-1]));print('RADIO CACHE',key,arr.shape,'summary',sd,flush=True)
            arr[n:n+len(x)]=v;n+=len(x)
            if i%100==0:print('RADIO',key,n,len(frame),flush=True)
    assert n==len(frame);arr.flush();del arr;save_json(meta,dict(ids=frame.id.tolist(),summary_dim=sd));return np.load(path,mmap_mode='r'),sd

class Head(nn.Module):
    def __init__(self,dim,sd,kind):
        super().__init__();self.sd=sd;self.kind=kind
        self.net=nn.Sequential(nn.LayerNorm(sd),nn.Linear(sd,10)) if kind=='linear' else nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,512),nn.GELU(),nn.Dropout(.3),nn.Linear(512,10))
    def forward(self,x):return self.net(x[...,:self.sd] if self.kind=='linear' else x)

def head_predict(m,x,chunk=128):
    m.eval();out=[]
    with torch.inference_mode():
        for i in range(0,len(x),chunk):
            a=torch.from_numpy(np.array(x[i:i+chunk],dtype=np.float32)).cuda();p=m(a).float().softmax(-1).mean(1);out.append(p.cpu().numpy())
    return np.concatenate(out)

def radio():
    m,tf,proc=radio_model()
    # Processor and tensor contract smoke check before expensive caching.
    with Image.open(TRAIN/(d.id.iloc[0]+'.png')) as im:
        im=im.convert('RGB').resize((SIZE,SIZE),Image.Resampling.BICUBIC);v=proc(images=im,return_tensors='pt',do_resize=False,do_center_crop=False).pixel_values
        assert v.shape==(1,3,SIZE,SIZE) and torch.allclose(v[0],tf(im),atol=1e-5)
    with torch.inference_mode():a,sd=radio_features(m,v.cuda());print('RADIO SMOKE PASS',a.shape,sd,flush=True)
    X,sd=cache(m,tf,d,TRAIN,'train');P={}; candidates={}
    for kind in ['linear','spatial']:
        p=np.empty((len(d),10));fold_models=[]
        for f in range(5):
            seed();tr=np.flatnonzero(folds!=f);va=np.flatnonzero(folds==f)
            xx=torch.from_numpy(tr.astype(np.int64));yy=torch.from_numpy(y[tr].astype(np.int64));dl=DataLoader(TensorDataset(xx,yy),batch_size=128,shuffle=True,generator=torch.Generator().manual_seed(SEED))
            h=Head(X.shape[-1],sd,kind).cuda();opt=torch.optim.AdamW(h.parameters(),lr=1e-3,weight_decay=.01);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=35)
            for ep in range(35):
                h.train()
                for a,t in dl:
                    k=torch.randint(8,(len(a),));a=torch.from_numpy(np.array(X[a.numpy(),k.numpy()],dtype=np.float32)).cuda();t=t.cuda();loss=F.cross_entropy(h(a),t,label_smoothing=.05);opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                sched.step()
            p[va]=head_predict(h,X[va]);out=W/f'radio_{kind}_fold{f}.pt';torch.save(h.cpu().state_dict(),out);fold_models.append(out);print('RADIO',kind,f,report(va,p[va]),flush=True);del xx,yy,dl,h,opt,sched;gc.collect()
        export(W/f'radio_{kind}_oof.csv',d,p);r,wins,gate=full_gate(p);P[kind]=(r,wins,gate);candidates[kind]=fold_models
    save_json(W/'radio_gate.json',P);print('RADIO GATE',P,flush=True)
    # Keep validation artifacts; test caching is a separate gated job.
    del m,X;gc.collect();torch.cuda.empty_cache()

def radio_infer():
    P=json.loads((W/'radio_gate.json').read_text());good=[k for k in P if P[k][2]]
    if not good:print('RADIO STOP',flush=True);return
    kind=max(good,key=lambda k:P[k][0]['blend']);m,tf,_=radio_model();Xtest,sd=cache(m,tf,test,TEST,'test');del m;gc.collect();torch.cuda.empty_cache();out=[]
    for path in [W/f'radio_{kind}_fold{f}.pt' for f in range(5)]:
        h=Head(Xtest.shape[-1],sd,kind).cuda();h.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));out.append(head_predict(h,Xtest));del h
    emit('RADIO_'+kind,np.mean(out,axis=0))

if __name__=='__main__':
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    print(sys.argv[1],torch.__version__,timm.__version__,torch.cuda.get_device_name(0),flush=True)
    seed();mode=sys.argv[1]
    if mode=='diet_pilot':diet_pilot(int(sys.argv[2]))
    elif mode=='diet_adapt':diet_one(int(sys.argv[2]),True)
    elif mode=='diet_infer':diet_infer(int(sys.argv[2]))
    elif mode=='radio':radio()
    elif mode=='radio_infer':radio_infer()
    else:raise ValueError(mode)
