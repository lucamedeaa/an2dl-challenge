# Historical Kaggle source template; not an executed evaluation notebook.

# %% [markdown]
# # S52 — DIET-CP + C-RADIOv4, dual T4
# **Attach only `S52_student_reference.zip` (2.2 MB); Internet ON; GPU T4 ×2.** Competition data is automatically downloaded if missing. Model weights are downloaded directly from public general-purpose repositories; no astronomy checkpoint, no external task dataset, no test training. Student probabilities are used for scoring and final probability averaging only.
# 
# - DIET-CP inspired by Rodas et al. (arXiv:2509.06990): 800 train-only instances, 75 epochs (shortened from 150), 256px (instead of 224), D4 + conservative colour augmentation, last two blocks + norm. Matched supervised control on folds 2 and 0; 3 head epochs + up to 16 full fine-tuning epochs; select checkpoint by standard validation F1, D4 TTA. Continue only if pooled individual gain >=0.002 vs control and student blend gain >=0.001. Remaining 3 folds adaptation only. Full OOF gate >=0.001, nonnegative improvement in >=3 folds. Exploratory CV, not independent test.
# - RADIO: official NVIDIA C-RADIOv4-SO400M, pinned revision c0457f5, 256px, summary-only linear head vs summary + central/outer/std spatial feature MLP, D4 frozen feature cache reused for 5 folds. Same full OOF gate; no backbone fine-tuning in this notebook. Use subject to course license rules. Remote model code is from official repo.
# - Fixed 80% student 60/40 + 20% new model probability blend. No test-label or leaderboard selection. Both tracks run independently, dynamic GPU assignment between jobs. If any job fails the other continues; review logs. At end `S52_results.zip` contains compact reports and any generated submission, while checkpoint files remain in the working directory.

# %%
import os, sys, json, zipfile, shutil, hashlib, subprocess, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import f1_score
INPUT=Path('/kaggle/input'); W=Path('/kaggle/working/S52'); W.mkdir(parents=True,exist_ok=True)
assert torch.cuda.device_count()==2, 'Select GPU T4 x2'
print('GPUS:',[torch.cuda.get_device_name(i) for i in range(2)])
# Only the small reference archive is required. Reuse an extracted upload if present.
names=['dino_student_oof.csv','siglip_student_oof.csv','dino_student_test.csv','siglip_student_test.csv']
B=W/'reference'; B.mkdir(exist_ok=True)
if not all((B/n).is_file() for n in names):
    roots=[x.parent for x in INPUT.rglob(names[0]) if all((x.parent/n).is_file() for n in names)]
    if roots:
        for n in names:shutil.copy2(roots[0]/n,B/n)
    else:
        zips=list(INPUT.rglob('S52_student_reference.zip'));assert zips, 'Upload S52_student_reference.zip via Add Input'
        with zipfile.ZipFile(zips[0]) as z:
            for n in names:
                with z.open(n) as a,(B/n).open('wb') as b:shutil.copyfileobj(a,b)
C=[f'p_{i}' for i in range(10)]
EXPECTED={'dino_student_oof.csv': '5ab4df2136f3472f7d735943df5ddb33e8acf2b7ce052d7900d1d262ebc0315e', 'siglip_student_oof.csv': '9bfb2f22261453e34dd30e0e3af602b258592dd5135fcbb57345148339f79091', 'dino_student_test.csv': 'cb99c69f3c339a6503b85c24bfd4ed24c8b6fda637bf272dacf497ff198a753f', 'siglip_student_test.csv': '3669cb4d85141c527b5ebbb3d07d97325c3d239ebdd2a2eb9d84133113b9918e'}
for n,h in EXPECTED.items():
    with (B/n).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h,n

def read(n,nn):
    x=pd.read_csv(B/n).sort_values('id').reset_index(drop=True);p=x[C].to_numpy();assert len(x)==nn and x.id.is_unique and np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-4),n;return x
D,S=[read(n,3995) for n in names[:2]];DT,ST=[read(n,14736) for n in names[2:]]
assert D[['id','label','fold']].equals(S[['id','label','fold']]);assert set(D.fold)==set(range(5))
assert DT.id.tolist()==ST.id.tolist()==[f'test_{i:05d}' for i in range(14736)]
y=D.label.to_numpy();fold=D.fold.to_numpy();base=.6*D[C].to_numpy()+.4*S[C].to_numpy()
metric=lambda y,p:float(f1_score(y,p.argmax(1),average='weighted',zero_division=0))
assert abs(metric(y,base)-.8692228001230956)<1e-9
print('STUDENT REPLAY PASS',metric(y,base),D.groupby('fold').size().to_dict())
# Detect images already attached, including zipped uploads. No manual competition attachment is required.
DATA=Path('/kaggle/working/data'); DATA.mkdir(exist_ok=True)
roots=[INPUT,DATA]
expected_train=set(D.id+'.png');expected_test=set(DT.id+'.png')

def locate(wanted,kind):
    anchor=sorted(wanted)[0]
    for r in roots:
        for p in r.rglob(anchor):
            if all((p.parent/n).is_file() for n in wanted):return p.parent
    dest=DATA/kind;dest.mkdir(exist_ok=True)
    for r in roots:
        for archive in r.rglob('*.zip'):
            if archive.name=='S52_student_reference.zip':continue
            try:
                with zipfile.ZipFile(archive) as z:
                    entries={}
                    for info in z.infolist():
                        name=Path(info.filename).name
                        if name in wanted:
                            if name in entries:raise RuntimeError(f'Duplicate {name} in {archive}')
                            entries[name]=info
                    for n,info in entries.items():
                        if not (dest/n).is_file():
                            with z.open(info) as a,(dest/n).open('wb') as b:shutil.copyfileobj(a,b)
            except zipfile.BadZipFile:continue
            if all((dest/n).is_file() for n in wanted):return dest
    return None
TRAIN=locate(expected_train,'train');TEST=locate(expected_test,'test')
if TRAIN is None or TEST is None:
    print('Downloading competition data via Kaggle CLI...',flush=True)
    subprocess.run(['kaggle','competitions','download','-c','an2dl2627','-p',str(DATA)],check=True)
    # Extract nested ZIPs only, then locate requested PNG IDs from outer or inner ZIPs.
    seen=set()
    for depth in range(3):
        for archive in list(DATA.rglob('*.zip')):
            if archive in seen:continue
            seen.add(archive)
            with zipfile.ZipFile(archive) as z:
                for i,info in enumerate(z.infolist()):
                    if Path(info.filename).suffix.lower()=='.zip':
                        target=DATA/f'nested_{depth}_{len(seen)}_{i}.zip'
                        if not target.exists():
                            with z.open(info) as a,target.open('wb') as b:shutil.copyfileobj(a,b)
    TRAIN=locate(expected_train,'train');TEST=locate(expected_test,'test')
assert TRAIN is not None and TEST is not None,'Competition images not found after download; check CLI access/rules acceptance'
print('TRAIN',TRAIN,'TEST',TEST)
(W/'paths.json').write_text(json.dumps(dict(train=str(TRAIN),test=str(TEST))))


# %%
# Install exact timm used in earlier successful challenge runs, and RADIO's HF dependencies.
# Run in a fresh worker process so the notebook kernel's existing imports do not matter.
import subprocess,sys
subprocess.run([sys.executable,'-m','pip','install','-q','timm==1.0.31','transformers>=4.57,<5','einops'],check=True)
subprocess.run([sys.executable,'-c',"import timm,transformers; assert timm.is_model('vit_base_patch16_dinov3.lvd1689m'); print(timm.__version__,transformers.__version__)"],check=True)


# %%
(W/'worker.py').write_text("import os, sys, json, gc, random, math, time\nfrom pathlib import Path\nimport numpy as np, pandas as pd, torch, timm\nfrom torch import nn\nfrom torch.nn import functional as F\nfrom torch.utils.data import DataLoader, Dataset, TensorDataset\nfrom torchvision import transforms as T\nfrom PIL import Image\nfrom sklearn.metrics import f1_score\n\nW=Path('/kaggle/working/S52'); B=W/'reference'; C=[f'p_{i}' for i in range(10)]\nconfig=json.loads((W/'paths.json').read_text()); TRAIN=Path(config['train']); TEST=Path(config['test'])\nd=pd.read_csv(B/'dino_student_oof.csv').sort_values('id').reset_index(drop=True)\ns=pd.read_csv(B/'siglip_student_oof.csv').sort_values('id').reset_index(drop=True)\nbase=.6*d[C].to_numpy()+.4*s[C].to_numpy(); y=d.label.to_numpy(); folds=d.fold.to_numpy()\ntest=pd.read_csv(B/'dino_student_test.csv').sort_values('id').reset_index(drop=True)\nst=pd.read_csv(B/'siglip_student_test.csv').sort_values('id').reset_index(drop=True)\nbase_test=.6*test[C].to_numpy()+.4*st[C].to_numpy()\nDEVICE='cuda'; SEED=42; SIZE=256; DIET_EPOCHS=75; FT_EPOCHS=16; WEIGHT=.2\n\ndef seed(k=SEED):\n    random.seed(k); np.random.seed(k); torch.manual_seed(k); torch.cuda.manual_seed_all(k)\n    torch.backends.cudnn.benchmark=False\n\ndef metric(y,p): return float(f1_score(y,p.argmax(1),average='weighted',zero_division=0))\ndef report(ix,p):\n    y0=y[ix]; b=base[ix]; a=(1-WEIGHT)*b+WEIGHT*p\n    good=b.argmax(1)==y0; ok=a.argmax(1)==y0\n    shared=(d[C].to_numpy()[ix].argmax(1)!=y0)&(s[C].to_numpy()[ix].argmax(1)!=y0)\n    return dict(individual=metric(y0,p),baseline=metric(y0,b),blend=metric(y0,a),delta=metric(y0,a)-metric(y0,b),corrected=int((~good&ok).sum()),introduced=int((good&~ok).sum()),shared_corrected=int((shared&ok&~good).sum()))\n\ndef export(path,frame,p):\n    p=np.asarray(p); assert p.shape==(len(frame),10) and np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-4)\n    x=pd.DataFrame(p,columns=C); x.insert(0,'id',frame.id.to_numpy())\n    if 'label' in frame: x.insert(1,'label',frame.label.to_numpy())\n    x.to_csv(path,index=False)\n\ndef save_json(p,x): p.write_text(json.dumps(x,indent=2))\ndef view(x,k):\n    x=x.flip(-1) if k>=4 else x\n    return torch.rot90(x,k%4,(-2,-1)).contiguous()\n\nclass Images(Dataset):\n    def __init__(self,df,root,tf,aug=False,targets=None):\n        self.ids=df.id.tolist(); self.root=root; self.tf=tf; self.aug=aug\n        self.targets=np.asarray(targets if targets is not None else df.label if 'label' in df else np.zeros(len(df)),dtype=np.int64)\n    def __len__(self):return len(self.ids)\n    def __getitem__(self,i):\n        with Image.open(self.root/(self.ids[i]+'.png')) as im:x=self.tf(im.convert('RGB'))\n        if self.aug:x=view(x,random.randrange(8))\n        return x,int(self.targets[i])\n\ndef loader(ds,batch,shuffle=False,k=42):\n    return DataLoader(ds,batch_size=batch,shuffle=shuffle,num_workers=2,pin_memory=True,persistent_workers=True,generator=torch.Generator().manual_seed(k))\n\ndef amp(): return torch.autocast('cuda',dtype=torch.float16)\ndef predict(model,dl,nviews=8):\n    model.eval(); out=[]\n    with torch.inference_mode():\n        for i,(x,_) in enumerate(dl):\n            x=x.cuda(non_blocking=True)\n            with amp():p=torch.stack([model(view(x,k)).float().softmax(1) for k in range(nviews)]).mean(0)\n            out.append(p.cpu().numpy())\n            if i and i%200==0:print('inference',i,len(dl),flush=True)\n    return np.concatenate(out)\n\ndef phase(model,which):\n    model.requires_grad_(which=='full'); model.eval()\n    model.get_classifier().requires_grad_(True);model.get_classifier().train()\n    if which=='last2':\n        model.blocks[-2:].requires_grad_(True); model.blocks[-2:].train()\n        model.norm.requires_grad_(True);model.norm.train()\n    if which=='full':model.train()\n\ndef fit_epoch(model,dl,opt,scaler,which,smoothing,accum):\n    phase(model,which);opt.zero_grad(set_to_none=True); total=0;n=0\n    for i,(x,t) in enumerate(dl):\n        x=x.cuda(non_blocking=True);t=t.cuda(non_blocking=True)\n        with amp():loss=F.cross_entropy(model(x).float(),t,label_smoothing=smoothing)\n        if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')\n        window=min(accum,len(dl)-(i//accum)*accum);scaler.scale(loss/window).backward()\n        if (i+1)%accum==0 or i+1==len(dl):\n            scaler.unscale_(opt); nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.);scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True)\n        total+=loss.item()*len(t);n+=len(t)\n    return total/n\n\ndef vit(n):return timm.create_model('vit_base_patch16_dinov3.lvd1689m',pretrained=True,num_classes=n,img_size=SIZE,drop_rate=.2).cuda()\n\ndef diet_one(f,adapt):\n    name='diet' if adapt else 'control';out=W/name/f'fold_{f}';out.mkdir(parents=True,exist_ok=True)\n    if (out/'complete.json').exists() and (out/'best.pt').exists():return pd.read_csv(out/'val_tta.csv')[C].to_numpy()\n    seed(); tr=d[d.fold!=f].reset_index(drop=True); va=d[d.fold==f].reset_index(drop=True);ix=np.flatnonzero(folds==f)\n    # Draw only from this training split; instance IDs are local, not class labels.\n    sub=tr.sample(n=800,random_state=SEED).reset_index(drop=True)\n    model=vit(len(sub) if adapt else 10)\n    cfg=timm.data.resolve_model_data_config(model); tf=T.Compose([T.Resize((SIZE,SIZE),interpolation=T.InterpolationMode.BICUBIC,antialias=True),T.ToTensor(),T.Normalize(cfg['mean'],cfg['std'])])\n    cp_tf=T.Compose([T.Resize((SIZE,SIZE),interpolation=T.InterpolationMode.BICUBIC,antialias=True),T.RandomApply([T.ColorJitter(.12,.12,.1,.02)],p=.3),T.ToTensor(),T.Normalize(cfg['mean'],cfg['std'])])\n    save_json(out/'config.json',dict(fold=f,seed=SEED,adapt=adapt,model='vit_base_patch16_dinov3.lvd1689m',resolution=SIZE,cp_epochs=DIET_EPOCHS if adapt else 0,cp_subset=len(sub),ft_epochs=FT_EPOCHS,preprocessing=cfg))\n    if adapt:\n        sub[['id']].to_csv(out/'cp_ids.csv',index=False)\n        dl=loader(Images(sub,TRAIN,cp_tf,True,np.arange(len(sub))),16,True)\n        phase(model,'last2'); opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4,weight_decay=.05)\n        scaler=torch.amp.GradScaler('cuda'); warm=max(1,round(.1*DIET_EPOCHS));head_only=max(1,round(.05*DIET_EPOCHS))\n        for ep in range(DIET_EPOCHS):\n            fac=(ep+1)/warm if ep<warm else .5*(1+math.cos(math.pi*(ep-warm)/max(1,DIET_EPOCHS-warm)))\n            for group in opt.param_groups:group['lr']=1e-4*fac\n            loss=fit_epoch(model,dl,opt,scaler,'head' if ep<head_only else 'last2',.1,2)\n            print(name,f,'CP',ep+1,DIET_EPOCHS,round(loss,5),flush=True)\n        del dl,opt,scaler\n    # Identical supervised head initialization, seeds and recipe in both arms.\n    seed(137);model.reset_classifier(10);model.cuda();seed()\n    tl=loader(Images(tr,TRAIN,tf,True),8,True);vl=loader(Images(va,TRAIN,tf),16)\n    best=-1; hist=[]; bad=0\n    for which,epochs in [('head',3),('full',FT_EPOCHS)]:\n        phase(model,which);head=list(model.get_classifier().parameters());headids={id(p) for p in head}\n        groups=[{'params':head,'lr':3e-4}]\n        if which=='full':groups.insert(0,{'params':[p for p in model.parameters() if id(p) not in headids],'lr':1e-5})\n        opt=torch.optim.AdamW(groups,weight_decay=.01);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=1e-7);scaler=torch.amp.GradScaler('cuda')\n        for ep in range(epochs):\n            loss=fit_epoch(model,tl,opt,scaler,which,.05,4);sched.step();p=predict(model,vl,1);score=metric(y[ix],p)\n            hist.append(dict(phase=which,epoch=ep+1,loss=loss,val=score));save_json(out/'history.json',hist)\n            if score>best:\n                best=score;bad=0; torch.save(model.state_dict(),out/'best.tmp');(out/'best.tmp').replace(out/'best.pt')\n            elif which=='full':bad+=1\n            print(name,f,which,ep+1,round(loss,5),round(score,6),flush=True)\n            if which=='full' and ep>=7 and bad>=6:break\n        del opt,sched,scaler\n    model.load_state_dict(torch.load(out/'best.pt',map_location='cpu',weights_only=True),strict=True);p=predict(model,vl)\n    export(out/'val_tta.csv',va,p);res=report(ix,p);save_json(out/'complete.json',res);print(name,f,res,flush=True)\n    del model,tl,vl;gc.collect();torch.cuda.empty_cache();return p\n\ndef full_gate(p):\n    r=report(np.arange(len(d)),p); wins=sum(report(np.flatnonzero(folds==f),p[folds==f])['delta']>=0 for f in range(5))\n    return r,wins,r['delta']>=.001 and wins>=3\n\ndef emit(name,p):\n    export(W/f'{name}_test_tta.csv',test,p);z=(1-WEIGHT)*base_test+WEIGHT*p\n    pd.DataFrame({'id':test.id,'label':z.argmax(1)}).to_csv(W/f'S52_{name}_20_students80.csv',index=False)\n\ndef diet_pilot(f):\n    c=diet_one(f,False);p=diet_one(f,True);ix=np.flatnonzero(folds==f)\n    print('PILOT',f,report(ix,p),'control',report(ix,c),flush=True)\n\ndef diet_infer(f):\n    out=W/'diet'/f'fold_{f}';target=out/'test_tta.csv'\n    if target.exists():\n        q=pd.read_csv(target);assert q.id.tolist()==test.id.tolist() and len(q)==len(test);return\n    m=timm.create_model('vit_base_patch16_dinov3.lvd1689m',pretrained=False,num_classes=10,img_size=SIZE,drop_rate=.2).cuda()\n    m.load_state_dict(torch.load(out/'best.pt',map_location='cpu',weights_only=True),strict=True)\n    cfg=json.loads((out/'config.json').read_text())['preprocessing'];tf=T.Compose([T.Resize((SIZE,SIZE),interpolation=T.InterpolationMode.BICUBIC,antialias=True),T.ToTensor(),T.Normalize(cfg['mean'],cfg['std'])]);dl=loader(Images(test,TEST,tf),8)\n    p=predict(m,dl);export(target,test,p)\n\n# Official RADIO model, frozen, no test fitting. Geometry-aware pooling is a new hypothesis.\nRADIO='nvidia/C-RADIOv4-SO400M'; REV='c0457f5dc26ca145f954cd4fc5bb6114e5705ad8'\ndef radio_model():\n    from transformers import AutoModel, CLIPImageProcessor\n    proc=CLIPImageProcessor.from_pretrained(RADIO,revision=REV)\n    m=AutoModel.from_pretrained(RADIO,revision=REV,trust_remote_code=True).float().cuda().eval().requires_grad_(False)\n    # Respect the published processor; preserve the whole galaxy rather than center cropping.\n    tf=[T.Resize((SIZE,SIZE),interpolation=T.InterpolationMode.BICUBIC,antialias=True),T.ToTensor()]\n    if proc.do_rescale and abs(proc.rescale_factor-1/255)>1e-8:raise RuntimeError('Unexpected RADIO rescale factor')\n    if not proc.do_rescale:raise RuntimeError('Unexpected RADIO preprocessing; inspect processor')\n    if proc.do_normalize:tf.append(T.Normalize(proc.image_mean,proc.image_std))\n    return m,T.Compose(tf),proc\n\ndef radio_features(m,x):\n    with amp():summary,spatial=m(x)\n    summary=summary.float().reshape(len(x),-1);spatial=spatial.float();h=SIZE//16\n    assert spatial.ndim==3 and spatial.shape[1]==h*h,(summary.shape,spatial.shape)\n    z=spatial.reshape(len(x),h,h,-1);c=z[:,h//4:3*h//4,h//4:3*h//4];central=c.mean((1,2));whole=z.mean((1,2));outer=(whole*h*h-central*(h//2)**2)/(h*h-(h//2)**2);std=spatial.std(1,unbiased=False)\n    return torch.cat([summary,central,outer,std],1),summary.shape[1]\n\ndef cache(m,tf,frame,root,key):\n    path=W/f'radio_{key}.npy';meta=W/f'radio_{key}.json'\n    if path.exists() and meta.exists():\n        q=json.loads(meta.read_text());assert q['ids']==frame.id.tolist();return np.load(path,mmap_mode='r'),q['summary_dim']\n    dl=loader(Images(frame,root,tf),8);n=0;arr=None;sd=None\n    with torch.inference_mode():\n        for i,(x,_) in enumerate(dl):\n            x=x.cuda(non_blocking=True);fs=[]\n            for k in range(8):\n                a,sd=radio_features(m,view(x,k));assert torch.isfinite(a).all();fs.append(a.cpu().numpy())\n            v=np.stack(fs,1).astype(np.float16);assert np.isfinite(v).all()\n            if arr is None:arr=np.lib.format.open_memmap(path,mode='w+',dtype='float16',shape=(len(frame),8,v.shape[-1]));print('RADIO CACHE',key,arr.shape,'summary',sd,flush=True)\n            arr[n:n+len(x)]=v;n+=len(x)\n            if i%100==0:print('RADIO',key,n,len(frame),flush=True)\n    assert n==len(frame);arr.flush();del arr;save_json(meta,dict(ids=frame.id.tolist(),summary_dim=sd));return np.load(path,mmap_mode='r'),sd\n\nclass Head(nn.Module):\n    def __init__(self,dim,sd,kind):\n        super().__init__();self.sd=sd;self.kind=kind\n        self.net=nn.Sequential(nn.LayerNorm(sd),nn.Linear(sd,10)) if kind=='linear' else nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,512),nn.GELU(),nn.Dropout(.3),nn.Linear(512,10))\n    def forward(self,x):return self.net(x[...,:self.sd] if self.kind=='linear' else x)\n\ndef head_predict(m,x,chunk=128):\n    m.eval();out=[]\n    with torch.inference_mode():\n        for i in range(0,len(x),chunk):\n            a=torch.from_numpy(np.array(x[i:i+chunk],dtype=np.float32)).cuda();p=m(a).float().softmax(-1).mean(1);out.append(p.cpu().numpy())\n    return np.concatenate(out)\n\ndef radio():\n    m,tf,proc=radio_model()\n    # Processor and tensor contract smoke check before expensive caching.\n    with Image.open(TRAIN/(d.id.iloc[0]+'.png')) as im:\n        im=im.convert('RGB').resize((SIZE,SIZE),Image.Resampling.BICUBIC);v=proc(images=im,return_tensors='pt',do_resize=False,do_center_crop=False).pixel_values\n        assert v.shape==(1,3,SIZE,SIZE) and torch.allclose(v[0],tf(im),atol=1e-5)\n    with torch.inference_mode():a,sd=radio_features(m,v.cuda());print('RADIO SMOKE PASS',a.shape,sd,flush=True)\n    X,sd=cache(m,tf,d,TRAIN,'train');P={}; candidates={}\n    for kind in ['linear','spatial']:\n        p=np.empty((len(d),10));fold_models=[]\n        for f in range(5):\n            seed();tr=np.flatnonzero(folds!=f);va=np.flatnonzero(folds==f)\n            xx=torch.from_numpy(tr.astype(np.int64));yy=torch.from_numpy(y[tr].astype(np.int64));dl=DataLoader(TensorDataset(xx,yy),batch_size=128,shuffle=True,generator=torch.Generator().manual_seed(SEED))\n            h=Head(X.shape[-1],sd,kind).cuda();opt=torch.optim.AdamW(h.parameters(),lr=1e-3,weight_decay=.01);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=35)\n            for ep in range(35):\n                h.train()\n                for a,t in dl:\n                    k=torch.randint(8,(len(a),));a=torch.from_numpy(np.array(X[a.numpy(),k.numpy()],dtype=np.float32)).cuda();t=t.cuda();loss=F.cross_entropy(h(a),t,label_smoothing=.05);opt.zero_grad(set_to_none=True);loss.backward();opt.step()\n                sched.step()\n            p[va]=head_predict(h,X[va]);out=W/f'radio_{kind}_fold{f}.pt';torch.save(h.cpu().state_dict(),out);fold_models.append(out);print('RADIO',kind,f,report(va,p[va]),flush=True);del xx,yy,dl,h,opt,sched;gc.collect()\n        export(W/f'radio_{kind}_oof.csv',d,p);r,wins,gate=full_gate(p);P[kind]=(r,wins,gate);candidates[kind]=fold_models\n    save_json(W/'radio_gate.json',P);print('RADIO GATE',P,flush=True)\n    # Keep validation artifacts; test caching is a separate gated job.\n    del m,X;gc.collect();torch.cuda.empty_cache()\n\ndef radio_infer():\n    P=json.loads((W/'radio_gate.json').read_text());good=[k for k in P if P[k][2]]\n    if not good:print('RADIO STOP',flush=True);return\n    kind=max(good,key=lambda k:P[k][0]['blend']);m,tf,_=radio_model();Xtest,sd=cache(m,tf,test,TEST,'test');del m;gc.collect();torch.cuda.empty_cache();out=[]\n    for path in [W/f'radio_{kind}_fold{f}.pt' for f in range(5)]:\n        h=Head(Xtest.shape[-1],sd,kind).cuda();h.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));out.append(head_predict(h,Xtest));del h\n    emit('RADIO_'+kind,np.mean(out,axis=0))\n\nif __name__=='__main__':\n    assert torch.cuda.is_available() and torch.cuda.device_count()==1\n    print(sys.argv[1],torch.__version__,timm.__version__,torch.cuda.get_device_name(0),flush=True)\n    seed();mode=sys.argv[1]\n    if mode=='diet_pilot':diet_pilot(int(sys.argv[2]))\n    elif mode=='diet_adapt':diet_one(int(sys.argv[2]),True)\n    elif mode=='diet_infer':diet_infer(int(sys.argv[2]))\n    elif mode=='radio':radio()\n    elif mode=='radio_infer':radio_infer()\n    else:raise ValueError(mode)\n")
compile((W/'worker.py').read_text(),'worker.py','exec')
print('WORKER READY')

# %%
from concurrent.futures import ThreadPoolExecutor
from queue import Queue, Empty
# Worker subprocesses are pinned to one physical GPU; queue dispatch reuses idle GPUs.
def run_jobs(jobs):
    q=Queue();[q.put(tuple(j)) for j in jobs]
    def gpu(g):
        results=[]
        while True:
            try:j=q.get_nowait()
            except Empty:return results
            tag='_'.join(map(str,j)); log=W/f'{tag}.log';env={**os.environ,'CUDA_VISIBLE_DEVICES':str(g),'PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','TOKENIZERS_PARALLELISM':'false'}
            print('START',tag,'GPU',g,flush=True)
            with log.open('w') as f:
                proc=subprocess.Popen([sys.executable,'-u',str(W/'worker.py'),*map(str,j)],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
                for line in proc.stdout:
                    f.write(line);f.flush();print(f'[{g}:{tag}] {line.rstrip()}',flush=True)
                rc=proc.wait()
            results.append(dict(job=tag,gpu=g,returncode=rc));print('END',tag,rc,flush=True);q.task_done()
    with ThreadPoolExecutor(max_workers=2) as ex:
        fs=[ex.submit(gpu,g) for g in range(2)];return [x for f in fs for x in f.result()]

def val(family,f):
    x=pd.read_csv(W/family/f'fold_{f}'/'val_tta.csv').sort_values('id').reset_index(drop=True);v=D[D.fold==f].reset_index(drop=True);assert x[['id','label']].equals(v[['id','label']]);return x[C].to_numpy()
def report(ix,p):
    b=base[ix];a=.8*b+.2*p;yy=y[ix];old=b.argmax(1)==yy;new=a.argmax(1)==yy
    shared=(D[C].to_numpy()[ix].argmax(1)!=yy)&(S[C].to_numpy()[ix].argmax(1)!=yy)
    return dict(individual=metric(yy,p),baseline=metric(yy,b),blend=metric(yy,a),delta=metric(yy,a)-metric(yy,b),corrected=int((~old&new).sum()),introduced=int((old&~new).sum()),shared_corrected=int((shared&new&~old).sum()))

def savej(n,v):(W/n).write_text(json.dumps(v,indent=2))
results=run_jobs([('diet_pilot',2),('radio',),('diet_pilot',0)])
savej('jobs_pilot.json',results)


# %%
# Confirm only the method with evidence; no test inference before full CV passes.
jobs=[];diet_go=False
if all((W/k/f'fold_{f}'/'complete.json').exists() for k in ['control','diet'] for f in [2,0]):
    ix=np.concatenate([np.flatnonzero(fold==f) for f in [2,0]])
    p=np.concatenate([val('diet',f) for f in [2,0]]);c=np.concatenate([val('control',f) for f in [2,0]])
    r=report(ix,p);control=report(ix,c);diet_go=r['individual']-control['individual']>=.002 and r['delta']>=.001
    savej('diet_pilot.json',dict(adapt=r,control=control,go=diet_go));print('DIET PILOT',r,control,'GO',diet_go)
    if diet_go:jobs.extend([('diet_adapt',f) for f in [1,3,4]])
if (W/'radio_gate.json').exists():
    radio=json.loads((W/'radio_gate.json').read_text());print('RADIO GATE',radio)
    if any(v[2] for v in radio.values()):jobs.append(('radio_infer',))
if jobs:results+=run_jobs(jobs)
savej('jobs_all.json',results)


# %%
if diet_go and all((W/'diet'/f'fold_{f}'/'complete.json').exists() for f in range(5)):
    p=np.empty_like(base)
    for f in range(5):p[fold==f]=val('diet',f)
    x=D[['id','label','fold']].copy();x[C]=p;x.to_csv(W/'diet_oof.csv',index=False)
    r=report(np.arange(len(D)),p);wins=sum(report(np.flatnonzero(fold==f),p[fold==f])['delta']>=0 for f in range(5));go=r['delta']>=.001 and wins>=3
    savej('diet_gate.json',dict(report=r,wins=wins,go=go));print('DIET FULL GATE',r,wins,go)
    if go:
        results+=run_jobs([('diet_infer',f) for f in range(5)])
        ps=[]
        for f in range(5):
            path=W/'diet'/f'fold_{f}'/'test_tta.csv'
            if not path.exists():break
            t=pd.read_csv(path);assert t.id.tolist()==DT.id.tolist();a=t[C].to_numpy();assert np.isfinite(a).all() and (a>=0).all() and np.allclose(a.sum(1),1,atol=1e-4);ps.append(a)
        if len(ps)==5:
            p=np.mean(ps,axis=0);x=DT[['id']].copy();x[C]=p;x.to_csv(W/'DIET_test_tta.csv',index=False)
            q=.8*(.6*DT[C].to_numpy()+.4*ST[C].to_numpy())+.2*p
            pd.DataFrame({'id':DT.id,'label':q.argmax(1)}).to_csv(W/'S52_DIET_20_students80.csv',index=False)
savej('jobs_all.json',results)
# Export compact results, excluding reference CSVs, large feature caches and weights.
archive=W.parent/'S52_results.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for p in W.rglob('*'):
        if p.is_file() and p.suffix in {'.csv','.json','.log'} and 'reference' not in p.relative_to(W).parts:
            z.write(p,p.relative_to(W))
print('RESULTS:',archive,archive.stat().st_size,'bytes')
print('SUBMISSIONS:',[p.name for p in W.glob('S52_*.csv')])

