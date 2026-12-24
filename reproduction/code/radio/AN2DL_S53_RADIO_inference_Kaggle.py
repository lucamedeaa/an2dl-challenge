# Historical Kaggle source template; not an executed evaluation notebook.

# %% [markdown]
# # S53 — RADIO Spatial inference only
# Attach S52_student_reference.zip and the completed S52R **notebook output**. Internet ON, GPU T4 (one or two). No training. Fixed 90/10 blend; no label shift. Only submit after confirming model license and course eligibility.

# %%
import os, sys, json, zipfile, shutil, hashlib, subprocess, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import f1_score
INPUT=Path('/kaggle/input'); W=Path('/kaggle/working/S53'); W.mkdir(parents=True,exist_ok=True)
assert torch.cuda.device_count()>=1, 'Select GPU accelerator'
print('GPUS:',[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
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


# %%
# Attach the saved S52R notebook output (not merely S52R_results.zip).
# Fail before GPU inference if the actual trained heads are missing.
files=[f'radio_spatial_fold{f}.pt' for f in range(5)]+['radio_spatial_oof.csv']
roots=[p.parent for p in INPUT.rglob(files[0]) if all((p.parent/n).is_file() for n in files)]
assert roots, 'Add Input -> Notebook Output -> completed S52R run, with the five radio_spatial_fold*.pt files and radio_spatial_oof.csv'
root=roots[0]
for n in files:shutil.copy2(root/n,W/n)
assert hashlib.sha256((W/'radio_spatial_oof.csv').read_bytes()).hexdigest()=='e7cfa65a2b22794305659e1c05edf40258571e1f50072b9688d7f123495ba3b9','Wrong S52R output version'
R=pd.read_csv(W/'radio_spatial_oof.csv').sort_values('id').reset_index(drop=True)
assert R[['id','label']].equals(D[['id','label']]);r=R[C].to_numpy()
assert np.isfinite(r).all() and (r>=0).all() and np.allclose(r.sum(1),1,atol=1e-4)
score=metric(y,.9*base+.1*r);assert abs(score-.870445)<1e-6,score
cache=root/'radio_train.npy'
(W/'source.json').write_text(json.dumps(dict(cache=str(cache) if cache.is_file() and cache.with_suffix('.json').is_file() else None)))
print('HEADS AND OOF PASS',score,root,flush=True)


# %%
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
# Install the missing open_clip module via its actual PyPI distribution.
import subprocess,sys
subprocess.run([sys.executable,'-m','pip','install','-q','timm==1.0.31','transformers>=4.57,<5','einops','open_clip_torch<4'],check=True)
subprocess.run([sys.executable,'-c',"import open_clip,timm,transformers; print('DEPENDENCIES PASS',timm.__version__,transformers.__version__)"],check=True)


# %%
(W/'worker.py').write_text("import os, sys, json, gc, random, math, time\nfrom pathlib import Path\nimport numpy as np, pandas as pd, torch, timm\nfrom torch import nn\nfrom torch.nn import functional as F\nfrom torch.utils.data import DataLoader, Dataset, TensorDataset\nfrom torchvision import transforms as T\nfrom PIL import Image\nfrom sklearn.metrics import f1_score\n\nW=Path('/kaggle/working/S53'); B=W/'reference'; C=[f'p_{i}' for i in range(10)]\nconfig=json.loads((W/'paths.json').read_text()); TRAIN=Path(config['train']); TEST=Path(config['test'])\nd=pd.read_csv(B/'dino_student_oof.csv').sort_values('id').reset_index(drop=True)\ns=pd.read_csv(B/'siglip_student_oof.csv').sort_values('id').reset_index(drop=True)\nbase=.6*d[C].to_numpy()+.4*s[C].to_numpy(); y=d.label.to_numpy(); folds=d.fold.to_numpy()\ntest=pd.read_csv(B/'dino_student_test.csv').sort_values('id').reset_index(drop=True)\nst=pd.read_csv(B/'siglip_student_test.csv').sort_values('id').reset_index(drop=True)\nbase_test=.6*test[C].to_numpy()+.4*st[C].to_numpy()\nDEVICE='cuda'; SEED=42; SIZE=256; DIET_EPOCHS=75; FT_EPOCHS=16; WEIGHT=.2\n\ndef seed(k=SEED):\n    random.seed(k); np.random.seed(k); torch.manual_seed(k); torch.cuda.manual_seed_all(k)\n    torch.backends.cudnn.benchmark=False\n\ndef metric(y,p): return float(f1_score(y,p.argmax(1),average='weighted',zero_division=0))\ndef report(ix,p):\n    y0=y[ix]; b=base[ix]; a=(1-WEIGHT)*b+WEIGHT*p\n    good=b.argmax(1)==y0; ok=a.argmax(1)==y0\n    shared=(d[C].to_numpy()[ix].argmax(1)!=y0)&(s[C].to_numpy()[ix].argmax(1)!=y0)\n    return dict(individual=metric(y0,p),baseline=metric(y0,b),blend=metric(y0,a),delta=metric(y0,a)-metric(y0,b),corrected=int((~good&ok).sum()),introduced=int((good&~ok).sum()),shared_corrected=int((shared&ok&~good).sum()))\n\ndef export(path,frame,p):\n    p=np.asarray(p); assert p.shape==(len(frame),10) and np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-4)\n    x=pd.DataFrame(p,columns=C); x.insert(0,'id',frame.id.to_numpy())\n    if 'label' in frame: x.insert(1,'label',frame.label.to_numpy())\n    x.to_csv(path,index=False)\n\ndef save_json(p,x): p.write_text(json.dumps(x,indent=2))\ndef view(x,k):\n    x=x.flip(-1) if k>=4 else x\n    return torch.rot90(x,k%4,(-2,-1)).contiguous()\n\nclass Images(Dataset):\n    def __init__(self,df,root,tf,aug=False,targets=None):\n        self.ids=df.id.tolist(); self.root=root; self.tf=tf; self.aug=aug\n        self.targets=np.asarray(targets if targets is not None else df.label if 'label' in df else np.zeros(len(df)),dtype=np.int64)\n    def __len__(self):return len(self.ids)\n    def __getitem__(self,i):\n        with Image.open(self.root/(self.ids[i]+'.png')) as im:x=self.tf(im.convert('RGB'))\n        if self.aug:x=view(x,random.randrange(8))\n        return x,int(self.targets[i])\n\ndef loader(ds,batch,shuffle=False,k=42):\n    return DataLoader(ds,batch_size=batch,shuffle=shuffle,num_workers=2,pin_memory=True,persistent_workers=True,generator=torch.Generator().manual_seed(k))\n\ndef amp(): return torch.autocast('cuda',dtype=torch.float16)\ndef predict(model,dl,nviews=8):\n    model.eval(); out=[]\n    with torch.inference_mode():\n        for i,(x,_) in enumerate(dl):\n            x=x.cuda(non_blocking=True)\n            with amp():p=torch.stack([model(view(x,k)).float().softmax(1) for k in range(nviews)]).mean(0)\n            out.append(p.cpu().numpy())\n            if i and i%200==0:print('inference',i,len(dl),flush=True)\n    return np.concatenate(out)\n\n# Official RADIO model, frozen, no test fitting. Geometry-aware pooling is a new hypothesis.\nRADIO='nvidia/C-RADIOv4-SO400M'; REV='c0457f5dc26ca145f954cd4fc5bb6114e5705ad8'\ndef radio_model():\n    from transformers import AutoModel, CLIPImageProcessor\n    proc=CLIPImageProcessor.from_pretrained(RADIO,revision=REV)\n    m=AutoModel.from_pretrained(RADIO,revision=REV,trust_remote_code=True).float().cuda().eval().requires_grad_(False)\n    # Respect the published processor; preserve the whole galaxy rather than center cropping.\n    tf=[T.Resize((SIZE,SIZE),interpolation=T.InterpolationMode.BICUBIC,antialias=True),T.ToTensor()]\n    if proc.do_rescale and abs(proc.rescale_factor-1/255)>1e-8:raise RuntimeError('Unexpected RADIO rescale factor')\n    if not proc.do_rescale:raise RuntimeError('Unexpected RADIO preprocessing; inspect processor')\n    if proc.do_normalize:tf.append(T.Normalize(proc.image_mean,proc.image_std))\n    return m,T.Compose(tf),proc\n\ndef radio_features(m,x):\n    with amp():summary,spatial=m(x)\n    summary=summary.float().reshape(len(x),-1);spatial=spatial.float();h=SIZE//16\n    assert spatial.ndim==3 and spatial.shape[1]==h*h,(summary.shape,spatial.shape)\n    z=spatial.reshape(len(x),h,h,-1);c=z[:,h//4:3*h//4,h//4:3*h//4];central=c.mean((1,2));whole=z.mean((1,2));outer=(whole*h*h-central*(h//2)**2)/(h*h-(h//2)**2);std=spatial.std(1,unbiased=False)\n    return torch.cat([summary,central,outer,std],1),summary.shape[1]\n\ndef cache(m,tf,frame,root,key):\n    path=W/f'radio_{key}.npy';meta=W/f'radio_{key}.json'\n    if path.exists() and meta.exists():\n        q=json.loads(meta.read_text());assert q['ids']==frame.id.tolist();return np.load(path,mmap_mode='r'),q['summary_dim']\n    dl=loader(Images(frame,root,tf),8);n=0;arr=None;sd=None\n    with torch.inference_mode():\n        for i,(x,_) in enumerate(dl):\n            x=x.cuda(non_blocking=True);fs=[]\n            for k in range(8):\n                a,sd=radio_features(m,view(x,k));assert torch.isfinite(a).all();fs.append(a.cpu().numpy())\n            v=np.stack(fs,1).astype(np.float16);assert np.isfinite(v).all()\n            if arr is None:arr=np.lib.format.open_memmap(path,mode='w+',dtype='float16',shape=(len(frame),8,v.shape[-1]));print('RADIO CACHE',key,arr.shape,'summary',sd,flush=True)\n            arr[n:n+len(x)]=v;n+=len(x)\n            if i%100==0:print('RADIO',key,n,len(frame),flush=True)\n    assert n==len(frame);arr.flush();del arr;save_json(meta,dict(ids=frame.id.tolist(),summary_dim=sd));return np.load(path,mmap_mode='r'),sd\n\nclass Head(nn.Module):\n    def __init__(self,dim,sd,kind):\n        super().__init__();self.sd=sd;self.kind=kind\n        self.net=nn.Sequential(nn.LayerNorm(sd),nn.Linear(sd,10)) if kind=='linear' else nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,512),nn.GELU(),nn.Dropout(.3),nn.Linear(512,10))\n    def forward(self,x):return self.net(x[...,:self.sd] if self.kind=='linear' else x)\n\ndef head_predict(m,x,chunk=128):\n    m.eval();out=[]\n    with torch.inference_mode():\n        for i in range(0,len(x),chunk):\n            a=torch.from_numpy(np.array(x[i:i+chunk],dtype=np.float32)).cuda();p=m(a).float().softmax(-1).mean(1);out.append(p.cpu().numpy())\n    return np.concatenate(out)\n\n\n\ndef load_heads(dim,sd):\n    hs=[]\n    for f in range(5):\n        h=Head(dim,sd,'spatial').cuda().eval()\n        h.load_state_dict(torch.load(W/f'radio_spatial_fold{f}.pt',map_location='cpu',weights_only=True),strict=True)\n        hs.append(h)\n    return hs\n\ndef check_replay(m,tf,heads):\n    old=pd.read_csv(W/'radio_spatial_oof.csv').sort_values('id').reset_index(drop=True)\n    assert old[['id','label']].equals(d[['id','label']])\n    target=old[C].to_numpy();parts=[];ixs=[]\n    src=json.loads((W/'source.json').read_text());p=Path(src['cache']) if src['cache'] else None\n    if p is not None and p.is_file():\n        meta=json.loads(p.with_suffix('.json').read_text());assert meta['ids']==d.id.tolist() and meta['summary_dim']==2304\n        X=np.load(p,mmap_mode='r');assert X.shape==(3995,8,5760)\n        for f,h in enumerate(heads):\n            ix=np.flatnonzero(folds==f);parts.append(head_predict(h,X[ix]));ixs.extend(ix.tolist())\n    else:\n        # Fresh extraction from 24 deterministic examples per fold, independent of label.\n        for f,h in enumerate(heads):\n            ix=np.random.default_rng(42+f).choice(np.flatnonzero(folds==f),24,replace=False); ix.sort()\n            out=[]\n            with torch.inference_mode():\n                for x,_ in loader(Images(d.iloc[ix],TRAIN,tf),8):\n                    x=x.cuda(non_blocking=True)\n                    z=torch.stack([radio_features(m,view(x,k))[0].half().float() for k in range(8)],dim=1)\n                    out.append(h(z).float().softmax(-1).mean(1).cpu().numpy())\n            parts.append(np.concatenate(out));ixs.extend(ix.tolist())\n    p=np.concatenate(parts);q=target[ixs];mae=float(np.abs(p-q).mean());agree=float((p.argmax(1)==q.argmax(1)).mean())\n    print('RADIO OOF REPLAY',len(p),mae,agree,flush=True)\n    assert mae<=.002 and agree>=.98, 'Replay failed: do not generate submission'\n    save_json(W/'replay.json',dict(n=len(p),mae=mae,agreement=agree))\n\ndef infer(shard,total):\n    seed();m,tf,proc=radio_model()\n    with Image.open(TRAIN/(d.id.iloc[0]+'.png')) as im:\n        im=im.convert('RGB').resize((SIZE,SIZE),Image.Resampling.BICUBIC);v=proc(images=im,return_tensors='pt',do_resize=False,do_center_crop=False).pixel_values\n        assert v.shape==(1,3,SIZE,SIZE) and torch.allclose(v[0],tf(im),atol=1e-5)\n    with torch.inference_mode():a,sd=radio_features(m,v.cuda());assert (a.shape[-1],sd)==(5760,2304)\n    hs=load_heads(5760,2304)\n    if shard==0:check_replay(m,tf,hs)\n    ix=np.array_split(np.arange(len(test)),total)[shard];frame=test.iloc[ix].reset_index(drop=True)\n    # Each batch is processed once by the frozen encoder, then by all 5 saved heads.\n    # Match original float16 feature cache round-trip and D4 probability averaging.\n    out=[];done=0\n    with torch.inference_mode():\n        for x,_ in loader(Images(frame,TEST,tf),8):\n            x=x.cuda(non_blocking=True)\n            z=torch.stack([radio_features(m,view(x,k))[0].half().float() for k in range(8)],dim=1)\n            p=torch.stack([h(z).float().softmax(-1).mean(1) for h in hs]).mean(0)\n            assert torch.isfinite(p).all();out.append(p.cpu().numpy());done+=len(x)\n            if done%400==0 or done==len(frame):print('RADIO TEST',shard,done,len(frame),flush=True)\n    assert done==len(frame);export(W/f'radio_test_part{shard}.csv',frame,np.concatenate(out))\n\nif __name__=='__main__':\n    assert torch.cuda.is_available() and torch.cuda.device_count()==1\n    infer(int(sys.argv[1]),int(sys.argv[2]))\n")
print('WORKER READY')

# %%
from concurrent.futures import ThreadPoolExecutor
N=min(2,torch.cuda.device_count())
def job(i):
    env={**os.environ,'CUDA_VISIBLE_DEVICES':str(i),'PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','TOKENIZERS_PARALLELISM':'false'}
    with (W/f'infer_{i}.log').open('w') as log:
        proc=subprocess.Popen([sys.executable,'-u',str(W/'worker.py'),str(i),str(N)],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        for line in proc.stdout:
            log.write(line);log.flush();print(f'[GPU {i}] {line.rstrip()}',flush=True)
        assert proc.wait()==0,f'GPU {i} failed; see log'
with ThreadPoolExecutor(max_workers=N) as pool:list(pool.map(job,range(N)))


# %%
assert (W/'replay.json').is_file()
r=pd.concat([pd.read_csv(W/f'radio_test_part{i}.csv') for i in range(N)],ignore_index=True).sort_values('id').reset_index(drop=True)
assert r.id.equals(DT.id) and r.id.is_unique and len(r)==14736
p=r[C].to_numpy();assert np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-4)
b=.6*DT[C].to_numpy()+.4*ST[C].to_numpy();q=.9*b+.1*p
r.to_csv(W/'radio_spatial_test_tta.csv',index=False)
pd.DataFrame({'id':DT.id,'label':q.argmax(1)}).to_csv(W.parent/'S53_students90_RADIOspatial10.csv',index=False)
print('S53 READY',len(q),'changed labels',int((q.argmax(1)!=b.argmax(1)).sum()))
with zipfile.ZipFile(W.parent/'S53_results.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
    for name in ['radio_spatial_oof.csv','radio_spatial_test_tta.csv','replay.json']+[f'infer_{i}.log' for i in range(N)]:z.write(W/name,name)
    z.write(W.parent/'S53_students90_RADIOspatial10.csv','S53_students90_RADIOspatial10.csv')

