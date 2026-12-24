import argparse
import hashlib
import io
import json
import math
import shutil
import zipfile
from pathlib import Path, PurePosixPath
from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEED = 42
CLASSES = ['Spaghetti alla rinfusa', 'Gemelli', 'Gnocchi', 'Ravioli', 'Penne',
           'Fusilli con la sbarra', 'Fusilli stretti', 'Riccioli', 'Linguine', 'Lasagna']

class Dataset:
    """Read from a directory or Kaggle ZIP, without extracting the archive."""
    def __init__(self, source):
        self.source = Path(source)
        self.archive = None
        if self.source.is_dir():
            self.root = self.source
            self.names = [str(p.relative_to(self.root).as_posix()) for folder in ('train','test')
                          for p in (self.root/folder).glob('*') if p.is_file()]
        else:
            self.archive = zipfile.ZipFile(self.source)
            names = self.archive.namelist()
            roots = [str(PurePosixPath(n).parent) for n in names if PurePosixPath(n).name == 'train.csv' and not n.startswith('__MACOSX/')]
            roots = [r for r in roots if ('' if r == '.' else r+'/')+'sample_submission.csv' in names]
            if len(roots) != 1:
                self.archive.close()
                raise ValueError('Expected exactly one dataset root in ZIP')
            self.prefix = '' if roots[0] == '.' else roots[0]+'/'
            self.names = [n[len(self.prefix):] for n in names if n.startswith(self.prefix)]
    def read(self, name):
        return self.archive.read(self.prefix+name) if self.archive else (self.root/name).read_bytes()
    def image(self, split, ident):
        with Image.open(io.BytesIO(self.read(f'{split}/{ident}.png'))) as im:
            mode, size = im.mode, im.size
            im.load()
            return np.asarray(im.convert('RGB')), mode, size
    def close(self):
        if self.archive: self.archive.close()

def locate(path):
    if path.is_file(): return path
    dirs = [path] + sorted(p for p in path.iterdir() if p.is_dir() and not p.name.startswith('.'))
    matches = [p for p in dirs if (p/'train.csv').is_file() and (p/'sample_submission.csv').is_file() and (p/'train').is_dir() and (p/'test').is_dir()]
    if len(matches) == 1: return matches[0]
    if len(matches) > 1: raise RuntimeError(f'Multiple dataset directories: {matches}; pass --source explicitly')
    matches = []
    for p in sorted(path.glob('*.zip')):
        try:
            with zipfile.ZipFile(p) as z:
                names = z.namelist()
                if any(PurePosixPath(n).name=='train.csv' for n in names) and any(PurePosixPath(n).name=='sample_submission.csv' for n in names): matches.append(p)
        except (zipfile.BadZipFile, OSError): pass
    if len(matches) == 1: return matches[0]
    raise RuntimeError(f'Found {len(matches)} matching ZIPs in {path}: {matches}. Pass --source /path/to/dataset.zip or extracted folder.')

def load_tables(ds):
    train = pd.read_csv(io.BytesIO(ds.read('train.csv')), dtype={'id':str})
    test = pd.read_csv(io.BytesIO(ds.read('sample_submission.csv')), dtype={'id':str})
    for split, df in [('train',train),('test',test)]:
        if 'id' not in df or df.id.isna().any() or df.id.duplicated().any(): raise ValueError(f'Invalid or duplicate IDs: {split}')
        if not df.id.str.fullmatch(r'[A-Za-z0-9_-]+').all(): raise ValueError(f'Unexpected ID format: {split}')
    if 'label' not in train or not train.label.isin(range(10)).all(): raise ValueError('Invalid training labels')
    train['label'] = train.label.astype(int)
    train['split']='train'; test['split']='test'; test['label']=np.nan # submission placeholder is NOT ground truth
    return pd.concat([train[['id','label','split']],test[['id','label','split']]],ignore_index=True)

# Pixel statistics in [0,1]; luminance proxy is channel average, not physical photometry.
def features(a):
    x = a.astype(np.float32)/255
    gray = x.mean(axis=2)
    h,w = gray.shape
    center = gray[h//4: max(h//4+1,3*h//4),w//4:max(w//4+1,3*w//4)]
    b = max(1,min(h,w)//8)
    border = np.concatenate([gray[:b].ravel(),gray[-b:].ravel(),gray[b:-b,:b].ravel(),gray[b:-b,-b:].ravel()])
    # Average absolute adjacent-pixel differences and channel imbalance are simple artifact indicators.
    dx = float(np.abs(np.diff(gray,axis=1)).mean()) if w>1 else 0.
    dy = float(np.abs(np.diff(gray,axis=0)).mean()) if h>1 else 0.
    q = np.quantile(gray,[.01,.5,.95,.99])
    f = dict(brightness=float(gray.mean()),contrast=float(gray.std()),p01=q[0],p50=q[1],p95=q[2],p99=q[3],
             dark_fraction=float((gray<.02).mean()),bright_fraction=float((gray>.98).mean()),
             zero_channel_fraction=float((a==0).mean()),max_channel_fraction=float((a==255).mean()),
             color_spread=float((x.max(2)-x.min(2)).mean()),center_mean=float(center.mean()),border_mean=float(border.mean()),
             center_border_gap=float(center.mean()-border.mean()),edge_x=dx,edge_y=dy,
             edge_mean=(dx+dy)/2,edge_anisotropy=abs(dx-dy)/(dx+dy+1e-8))
    for i,c in enumerate('rgb'):
        f[f'{c}_mean']=float(x[:,:,i].mean()); f[f'{c}_std']=float(x[:,:,i].std())
    return f, np.bincount(a.reshape(-1),minlength=256), np.stack([np.bincount(a[:,:,i].ravel(),minlength=256) for i in range(3)])

def sheet(ds, rows, dest, cols=6, thumb=144):
    if not len(rows): return
    cell_w=thumb+12; cell_h=thumb+35
    canvas=Image.new('RGB',(cols*cell_w,math.ceil(len(rows)/cols)*cell_h),'white'); draw=ImageDraw.Draw(canvas)
    for i,row in enumerate(rows.itertuples(index=False)):
        xx=(i%cols)*cell_w+6; yy=(i//cols)*cell_h+4
        try:
            a,_,_=ds.image(row.split,row.id)
            im=Image.fromarray(a); im.thumbnail((thumb,thumb),Image.Resampling.LANCZOS)
            canvas.paste(im,(xx+(thumb-im.width)//2,yy+(thumb-im.height)//2))
        except Exception: draw.text((xx,yy+55),'READ ERROR',fill='red')
        label='' if pd.isna(row.label) else f' | y={int(row.label)}'
        draw.text((xx,yy+thumb+3),row.id+label,fill='black')
        if hasattr(row,'reason'): draw.text((xx,yy+thumb+16),str(row.reason)[:26],fill='black')
    canvas.save(dest,quality=88)

def savefig(fig,path):
    fig.tight_layout(); fig.savefig(path,dpi=125); plt.close(fig)

def run(source,out):
    out.mkdir(parents=True,exist_ok=False); plots=out/'plots'; plots.mkdir(); samples=out/'samples'; samples.mkdir()
    ds=Dataset(source)
    try:
        table=load_tables(ds)
        expected={f'{r.split}/{r.id}.png' for r in table.itertuples()}
        actual=[n for n in ds.names if n.lower().endswith('.png') and n.startswith(('train/','test/'))]
        missing=sorted(expected-set(actual)); extra=sorted(set(actual)-expected)
        entries_duplicate=sorted(n for n,c in Counter(actual).items() if c>1)
        rows=[]; hist={s:np.zeros((3,256),dtype=np.int64) for s in ('train','test')}; classhist=np.zeros((10,3,256),dtype=np.int64)
        for i,row in enumerate(table.itertuples(index=False),1):
            item={'id':row.id,'split':row.split,'label':row.label,'status':'ok'}
            try:
                a,mode,size=ds.image(row.split,row.id)
                item.update(mode=mode,width=size[0],height=size[1],pixel_sha256=hashlib.sha256(str(a.shape).encode()+a.tobytes()).hexdigest())
                f,_,rgb=features(a); item.update(f); hist[row.split]+=rgb
                if row.split=='train': classhist[int(row.label)]+=rgb
                if mode!='RGB' or size!=(256,256): item['status']='unexpected_format'
            except Exception as e: item.update(status='read_error',error=f'{type(e).__name__}: {e}')
            rows.append(item)
            if i%1000==0 or i==len(table): print(f'Analyzed {i}/{len(table)} images',flush=True)
        df=pd.DataFrame(rows); df.to_csv(out/'image_statistics.csv',index=False)
        good=df[df.status=='ok'].copy(); train=good[good.split=='train']; test=good[good.split=='test']
        if not len(train) or not len(test): raise RuntimeError('No valid images in train or test; inspect image_statistics.csv')
        counts=table[table.split=='train'].label.astype(int).value_counts().reindex(range(10),fill_value=0)
        pd.DataFrame({'label':range(10),'class_name':CLASSES,'count':counts.values,'fraction':counts.values/counts.sum()}).to_csv(out/'class_distribution.csv',index=False)
        fig,ax=plt.subplots(figsize=(9,4)); ax.bar(range(10),counts); ax.set(xticks=range(10),xlabel='Class',ylabel='Training images',title='Training class distribution'); ax.bar_label(ax.containers[0]); savefig(fig,plots/'class_distribution.png')
        metrics=['brightness','contrast','color_spread','dark_fraction','bright_fraction','zero_channel_fraction','max_channel_fraction','center_border_gap','edge_mean','edge_anisotropy','r_mean','g_mean','b_mean','border_mean']
        summary=good.groupby('split')[metrics].agg(['mean','std','min','median','max']); summary.to_csv(out/'split_summary.csv')
        train.groupby('label')[metrics].agg(['mean','std','median']).to_csv(out/'class_summary.csv')
        quant=good.groupby('split')[metrics].quantile([.01,.05,.25,.5,.75,.95,.99]); quant.to_csv(out/'split_quantiles.csv')
        fig,axes=plt.subplots(4,4,figsize=(15,10));
        for ax,m in zip(axes.flat,metrics):
            lo,hi=good[m].min(),good[m].max(); bins=np.linspace(lo,hi if hi>lo else lo+1e-6,51)
            for s,g in [('train',train),('test',test)]: ax.hist(g[m],bins=bins,weights=np.ones(len(g))/len(g),histtype='step',label=s)
            ax.set_title(m); ax.legend(fontsize=7)
        for ax in list(axes.flat)[len(metrics):]: ax.axis('off')
        savefig(fig,plots/'train_test_distributions.png')
        fig,axes=plt.subplots(2,3,figsize=(13,7));
        for ax,m in zip(axes.flat,metrics[:6]):
            data=[train.loc[train.label==c,m].to_numpy() for c in range(10)]; ax.boxplot(data,showfliers=False); ax.set_xticks(range(1,11),range(10)); ax.set_title(m)
        savefig(fig,plots/'per_class_distributions.png')
        fig,axes=plt.subplots(1,3,figsize=(13,4));
        for i,ax in enumerate(axes):
            for s in hist:
                h=hist[s][i]; ax.plot(np.arange(256),h/max(1,h.sum()),label=s)
            ax.set(title='RGB'[i]+' channel',xlabel='Pixel value',ylabel='Fraction'); ax.legend()
        savefig(fig,plots/'rgb_histograms.png')
        np.savez_compressed(out/'rgb_histograms.npz',train=hist['train'],test=hist['test'],train_by_class=classhist)
        # File-order diagnostics can reveal collection batches, not ground truth or predictive features.
        fig,axes=plt.subplots(2,3,figsize=(13,6));
        for ax,m in zip(axes.flat,['brightness','contrast','color_spread','edge_mean','border_mean','dark_fraction']):
            for s,g in [('train',train),('test',test)]:
                v=g.sort_values('id')[m].reset_index(drop=True); bins=np.minimum(np.arange(len(v))*40//len(v),39); ax.plot(v.groupby(bins).median(),label=s)
            ax.set(title=m,xlabel='File-order bin (40 per split)'); ax.legend(fontsize=7)
        savefig(fig,plots/'file_order_diagnostics.png')
        for c in range(10):
            g=train[train.label==c]; sheet(ds,g.sample(min(48,len(g)),random_state=SEED+c),samples/f'train_class_{c}.jpg')
        for j in range(3):
            sheet(ds,test.sample(min(96,len(test)),random_state=SEED+j),samples/f'test_random_{j+1}.jpg',cols=8)
        # Exact decoded RGB duplicates; no near-duplicate or label-noise claims.
        dup=good[good.pixel_sha256.duplicated(keep=False)].sort_values(['pixel_sha256','split','id']).copy()
        if len(dup):
            gg=dup.groupby('pixel_sha256'); dup['group_size']=gg.id.transform('size'); dup['cross_split']=gg.split.transform('nunique')>1; dup['conflicting_train_labels']=gg.label.transform('nunique')>1
            sheet(ds,dup.head(96),samples/'exact_duplicates.jpg',cols=8)
        dup.to_csv(out/'exact_duplicates.csv',index=False)
        # Extreme values sampled in each split; these are candidates, not corruption labels.
        candidates=[]
        for s,g in [('train',train),('test',test)]:
            for m in metrics:
                low=g.nsmallest(12,m); high=g.nlargest(12,m)
                for side,part in [('low',low),('high',high)]:
                    q=part.copy(); q['reason']=f'{m}:{side}'; candidates.append(q)
                both=pd.concat([low.assign(reason='low '+m),high.assign(reason='high '+m)])
                sheet(ds,both,samples/f'{s}_extreme_{m}.jpg',cols=6)
        pd.concat(candidates,ignore_index=True).to_csv(out/'extreme_candidates.csv',index=False)
        # Per-class extremes: inspect unusual samples relative to their own class.
        class_candidates=[]
        for c in range(10):
            g=train[train.label==c]; chunks=[]
            for m in ['brightness','contrast','color_spread','edge_mean','center_border_gap']:
                for side,p in [('low',g.nsmallest(4,m)),('high',g.nlargest(4,m))]: chunks.append(p.assign(reason=f'{m}:{side}'))
            cat=pd.concat(chunks,ignore_index=True); class_candidates.append(cat); sheet(ds,cat,samples/f'train_class_{c}_extremes.jpg',cols=8)
        pd.concat(class_candidates,ignore_index=True).to_csv(out/'class_extreme_candidates.csv',index=False)
        bad=df[df.status!='ok']; bad.to_csv(out/'integrity_issues.csv',index=False)
        info={'seed':SEED,'expected_competition_counts':{'train':4328,'test':14736},'observed_counts':table.split.value_counts().to_dict(),'status_counts':df.groupby(['split','status']).size().unstack(fill_value=0).to_dict(orient='index'),'missing_files':missing,'extra_files':extra,'duplicate_archive_entries':entries_duplicate,'exact_duplicate_images':len(dup),'exact_duplicate_groups':int(dup.pixel_sha256.nunique()),'cross_split_duplicate_groups':int(dup.loc[dup.cross_split,'pixel_sha256'].nunique()) if len(dup) else 0,'conflicting_train_label_groups':int(dup.loc[dup.conflicting_train_labels,'pixel_sha256'].nunique()) if len(dup) else 0,'notes':['Test labels ignored; no predictions or training.','Extremes are inspection candidates, not proven corruption.','Exact hashes are of decoded RGB pixels; no near-duplicate search.','RGB histogram counts include any readable unexpected-format image; other plots use valid RGB 256x256 only.','All images originate from supplied competition dataset.']}
        (out/'summary.json').write_text(json.dumps(info,indent=2))
        (out/'README.txt').write_text('Start with summary.json, class_distribution.csv and plots/.\nimage_statistics.csv contains one row per expected image.\nsamples/ contains deterministic random and extreme-value contact sheets.\nInspect both high and low extremes before drawing conclusions.\nNo model trained; no labels inferred; dataset untouched.\n')
        print(json.dumps(info,indent=2),flush=True)
    finally: ds.close()
    archive=shutil.make_archive(str(out),'zip',root_dir=out)
    print(f'RESULT: {archive} ({Path(archive).stat().st_size/1024**2:.1f} MiB)',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--source',type=Path,default=Path.home()/'Downloads'); p.add_argument('--output',type=Path,default=Path.home()/'Downloads'/'eda_results'); args=p.parse_args()
    source=locate(args.source.expanduser()); print(f'Dataset: {source}',flush=True); run(source,args.output.expanduser())
