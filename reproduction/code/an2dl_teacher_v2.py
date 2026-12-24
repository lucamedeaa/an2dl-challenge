"""Build two pseudo-label datasets using a fixed, non-self-trained teacher.
Requires numpy and pandas. No image inference or training is performed.
"""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

COLS = [f'p_{i}' for i in range(10)]
BASE = {
    'R02': 'R02_resnet50_higher_lr/test_tta.csv',
    'F04': 'F04_densenet121/test_tta.csv',
    'F07': 'F07_densenet121_layerwise/test_tta.csv',
    'H01': 'H01_densenet_high_lr/test_standard.csv',
    'H02': 'H02_densenet_unweighted/test_tta.csv',
}
DINO = {'X02': 'X02_tta.csv', 'X04': 'X04_standard.csv'}
POLICIES = {'global090': [0.90]*10,
            'adaptive': [0.90,0.90,0.90,0.90,0.90,0.85,0.85,0.80,0.90,0.90]}

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def read_zip(path, member):
    with ZipFile(path) as z:
        hits = [n for n in z.namelist() if not n.startswith('__MACOSX/')
                and (n == member or n.endswith('/'+member))]
        require(len(hits)==1, f'{path}: expected exactly one {member}, got {hits}')
        data = z.read(hits[0])
    from io import BytesIO
    return pd.read_csv(BytesIO(data), dtype={'id':str,'test_id':str}), hashlib.sha256(data).hexdigest()

def checked(df, ids, name):
    require('id' in df and df.id.notna().all() and df.id.is_unique, f'{name}: invalid IDs')
    require(set(df.id)==set(ids), f'{name}: mismatched IDs')
    p = df.set_index('id').loc[ids,COLS].to_numpy(dtype=np.float64)
    require(p.shape==(len(ids),10) and np.isfinite(p).all() and (p>=0).all(),f'{name}: invalid probabilities')
    require(np.allclose(p.sum(1),1,atol=1e-5,rtol=0),f'{name}: rows do not sum to one')
    return p

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--baseline',type=Path,required=True,help='Original test_probabilities.zip')
    ap.add_argument('--audit',type=Path,required=True,help='pseudo_leakage_audit.zip')
    ap.add_argument('--dino',type=Path,help='Directory containing X02_tta.csv and X04_standard.csv')
    ap.add_argument('--out',type=Path,default=Path('results/teacher_v2'))
    ap.add_argument('--prepare-only',action='store_true')
    a=ap.parse_args()
    hashes={}; arrays={}; ids=None
    for m,member in BASE.items():
        d,hashes[m]=read_zip(a.baseline,member)
        if ids is None:
            ids=sorted(d.id.tolist()); require(len(ids)==14736 and len(set(ids))==14736,'Expected 14736 unique test IDs')
        arrays[m]=checked(d,ids,m)
    audit,hashes['audit']=read_zip(a.audit,'nearest_validation.csv')
    require(audit.test_id.notna().all() and audit.test_id.is_unique and set(audit.test_id)==set(ids),'Audit IDs mismatch')
    audit=audit.set_index('test_id').loc[ids]
    require(np.isfinite(audit.similarity).all(),'Invalid audit similarity')
    exact=audit.exact_rgb.astype(str).str.lower().map({'true':True,'false':False,'1':True,'0':False})
    require(exact.notna().all(),'Invalid exact_rgb flag')
    exclude=(audit.similarity.to_numpy()>=0.98)|exact.to_numpy(dtype=bool)
    print(f'Baseline verified: 5 models, {len(ids)} unique IDs; audit exclusions: {exclude.sum()}')
    if a.prepare_only:
        print('READY — waiting only for X02_tta.csv and X04_standard.csv')
        return
    require(a.dino is not None,'--dino is required unless --prepare-only')
    for m,filename in DINO.items():
        path=a.dino/filename
        hashes[m]=hashlib.sha256(path.read_bytes()).hexdigest()
        arrays[m]=checked(pd.read_csv(path,dtype={'id':str}),ids,m)
    stack=np.stack(list(arrays.values()))
    mean=stack.mean(0); labels=mean.argmax(1); confidence=mean.max(1)
    unanimous=(stack.argmax(2)==labels).all(0)
    a.out.mkdir(parents=True,exist_ok=True)
    full=pd.DataFrame(mean,columns=COLS); full.insert(0,'confidence',confidence); full.insert(0,'label',labels); full.insert(0,'id',ids)
    summary={'sources_sha256':hashes,'models':list(arrays),'weighting':'uniform','unanimity_required':True,'excluded_audit_ids':int(exclude.sum()),'policies':{}}
    for name,thresholds in POLICIES.items():
        keep=unanimous & ~exclude & (confidence>=np.asarray(thresholds)[labels])
        selected=full.loc[keep].copy()
        selected.to_csv(a.out/f'pseudo_teacher_v2_{name}.csv',index=False)
        counts=np.bincount(labels[keep],minlength=10).tolist()
        summary['policies'][name]={'thresholds':thresholds,'count':int(keep.sum()),'class_counts':counts}
        print(name, 'selected:',int(keep.sum()),'class counts:',counts)
    (a.out/'metadata.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('Saved to',a.out)

if __name__=='__main__':
    main()
