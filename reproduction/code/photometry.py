import numpy as np

def exact_median(x):
    h=np.bincount(x.ravel(),minlength=256).cumsum()
    n=x.size
    return (np.searchsorted(h,(n-1)//2+1)+np.searchsorted(h,n//2+1))/2.0

def normalize014(x,med):
    return np.clip(x.astype(np.float32)*(0.14*255/max(med,1.0)),0,255).astype(np.uint8)

def features(x):
    h,w=x.shape[:2]
    # Deterministic subgrid, no resampling interpolation.
    a=x[::max(1,int(np.ceil(h/128))),::max(1,int(np.ceil(w/128)))].astype(np.float32)/255.
    luma=a@np.array([.2126,.7152,.0722],np.float32)
    q=np.quantile(luma,[.01,.10,.25,.50,.75,.90,.99])
    hi=a.max(2); lo=a.min(2)
    sat=(hi-lo)/np.maximum(hi,1/255)
    d=dict(rgb_median=exact_median(x)/255, rgb_mean=float(a.mean()),rgb_std=float(a.std()),
           luma_std=float(luma.std()),luma_iqr=float(q[4]-q[2]),luma_p90_p10=float(q[5]-q[1]),
           sat_mean=float(sat.mean()),sat_std=float(sat.std()),
           clip_zero=float((x==0).mean()),clip_255=float((x==255).mean()),
           near_black=float((a<=2/255).mean()),near_white=float((a>=253/255).mean()))
    d.update({f'luma_q{k}':float(v) for k,v in zip([1,10,25,50,75,90,99],q)})
    for j,k in enumerate('rgb'):
        d[f'{k}_mean']=float(a[:,:,j].mean());d[f'{k}_std']=float(a[:,:,j].std())
    bh=max(1,luma.shape[0]//8);bw=max(1,luma.shape[1]//8)
    border=np.concatenate([luma[:bh].ravel(),luma[-bh:].ravel(),luma[bh:-bh,:bw].ravel(),luma[bh:-bh,-bw:].ravel()])
    d['border_median']=float(np.median(border));d['border_mad']=float(np.median(np.abs(border-np.median(border))))
    if min(luma.shape)>=3:
        hp=luma[1:-1,1:-1]-.25*(luma[:-2,1:-1]+luma[2:,1:-1]+luma[1:-1,:-2]+luma[1:-1,2:])
        d['hf_mad']=float(np.median(np.abs(hp-np.median(hp))))
    else: d['hf_mad']=0.
    d['width']=w;d['height']=h
    return d

