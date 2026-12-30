"""Auditable regional reference on flat numeric arrays. No calendar assumptions.
Example: python safe_reference.py arrays results.csv
"""
from pathlib import Path
import numpy as np, sys, csv
def indices(m,block):
    t=np.flatnonzero(np.convolve(m.astype(int),np.ones(6,int),'valid')==6)+5
    tr,v,e=np.split(t,[7*len(t)//10,17*len(t)//20])
    if block is not None:
        tr=tr[(tr>=block+5)&(tr<block+144)]
        assert len(tr)==139
    assert tr.max()<v.min() and v.max()<e.min()
    return tr,v,e
def solve(a,parts,alpha=.01):
    tr,v,e=parts
    # Fit only on training histories and labels. No clipping or test-dependent scale.
    scale=a[np.unique(tr[:,None]-np.arange(6))].max()
    if not scale>0: raise ValueError('No positive training observations')
    def xy(idx):
        y=a[idx].reshape(-1).astype(float)/scale
        x=np.column_stack([a[idx-j].reshape(-1) for j in range(5,0,-1)]).astype(float)/scale
        return x,y
    x,y=xy(tr); u=x.mean(0); b=y.mean()
    x-=u
    w=np.linalg.solve(x.T@x+alpha*np.eye(5),x.T@(y-b))
    intercept=b-u@w
    x,y=xy(e)
    return np.r_[scale,intercept,w],[(pred-y)*scale for pred in (x.mean(1),x@w+intercept)]
def main(root,out):
    def get(n):return np.load(root/(n+'.npy'),allow_pickle=False,mmap_mode='r')
    with open(out,'x',newline='') as f:
        z=csv.writer(f);z.writerow('city variable block train val test scale model rmse mae'.split())
        for c in ['xa','cd','bj','sh','sz','cq']:
            mask=get('mask_'+c)>0;active=mask.any(0);tm=mask.any((1,2))
            assert np.array_equal(mask,tm[:,None,None]&active)
            for key in ['inflow','outflow','pickup']+([] if c in ('xa','cd') else ['idle']):
                if key in ('inflow','outflow'):a=get(key+'_arr_'+c)[:,active]
                else:
                    y=get(c+('demand' if key=='pickup' else 'supply'))[:,active].reshape(len(tm),3,-1)
                    a=y.sum(1) if key=='pickup' else y.mean(1)
                for start in [None]+dict(cd=[1824],sz=[768],cq=[720]).get(c,[]):
                    parts=indices(tm,start);p,errs=solve(a,parts)
                    # Counterfactual holdout shock cannot change fitted coefficients.
                    if c=='xa':
                        alt=a.astype(float);alt[parts[1][0]:]+=10000
                        np.testing.assert_array_equal(p,solve(alt,parts)[0])
                    for name,d in zip(('HA','LR'),errs):
                        assert np.isfinite(d).all()
                        z.writerow([c,key,'full' if start is None else start,*map(len,parts),p[0],name,np.sqrt(np.mean(d*d)),np.mean(abs(d))])
if __name__=='__main__': main(Path(sys.argv[1]),sys.argv[2])
