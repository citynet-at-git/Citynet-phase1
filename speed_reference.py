"""Observed-only 12-frame historical mean. Disjoint outcome blocks. No time-origin assumptions."""
import numpy as np,sys,csv
from pathlib import Path
with open(sys.argv[2],'x') as f:
 z=csv.writer(f);z.writerow('city horizon split n rmse mae'.split())
 for c in ['hk','cd','xa']:
  y=np.load(Path(sys.argv[1])/(c+'_speed.npy'),allow_pickle=False,mmap_mode='r')
  n=len(y)
  for name,first,end in [('validation',7*n//10,17*n//20),('test',17*n//20,n)]:
   tot=np.zeros((6,3))
   for t in range(first,end-5):
    past=y[t-12:t];cnt=np.isfinite(past).sum(0)
    pred=np.nansum(past,axis=0,dtype=float)/np.maximum(1,cnt)
    err=y[t:t+6]-pred;err[:,cnt==0]=np.nan
    tot+=np.array([np.isfinite(err).sum(1),np.nansum(err**2,1),np.nansum(abs(err),1)]).T
   for h,(nobs,ss,sa) in enumerate(tot):
    assert nobs>0
    z.writerow([c,h+1,name,int(nobs),np.sqrt(ss/nobs),sa/nobs])
