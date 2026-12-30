"""Extract numeric files and weather CSVs only from the verified release."""
from pathlib import Path
import zipfile,sys,hashlib,shutil,numpy as np
p=Path(sys.argv[1]);root=Path(sys.argv[2])
with p.open('rb') as h:
 if hashlib.file_digest(h,'sha256').hexdigest()!='fac088b87b904651f97fc624dd3d11ef90f7720ef21a748a9a233bbf010694f4': raise ValueError('Unrecognised archive')
root.mkdir(parents=True,exist_ok=False)
with zipfile.ZipFile(p) as z:
 for x in z.namelist():
  name=Path(x).name
  if name.startswith('.') or name.endswith('_road.npy'):continue
  if name.endswith('.npy') or (name.startswith('Weather_clean') and name.endswith('.csv')):
   with z.open(x) as a,(root/name).open('xb') as b:shutil.copyfileobj(a,b)
   if name.endswith('.npy'):np.load(root/name,allow_pickle=False,mmap_mode='r')
print(len(list(root.iterdir())), 'files')
