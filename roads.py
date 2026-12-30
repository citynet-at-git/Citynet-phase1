"""Rebuild grid graphs from structural literals in the archived road sequence arrays.
No object deserialization. Only the pinned data release is accepted.
"""
import os,hashlib,io,csv,pickletools,zipfile,argparse
from pathlib import Path
from collections import Counter,defaultdict
from itertools import combinations
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
SHA='fac088b87b904651f97fc624dd3d11ef90f7720ef21a748a9a233bbf010694f4'
def records(fp):
    assert np.lib.format.read_magic(fp)==(1,0)
    shape,_,dtype=np.lib.format.read_array_header_1_0(fp)
    assert shape==() and dtype.hasobject
    getting=False;refs={};string=None;key=None;link=None;num=[];n=0
    for op,field,pos in pickletools.genops(fp):
        tag=op.name
        if getting and tag in ("BINGET","LONG_BINGET"):
            yield *pending,[];getting=False;continue
        if tag in ('BINUNICODE','BINGET','LONG_BINGET'):
            if tag=='BINUNICODE':string=field
            else:string=refs.get(field)
            if string=='type':
                assert key is None and not getting
                key='type'
            elif string=='grids':
                assert key=='grids' and link is not None,(n,pos,key,link)
                num=[];key='entries'
            elif string=='gps':
                assert key=='entries' and len(num)%2==0,(n,pos,key,link)
                pending=(link,list(zip(num[::2],num[1::2])));first=[];getting=True
                n+=1;link=None;key=None
            elif key=='type':
                assert string is not None,(n,pos,tag,field)
                link=string;key='grids'
            elif key=='entries':raise ValueError((n,pos,string))
        elif tag in ('BINPUT','LONG_BINPUT'):
            if string in ('grids','type','gps','None','highway','motorway'):refs[field]=string
            string=None
        elif getting:
            if tag=='BINFLOAT':first.append(field)
            if len(first)==2:
                yield *pending,first
                getting=False
            elif tag in ('SETITEMS','SETITEM','STOP'):
                yield *pending,[];getting=False
        elif key=='entries':
            if tag in ('BININT1','BININT','BININT2'):num.append(field)
            elif tag not in ('TUPLE2','APPEND','APPENDS','MARK','EMPTY_LIST'):raise ValueError((n,pos,tag))
        else:string=None
    assert key is None and not getting
D=Path(__file__).resolve().parent
def read(f):
    with f.open(encoding='utf-8-sig') as h:return list(csv.DictReader(h))
def write(f,d):
    with f.open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(d[0]));w.writeheader();w.writerows(d)
def getfile(folder,f):
    x,=folder.rglob(f)
    return np.load(x,mmap_mode='r',allow_pickle=False)
def main(arch,root,out):
    assert __debug__,'Python -O not supported'
    with arch.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==SHA
    out.mkdir(parents=True,exist_ok=True)
    stats=[];projection=[];totals=[];sites=[]
    with zipfile.ZipFile(arch) as z:
        for city in read(D/'grid_extent.csv')[:4]:
            c=city['city'];w,h=int(city['W']),int(city['H']);N=w*h
            M=getfile(root,'mask_'+c+'.npy').any(0)
            assert M.shape==(w,h)
            name,=[f for f in z.namelist() if f.endswith('/'+c+'_road.npy')]
            edges=defaultdict(Counter);n=Counter();lengths=Counter();raw=[]
            for typ,points,gps in records(io.BytesIO(z.read(name))):
                assert typ in ('None','railway','highway')
                n[typ]+=1
                if points and gps:raw.append((*points[0],*gps))
                for variant,grid1,grid2 in [('legacy',h,w),('aligned',w,h)]:
                    zlist=sorted(set(x*grid2+y for x,y in points if 0<=x<grid1 and 0<=y<grid2))
                    lengths[variant,typ,len(zlist)]+=1
                    if len(zlist)>1:
                        edges[variant,typ].update(combinations(zlist,2))
            x,y,lat,lon=np.array(raw,dtype='f8').T
            lonidx=(lon-float(city['west']))/.01;latidx=(lat-float(city['south']))/.009
            projection.append(dict(city=c,records_with_literal_first_gps_and_grid=len(x),corr_grid0_lon=np.corrcoef(x,lon)[0,1],corr_grid0_lat=np.corrcoef(x,lat)[0,1],
                             corr_grid1_lon=np.corrcoef(y,lon)[0,1],corr_grid1_lat=np.corrcoef(y,lat)[0,1],first_grid_floor_match=int(np.sum((x==np.floor(lonidx))&(y==np.floor(latidx)))),first_grid_trunc_match=int(np.sum((x==np.trunc(lonidx))&(y==np.trunc(latidx))))))
            totals.append(dict(city=c,records=sum(n.values()),highway=n['highway'],railway=n['railway'],literal_None=n['None']))
            print(c,projection[-1],totals[-1],flush=True)
            for (variant,typ,m),v in sorted(lengths.items()):
                sites.append(dict(city=c,layout=variant,record_type=typ,unique_cells=m,n_records=v,undirected_weight=v*(m*(m-1)//2)))
            for variant,scope in [('legacy','main'),('legacy','none'),('aligned','main'),('aligned','highway_only')]:
                types={'main':['highway','railway'],'none':['None'],'highway_only':['highway']}[scope]
                d=sum([edges[variant,typ] for typ in types],Counter())
                ids=np.array(sorted(d.keys()),dtype='i8');i,j=ids.T
                v=np.array([d[t] for t in sorted(d)],dtype='i8')
                assert v.sum()==sum(q['undirected_weight'] for q in sites if q['city']==c and q['layout']==variant and q['record_type'] in types)
                A=getfile(root,c+('_conn_none.npy' if scope=='none' else '_conn.npy'))
                assert A.shape==(N,N)
                count=0;diff_lower=0
                for start in range(0,N,128):
                    b=A[start:start+128]
                    assert np.array_equal(b,A[:,start:start+128].T)
                    count+=np.count_nonzero(b)
                assert np.trace(A)==0
                common=np.count_nonzero(A[i,j]);equal_w=np.count_nonzero(A[i,j]==v)
                diff=count//2+len(v)-2*common
                changed_weight=diff+common-equal_w
                if variant=='legacy':assert changed_weight==0 and len(v)==count//2
                if variant=='aligned':
                    np.savez_compressed(out/(c+'_grid_edges_'+scope+'.npz'),i=i,j=j,weight=v,n=np.array(N))
                m=M.ravel();active=m[i]&m[j]
                stats.append(dict(city=c,layout=variant,scope=scope,nodes=N,contributing_records=sum(q['n_records'] for q in sites if q['city']==c and q['layout']==variant and q['record_type'] in types and q['unique_cells']>=2),
                    undirected_pairs=len(v),total_symmetric_weight=2*int(v.sum()),maximum=int(v.max()),mean_x10000=2*v.sum()/N**2*1e4,zero_fraction=1-2*len(v)/N**2,
                    pairs_only_legacy=count//2-common,pairs_only_rebuilt=len(v)-common,shared_pairs=common,shared_equal_weight=equal_w,changed_unordered_pairs=changed_weight,active_pairs=np.count_nonzero(active),active_symmetric_weight=2*int(v[active].sum())))
                print(stats[-1],flush=True)
                del A
    write(out/'road_sequence_counts.csv',sites);write(out/'road_layouts.csv',stats);write(out/'road_axes.csv',projection);write(out/'road_types.csv',totals)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('archive',type=Path);p.add_argument('arrays',type=Path);p.add_argument('--out',type=Path,default=D/'results')
    args=p.parse_args();main(args.archive,args.arrays,args.out)
