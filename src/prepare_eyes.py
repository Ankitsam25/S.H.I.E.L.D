"""Eye crops of every dataset frame -> data/cache/eye_crops.npz (used by eyenet.py)."""
import zipfile,time,multiprocessing as mp
import cv2,numpy as np
from vision import ROOT,make_landmarker,detect
import eyenet
def init():
    global LM,Z; cv2.setNumThreads(1); LM=make_landmarker(); Z={}
def work(j):
    s,n=j
    if s not in Z: Z[s]=zipfile.ZipFile(ROOT/f'data/zips/{s}.zip')
    im=cv2.imdecode(np.frombuffer(Z[s].read(n),np.uint8),1); k=960/max(im.shape[:2])
    if k<1: im=cv2.resize(im,None,fx=k,fy=k,interpolation=cv2.INTER_AREA)
    im=cv2.cvtColor(im,cv2.COLOR_BGR2RGB); d=detect(LM,im)
    if d is None: return None
    f=d[1]; w=[float(np.linalg.norm(d[0][a]-d[0][b])) for a,b in((33,133),(362,263))]
    return np.stack(eyenet.eye_crops(im,d[0])),[f['blink'],f['jaw'],f['mar'],f['ear'],f['look_down'],*w]
if __name__=='__main__':
    jobs=[(s,n) for s in('train','validation','test') for n in zipfile.ZipFile(ROOT/f'data/zips/{s}.zip').namelist() if n.endswith('.jpg')]
    t=time.time(); C=[];V=[];N=[]
    with mp.Pool(5,init) as p:
        for j,r in zip(jobs,p.imap(work,jobs,chunksize=16)):
            if r: C.append(r[0]);V.append(r[1]);N.append(j[0]+'/'+j[1].split('/')[-1])
    np.savez(ROOT/'data/cache/eye_crops.npz',c=np.stack(C),v=np.array(V),n=N); print(len(N),time.time()-t)
