"""
Movement at the conventional rest-onset timestamp across all 164 instances with both
timings, including the 15 in which confirmed onset came first and which
07_verify_discrepancy_is_motion.py leaves out. Run from scripts_python/.
"""
import numpy as np,pandas as pd,wfdb
from concurrent.futures import ThreadPoolExecutor
from signal_utils import signal_vector_magnitude,movement_energy
B="../extracted/wearable-based-signals-during-physical-exercises-from-patients-with-frailty-after-open-heart-surgery-1.0.0"
h=pd.read_csv('../data_derived/hrr_features_all.csv',dtype={'patient_id':str});a=pd.read_csv('../data_derived/test_availability_long.csv',dtype={'patient_id':str})
for d in(h,a): d['patient_id']=d.patient_id.str.zfill(3)
v=h[h.discrepancy_sec.notna()]
def f(r):
    m=a[(a.patient_id==r.patient_id)&(a.session==int(r.session))&(a.test_type==r.test_type)]
    p=f"{B}/acc/{m.iloc[0].record_base}_acc"
    H=wfdb.rdheader(p);fs=H.fs
    lo,hi=sorted((r.naive_end_sec,r.t_still_sec))
    s0=max(0,int((lo-10)*fs));s1=min(H.sig_len,int((hi+100)*fs))
    me=movement_energy(signal_vector_magnitude(wfdb.rdrecord(p,sampfrom=s0,sampto=s1).p_signal),fs,window_sec=2.0)
    n=int(round(r.naive_end_sec*fs))-s0;t=int(round(r.t_still_sec*fs))-s0
    seg=me[n:t] if t>n else None
    return r.patient_id,r.test_type,r.discrepancy_sec,bool(me[n]>r.quiet_threshold),(np.mean(seg>r.quiet_threshold) if seg is not None else np.nan)
with ThreadPoolExecutor(4) as e: R=pd.DataFrame(list(e.map(f,v.itertuples())),columns=['p','t','d','above','frac'])
P=R[R.d>0];N=R[R.d<0]
print('n',len(R),'patients',R.p.nunique());print('positive',len(P),'patients',P.p.nunique(),'above',P.above.sum(),round(100*P.above.mean(),1))
print('median frac',P.frac.median(),'IQR',P.frac.quantile([.25,.75]).tolist(),'any',(P.frac>0).sum(),'over half',(P.frac>.5).sum())
print(P.groupby('t').above.agg(['sum','count','mean']))
print(N.to_string());print('ALL above',R.above.sum(),len(R),round(100*R.above.mean(),1));print(N.t.value_counts())
