"""
Exports beat-level heart rate and movement energy (relative to the quiet threshold) for the
160 instances with both recovery estimates, for scripts_r/06_movement_and_bias.R.
Run from scripts_python/. Also checks that stored HR60 values are reproduced.
"""
import numpy as np,pandas as pd,wfdb
from concurrent.futures import ThreadPoolExecutor
from signal_utils import *
O="../data_derived"
def hr_mean_in_window(t,x,g,a,b):
    m=(t>=a)&(t<=b)&g
    return (float(np.nanmean(x[m])),int(m.sum())) if m.any() else (np.nan,0)
B="../extracted/wearable-based-signals-during-physical-exercises-from-patients-with-frailty-after-open-heart-surgery-1.0.0"
h=pd.read_csv('../data_derived/hrr_features_all.csv',dtype={'patient_id':str});a=pd.read_csv('../data_derived/test_availability_long.csv',dtype={'patient_id':str})
for d in(h,a): d['patient_id']=d.patient_id.str.zfill(3)
v=h[h.delta_hr60_naive.notna()&h.delta_hr60_confirmed.notna()]
def f(r):
    b=a[(a.patient_id==r.patient_id)&(a.session==int(r.session))&(a.test_type==r.test_type)].iloc[0].record_base
    k=f"{r.patient_id}_{int(r.session)}_{r.test_type}"
    H=wfdb.rdheader(f"{B}/ecg/{b}_ecg");fs=H.fs
    w=max(0.,r.onset_sec-160);hi=min(H.sig_len,int((r.onset_sec+670)*fs));lo=int(w*fs)
    s=wfdb.rdrecord(f"{B}/ecg/{b}_ecg",sampfrom=lo,sampto=hi).p_signal[:,0]
    q=detect_rpeaks_with_timeout(s,fs,timeout_sec=120)
    if q is None: return None
    ms,hr=rr_intervals_and_hr(q,fs);g,_=ecg_signal_quality(s,q,fs);t=ms/fs+w
    c,_=hr_mean_in_window(t,hr,g[1:],r.t_still_sec,r.t_still_sec+60);n,_=hr_mean_in_window(t,hr,g[1:],r.naive_end_sec,r.naive_end_sec+60)
    A=wfdb.rdheader(f"{B}/acc/{b}_acc");fa=A.fs;z=min(r.naive_end_sec,r.t_still_sec)-70
    s0=max(0,int(z*fa));s1=min(A.sig_len,int((max(r.naive_end_sec,r.t_still_sec)+130)*fa))
    me=movement_energy(signal_vector_magnitude(wfdb.rdrecord(f"{B}/acc/{b}_acc",sampfrom=s0,sampto=s1).p_signal),fa,2.0)[::40]
    tm=s0/fa+np.arange(len(me))*40/fa
    return (pd.DataFrame({'k':k,'t':t,'hr':hr,'good':g[1:].astype(int)}),pd.DataFrame({'k':k,'t':tm,'me':me/r.quiet_threshold}),
            max(abs(c-r.confirmed_hr60),abs(n-r.naive_hr60)))
with ThreadPoolExecutor(5) as e: X=list(e.map(f,v.itertuples()))
print('failed',sum(x is None for x in X),'of',len(X)); X=[x for x in X if x]
print('max difference from stored HR60',max(x[2] for x in X))
pd.concat([x[0] for x in X]).to_csv(O+'/paired_beats.csv',index=False);pd.concat([x[1] for x in X]).to_csv(O+'/paired_movement.csv',index=False)
