"""
Exports the example signal traces (patient 208, VELO) plotted in manuscript Figure 3
to data_derived/f3_*.csv for scripts_r/05_make_manuscript_figures.R. Run from scripts_python/.
Acceleration values are in mg (median magnitude at rest is about 1000), although the
WFDB headers label them g.
"""
import numpy as np,pandas as pd,wfdb
from signal_utils import *
out="../data_derived"
B="../extracted/wearable-based-signals-during-physical-exercises-from-patients-with-frailty-after-open-heart-surgery-1.0.0"
T0=4304.995;N=4403.995;W0=T0-130;W1=4501.185+220
a=wfdb.rdrecord(f"{B}/acc/208_1_acc");e=wfdb.rdrecord(f"{B}/ecg/208_1_ecg")
svm=signal_vector_magnitude(a.p_signal);me=movement_energy(svm,a.fs,window_sec=2.0);t=np.arange(len(me))/a.fs
print('header units',a.units,'median magnitude',np.median(svm))
th=quiet_baseline_threshold(me,a.fs,int((T0-150)*a.fs),int((T0-30)*a.fs))
c=find_stillness_onset(me,a.fs,int(T0*a.fs),th,90.0,600.0)/a.fs
m=(t>=W0)&(t<=W1)
pd.DataFrame({'t':t[m]-T0,'me':me[m]})[::10].to_csv(out+'/f3_me.csv',index=False)
s=e.p_signal[int(W0*e.fs):int(W1*e.fs),0];q=detect_rpeaks_with_timeout(s,e.fs,timeout_sec=60)
ms,hr=rr_intervals_and_hr(q,e.fs);g,_=ecg_signal_quality(s,q,e.fs)
pd.DataFrame({'t':ms/e.fs+W0-T0,'hr':hr,'good':g[1:].astype(int)}).to_csv(out+'/f3_hr.csv',index=False)
pd.DataFrame({'thr':[th],'conv':[N-T0],'conf':[c-T0]}).to_csv(out+'/f3_ref.csv',index=False)
print('threshold',th,'discrepancy',c-N,'good fraction',g.mean())
