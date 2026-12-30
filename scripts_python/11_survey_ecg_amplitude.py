"""
Amplitude survey of every ECG recording (standard deviation, range and number of
samples), used to identify severely degraded recordings. Descriptive only: no other
script reads the output. Run from scripts_python/.
Writes data_derived/ecg_amplitude_survey.csv.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

BASE_DIR = Path("../extracted/wearable-based-signals-during-physical-exercises-from-patients-with-frailty-after-open-heart-surgery-1.0.0")


def survey(header):
    x = wfdb.rdrecord(str(header.with_suffix(""))).p_signal[:, 0]
    return {"record": header.stem.removesuffix("_ecg"), "std": np.nanstd(x),
            "range": np.nanmax(x) - np.nanmin(x), "n": len(x)}


if __name__ == "__main__":
    headers = sorted((BASE_DIR / "ecg").glob("*_ecg.hea"))
    with ThreadPoolExecutor(4) as pool:
        out = pd.DataFrame(list(pool.map(survey, headers)))
    out.to_csv("../data_derived/ecg_amplitude_survey.csv", index=False)
    print(f"saved {len(out)} recordings to data_derived/ecg_amplitude_survey.csv")
