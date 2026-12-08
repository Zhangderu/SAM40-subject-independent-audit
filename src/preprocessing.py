"""Deterministic trial-local filtering and train-fold-only normalization."""
from __future__ import annotations
import numpy as np
from scipy.signal import butter, sosfiltfilt
from config import FS,FILTER_LOW_HZ,FILTER_HIGH_HZ,FILTER_ORDER,N_CHANNELS

def filter_parameters() -> dict:
    return {"method":"Butterworth band-pass; SOS; zero-phase sosfiltfilt", "fs_hz":FS,
            "low_hz":FILTER_LOW_HZ,"high_hz":FILTER_HIGH_HZ,"order":FILTER_ORDER,
            "design":"scipy.signal.butter(..., output='sos')", "scope":"each trial independently"}

def design_filter() -> np.ndarray:
    return butter(FILTER_ORDER,[FILTER_LOW_HZ,FILTER_HIGH_HZ],btype="bandpass",fs=FS,output="sos")

def filter_trial(eeg: np.ndarray, sos: np.ndarray | None=None) -> np.ndarray:
    """Filter one channels×samples trial; no cross-trial/subject state exists."""
    return sosfiltfilt(design_filter() if sos is None else sos, eeg, axis=-1)

class TrainFoldChannelZNormalizer:
    """sklearn-style scaler. Call fit only on training-subject arrays/windows."""
    def fit(self, train_data: np.ndarray):
        x=np.asarray(train_data,dtype=float)
        if x.ndim < 2 or x.shape[-2] != N_CHANNELS:
            raise ValueError("Expected (..., channels, samples) with 32 channels")
        axes=tuple(range(x.ndim-2))+(x.ndim-1,)
        self.mean_=x.mean(axis=axes,keepdims=True)
        self.std_=x.std(axis=axes,keepdims=True)
        self.std_[self.std_==0]=1.0
        return self
    def transform(self, data: np.ndarray) -> np.ndarray:
        if not hasattr(self,"mean_"): raise RuntimeError("Call fit(train_data) before transform")
        return (np.asarray(data,dtype=float)-self.mean_)/self.std_
