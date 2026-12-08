"""Fixed Welch PSD configuration and non-overlapping EEG-band power integration."""
from __future__ import annotations
import numpy as np
from scipy.signal import welch
from config import FS,WELCH_NPERSEG,WELCH_NOVERLAP,WELCH_WINDOW,WELCH_DETREND,WELCH_SCALING,PSD_LOW_HZ,PSD_HIGH_HZ

BANDS=(("delta",1.0,4.0),("theta",4.0,8.0),("alpha",8.0,13.0),("beta",13.0,30.0),("gamma",30.0,45.0))

def welch_configuration():
    return {"fs":FS,"nperseg":WELCH_NPERSEG,"noverlap":WELCH_NOVERLAP,"window":WELCH_WINDOW,"detrend":WELCH_DETREND,"scaling":WELCH_SCALING,"frequency_range_hz":[PSD_LOW_HZ,PSD_HIGH_HZ],"band_boundary_rule":"low <= f < high for delta/theta/alpha/beta; 30 <= f <= 45 for gamma"}

def compute_psd(windows:np.ndarray):
    """Input N×32×512; return frequency vector and PSD N×32×F."""
    x=np.asarray(windows,dtype=np.float64)
    if x.ndim!=3 or x.shape[1:]!=(32,512): raise ValueError(f'Expected N×32×512, got {x.shape}')
    f,p=welch(x.reshape(-1,x.shape[-1]),fs=FS,window=WELCH_WINDOW,nperseg=WELCH_NPERSEG,noverlap=WELCH_NOVERLAP,detrend=WELCH_DETREND,scaling=WELCH_SCALING,axis=-1)
    return f,p.reshape(x.shape[0],x.shape[1],-1)

def range_and_weights(f:np.ndarray):
    mask=(f>=PSD_LOW_HZ)&(f<=PSD_HIGH_HZ); fr=f[mask]
    # Composite trapezoid weights. A bin is assigned to exactly one band, so
    # individual band integrations sum identically to the 1–45 Hz total.
    w=np.empty_like(fr); w[0]=(fr[1]-fr[0])/2; w[-1]=(fr[-1]-fr[-2])/2; w[1:-1]=(fr[2:]-fr[:-2])/2
    masks=[]
    for name,low,high in BANDS:
        masks.append((fr>=low)&((fr<=high) if name=='gamma' else (fr<high)))
    if not np.all(np.sum(np.asarray(masks),axis=0)==1): raise AssertionError('Band masks do not uniquely cover 1–45 Hz')
    return mask,fr,w,np.asarray(masks)
