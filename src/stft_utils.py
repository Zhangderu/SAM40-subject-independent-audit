"""Fixed STFT configuration shared by the compact Day-5 representation."""
from __future__ import annotations
import numpy as np
from scipy.signal import stft
from config import FS,STFT_NPERSEG,STFT_NOVERLAP,STFT_NFFT,STFT_WINDOW,STFT_BOUNDARY,STFT_PADDED,STFT_TEMPORAL_BINS,PSD_LOW_HZ,PSD_HIGH_HZ
from psd_utils import BANDS

def stft_configuration():
 return {'fs':FS,'nperseg':STFT_NPERSEG,'noverlap':STFT_NOVERLAP,'window':STFT_WINDOW,'nfft':STFT_NFFT,'boundary':STFT_BOUNDARY,'padded':STFT_PADDED,'scaling':'psd','frequency_range_hz':[PSD_LOW_HZ,PSD_HIGH_HZ],'temporal_bins':STFT_TEMPORAL_BINS,'band_boundary_rule':'low <= f < high except gamma 30 <= f <= 45'}

def compute_stft(windows):
 x=np.asarray(windows,dtype=np.float64)
 if x.ndim!=3 or x.shape[1:]!=(32,512):raise ValueError(f'Expected N×32×512, got {x.shape}')
 f,t,z=stft(x.reshape(-1,512),fs=FS,window=STFT_WINDOW,nperseg=STFT_NPERSEG,noverlap=STFT_NOVERLAP,nfft=STFT_NFFT,detrend=False,return_onesided=True,boundary=STFT_BOUNDARY,padded=STFT_PADDED,axis=-1,scaling='psd')
 return f,t,z.reshape(x.shape[0],x.shape[1],len(f),len(t))

def masks_weights_and_timebins(f,t):
 use=(f>=PSD_LOW_HZ)&(f<=PSD_HIGH_HZ); fr=f[use]
 w=np.empty_like(fr);w[0]=(fr[1]-fr[0])/2;w[-1]=(fr[-1]-fr[-2])/2;w[1:-1]=(fr[2:]-fr[:-2])/2
 masks=np.asarray([(fr>=lo)&((fr<=hi) if name=='gamma' else (fr<hi)) for name,lo,hi in BANDS])
 if not np.all(masks.sum(axis=0)==1):raise AssertionError('STFT bands do not uniquely cover retained bins')
 bins=[np.asarray(a,dtype=int) for a in np.array_split(np.arange(len(t)),STFT_TEMPORAL_BINS)]
 if any(len(a)==0 for a in bins):raise AssertionError('Empty STFT temporal bin')
 return use,fr,w,masks,bins
