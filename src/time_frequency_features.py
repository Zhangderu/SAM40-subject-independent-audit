"""Compact 4-bin × 5-band STFT summaries: 640D relative primary and 640D absolute secondary."""
from __future__ import annotations
import numpy as np
from stft_utils import compute_stft,masks_weights_and_timebins
from psd_utils import BANDS

EPS=1e-20
def feature_details(windows):
 f,t,z=compute_stft(windows);use,fr,w,masks,tbins=masks_weights_and_timebins(f,t);power=np.abs(z[:,:,use,:])**2
 n,ch=power.shape[:2]; absolute=np.empty((n,ch,5,len(tbins)));relative=np.empty_like(absolute)
 for ti,frames in enumerate(tbins):
  p=np.mean(power[:,:,:,frames],axis=3) # mean spectral power across STFT frames
  absolute[:,:,:,ti]=np.stack([np.mean(p[:,:,m],axis=2) for m in masks],axis=2)
  mass=p*w[None,None,:]; total=np.sum(mass,axis=2); safe=np.where(total>EPS,total,1.0)
  relative[:,:,:,ti]=np.stack([np.sum(mass[:,:,m],axis=2) for m in masks],axis=2)/safe[:,:,None]
 # Flatten channel -> band -> temporal bin, retaining temporal order explicitly.
 return relative.reshape(n,-1),absolute.reshape(n,-1),{'frequencies':f,'times':t,'retained_frequencies':fr,'power':power,'relative':relative,'absolute':absolute,'temporal_frame_indices':tbins}

def extract_time_frequency_features(windows):
 rel,ab,_=feature_details(windows);return rel,ab
