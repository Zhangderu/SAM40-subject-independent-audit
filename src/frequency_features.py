"""Fixed, channel-wise 16-feature Welch-PSD frequency representation."""
from __future__ import annotations
import numpy as np
from psd_utils import BANDS,compute_psd,range_and_weights

EPS=1e-20
FEATURES=[
    ('delta_absolute_power','delta'),('theta_absolute_power','theta'),('alpha_absolute_power','alpha'),('beta_absolute_power','beta'),('gamma_absolute_power','gamma'),
    ('delta_relative_power','delta'),('theta_relative_power','theta'),('alpha_relative_power','alpha'),('beta_relative_power','beta'),('gamma_relative_power','gamma'),
    ('spectral_entropy',''),('spectral_centroid_hz',''),('spectral_edge_frequency_90_hz',''),
    ('theta_alpha_ratio','theta/alpha'),('beta_alpha_ratio','beta/alpha'),('theta_beta_ratio','theta/beta')]

def feature_details(windows:np.ndarray):
    f,p=compute_psd(windows); use,fr,w,masks=range_and_weights(f); p=p[:,:,use]; mass=p*w[None,None,:]
    band=np.stack([np.sum(mass[:,:,m],axis=2) for m in masks],axis=2)
    total=np.sum(mass,axis=2); safe=np.where(total>EPS,total,1.0); relative=band/safe[:,:,None]
    prob=mass/safe[:,:,None]; entropy=-np.sum(np.where(prob>0,prob*np.log(prob),0.0),axis=2)/np.log(fr.size)
    centroid=np.sum(mass*fr[None,None,:],axis=2)/safe
    cdf=np.cumsum(mass,axis=2); idx=np.argmax(cdf>=0.9*total[:,:,None],axis=2); sef=fr[idx]
    ratios=np.stack([band[:,:,1]/(band[:,:,2]+EPS),band[:,:,3]/(band[:,:,2]+EPS),band[:,:,1]/(band[:,:,3]+EPS)],axis=2)
    values=np.concatenate([band,relative,entropy[:,:,None],centroid[:,:,None],sef[:,:,None],ratios],axis=2)
    return values.reshape(values.shape[0],-1),{'frequencies':f,'range_frequencies':fr,'psd':p,'band_power':band,'total_power':total,'relative_power':relative,'entropy':entropy,'centroid':centroid,'sef90':sef}

def extract_frequency_features(windows:np.ndarray)->np.ndarray:
    return feature_details(windows)[0]
