"""Fixed, channel-wise Day-3 time-domain representation (19 features/channel)."""
from __future__ import annotations
import numpy as np

EPS = 1e-12
FEATURES = [
    ("mean", "mean(x)", "signal amplitude"),
    ("standard_deviation", "sqrt(mean((x - mean(x))^2))", "signal amplitude"),
    ("variance", "mean((x - mean(x))^2)", "signal amplitude^2"),
    ("rms", "sqrt(mean(x^2))", "signal amplitude"),
    ("median", "median(x)", "signal amplitude"),
    ("minimum", "min(x)", "signal amplitude"),
    ("maximum", "max(x)", "signal amplitude"),
    ("peak_to_peak", "max(x) - min(x)", "signal amplitude"),
    ("mean_absolute_value", "mean(abs(x))", "signal amplitude"),
    ("interquartile_range", "percentile_75(x) - percentile_25(x)", "signal amplitude"),
    ("skewness", "bias-corrected third standardized moment; 0 when variance <= 1e-12", "dimensionless"),
    ("kurtosis_fisher", "bias-corrected Fisher excess kurtosis; normal distribution = 0; 0 when variance <= 1e-12", "dimensionless"),
    ("hjorth_mobility", "sqrt(Var(diff(x)) / Var(x)); 0 when denominator <= 1e-12", "1/sample"),
    ("hjorth_complexity", "Mobility(diff(x)) / Mobility(x); 0 when either denominator <= 1e-12", "dimensionless"),
    ("zero_crossing_rate", "count((x[t-1] >= 0) != (x[t] >= 0)) / (N-1); zero is assigned to non-negative", "proportion"),
    ("line_length", "sum(abs(x[t] - x[t-1]))", "signal amplitude"),
    ("first_difference_mean_absolute_value", "mean(abs(diff(x)))", "signal amplitude"),
    ("first_difference_standard_deviation", "sqrt(mean((diff(x)-mean(diff(x)))^2))", "signal amplitude"),
]

def extract_time_features(window: np.ndarray) -> np.ndarray:
    """Return a channel-major, 32 × 19 flattened raw feature vector."""
    x=np.asarray(window,dtype=np.float64)
    if x.ndim != 2 or x.shape[0] != 32 or x.shape[1] != 512:
        raise ValueError(f"Expected (32, 512), got {x.shape}")
    # All operations are channel-vectorized to retain deterministic values while
    # avoiding one Python/statistics-library call per channel/window.
    n=x.shape[1]; mean=np.mean(x,axis=1); centered=x-mean[:,None]; v=np.mean(centered**2,axis=1); sd=np.sqrt(v)
    d=np.diff(x,axis=1); vd=np.var(d,axis=1); vdd=np.var(np.diff(d,axis=1),axis=1)
    safe_v=np.where(v>EPS,v,1.0); safe_vd=np.where(vd>EPS,vd,1.0)
    m3=np.mean(centered**3,axis=1); m4=np.mean(centered**4,axis=1)
    sk=np.sqrt(n*(n-1))/(n-2)*(m3/(safe_v**1.5)); g2=m4/(safe_v**2)-3.0
    ku=(n-1)/((n-2)*(n-3))*((n+1)*g2+6.0)
    sk=np.where(v>EPS,sk,0.0); ku=np.where(v>EPS,ku,0.0)
    mob=np.where((v>EPS)&(vd>EPS),np.sqrt(vd/safe_v),0.0)
    mob_d=np.where(vd>EPS,np.sqrt(vdd/safe_vd),0.0)
    comp=np.where(mob>EPS,mob_d/mob,0.0)
    values=np.column_stack([mean,sd,v,np.sqrt(np.mean(x*x,axis=1)),np.median(x,axis=1),np.min(x,axis=1),np.max(x,axis=1),np.ptp(x,axis=1),np.mean(np.abs(x),axis=1),np.percentile(x,75,axis=1)-np.percentile(x,25,axis=1),sk,ku,mob,comp,np.mean((x[:,:-1]>=0)!=(x[:,1:]>=0),axis=1),np.sum(np.abs(d),axis=1),np.mean(np.abs(d),axis=1),np.sqrt(vd)])
    return values.reshape(-1).astype(np.float64,copy=False)
