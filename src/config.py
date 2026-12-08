"""Single source of truth for SAM40 Day-2 preprocessing settings."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "Data"
RAW_DATA_DIR = DATA_ROOT / "raw_data"
AUDIT_OUTPUT_DIR = PROJECT_ROOT / "audit_outputs"
PIPELINE_OUTPUT_DIR = PROJECT_ROOT / "pipeline_outputs"

FS = 128
WINDOW_SECONDS = 4.0
STRIDE_SECONDS = 2.0
WINDOW_SAMPLES = int(FS * WINDOW_SECONDS)
STRIDE_SAMPLES = int(FS * STRIDE_SECONDS)

N_CHANNELS = 32
TRIAL_SAMPLES = 3200
FILTER_LOW_HZ = 1.0
FILTER_HIGH_HZ = 45.0
FILTER_ORDER = 4
FILTER_TYPE = "butterworth_bandpass_sosfiltfilt"
EXTREME_ABS_THRESHOLD = 5000.0

WELCH_NPERSEG = 256
WELCH_NOVERLAP = 128
WELCH_WINDOW = "hann"
WELCH_DETREND = "constant"
WELCH_SCALING = "density"
PSD_LOW_HZ = 1.0
PSD_HIGH_HZ = 45.0

STFT_NPERSEG = 128
STFT_NOVERLAP = 64
STFT_NFFT = 128
STFT_WINDOW = "hann"
STFT_BOUNDARY = None
STFT_PADDED = False
STFT_TEMPORAL_BINS = 4

TASK_LABELS = {
    "Relaxation": 0,
    "Mental Arithmetic": 1,
    "Stroop": 1,
    "Mirror Image Recognition": 1,
}
