import numpy as np
import scipy.io as sio
from scipy.signal import savgol_filter
import pywt
from pathlib import Path
from scipy.stats import pearsonr, skew, kurtosis
import json

ROOT = Path.cwd()
DATA_DIR = ROOT / "Data" / "artifact_removal"

INPUT = DATA_DIR / "Corrupted_EEG.mat"
REFERENCE = DATA_DIR / "Cleaned_EEG.mat"

OUTPUT = DATA_DIR / "Cleaned_EEG_PYTHON_REPRODUCED.mat"
REPORT = DATA_DIR / "PYTHON_REPRODUCTION_AUDIT.json"

# 读取数据
corrupted = sio.loadmat(INPUT)["Data"].astype(np.float64)
official = sio.loadmat(REFERENCE)["Clean_data"].astype(np.float64)

assert corrupted.shape == (32, 3200)
assert official.shape == corrupted.shape

reproduced = np.zeros_like(corrupted)

for ch in range(32):

    primary = corrupted[ch]

    # 1. MATLAB sgolayfilt(primary, 5, 127)
    smooth = savgol_filter(
        primary,
        window_length=127,
        polyorder=5,
        mode="interp"
    )

    # 2. 去除平滑趋势
    cancelled = primary - smooth

    # 3. 四层 db2 小波分解
    coeffs = pywt.wavedec(
        cancelled,
        wavelet="db2",
        level=4,
        mode="symmetric"
    )

    # PyWavelets 顺序：
    # [cA4, cD4, cD3, cD2, cD1]
    cA4, cD4, cD3, cD2, cD1 = coeffs

    # 4. MATLAB std(cd3) 使用 N-1 作为分母
    threshold = 0.8 * np.std(cD3, ddof=1)

    # 5. 严格复现作者的系数截断
    def clip_coefficients(x, t):
        return np.sign(x) * np.minimum(np.abs(x), t)

    cA4_new = clip_coefficients(cA4, threshold)
    cD4_new = clip_coefficients(cD4, threshold)
    cD3_new = clip_coefficients(cD3, threshold)
    cD2_new = clip_coefficients(cD2, threshold)
    cD1_new = clip_coefficients(cD1, threshold)

    # 6. 小波重构
    reconstructed = pywt.waverec(
        [cA4_new, cD4_new, cD3_new, cD2_new, cD1_new],
        wavelet="db2",
        mode="symmetric"
    )

    # 对齐原始长度
    reproduced[ch] = reconstructed[:len(primary)]

# 独立保存，不覆盖官方文件
sio.savemat(
    OUTPUT,
    {"Clean_data_reproduced": reproduced}
)

# 逐通道比较
channel_results = []

for ch in range(32):
    a = official[ch]
    b = reproduced[ch]

    channel_results.append({
        "channel": ch + 1,
        "pearson_r": float(np.corrcoef(a, b)[0, 1]),
        "rmse": float(np.sqrt(np.mean((a-b)**2))),
        "max_abs_difference": float(np.max(np.abs(a-b))),
        "official_skew": float(skew(a)),
        "reproduced_skew": float(skew(b)),
        "official_kurtosis": float(kurtosis(a)),
        "reproduced_kurtosis": float(kurtosis(b))
    })

# 全局指标
global_r = float(np.corrcoef(
    official.ravel(), reproduced.ravel()
)[0, 1])

global_rmse = float(np.sqrt(
    np.mean((official - reproduced)**2)
))

result = {
    "input": str(INPUT),
    "reference": str(REFERENCE),
    "output": str(OUTPUT),
    "shape": list(reproduced.shape),
    "global_pearson_r": global_r,
    "global_rmse": global_rmse,
    "global_max_abs_difference": float(
        np.max(np.abs(official-reproduced))
    ),
    "median_channel_pearson_r": float(
        np.median([x["pearson_r"] for x in channel_results])
    ),
    "channel_results": channel_results,
    "method": {
        "savgol_window": 127,
        "savgol_polyorder": 5,
        "wavelet": "db2",
        "level": 4,
        "threshold": "0.8 * sample_std(cD3)",
        "coefficient_operation": "symmetric clipping",
        "wavelet_mode": "symmetric",
        "gpu_used": False
    },
    "note": (
        "Python approximation of MATLAB correct_EEG.m. "
        "SciPy Savitzky-Golay edge handling may differ from MATLAB."
    )
}

REPORT.write_text(
    json.dumps(result, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n========== REPRODUCTION RESULT ==========")
print("Shape:", reproduced.shape)
print("Global Pearson r:", global_r)
print("Global RMSE:", global_rmse)
print("Maximum difference:", result["global_max_abs_difference"])
print("Median channel r:", result["median_channel_pearson_r"])

print("\nLowest 5 channel correlations:")
for row in sorted(channel_results, key=lambda x: x["pearson_r"])[:5]:
    print(row)

print("\nOutput:", OUTPUT)
print("Report:", REPORT)
print("GPU used: False")
