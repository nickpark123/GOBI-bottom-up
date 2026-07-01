# processes all region CSVs that haven't been run through the pipeline yet
# uses the same parameters as the existing processed files

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
import os

TIME_INTERVAL = 0.1   # 10x upsampling (1 month = 10 interpolated pts)  # change: removed WINDOW_SIZE_ORI and WINDOW_STEP_ORI
TYPE_SELF     = -1    # negative self-regulation (dengue naturally declines)
P_DELTA       = 0.01
P_SURROGATE   = 0.001


def process_region(csv_path):
    df = pd.read_csv(csv_path)
    df = df.interpolate(method="linear").ffill().bfill()
    t = np.arange(1, len(df) + 1)
    y = df.values
    var_names = list(df.columns)
    num_component = y.shape[1]

    # spline interpolation to 10x density
    t_fit = np.linspace(1, t[-1], int(len(t) / TIME_INTERVAL))
    f = interp1d(t, y, axis=0, kind='cubic', fill_value="extrapolate")
    y_fit = f(t_fit)

    # noise level = mean squared residual between raw and fit-on-raw
    f_back = interp1d(t_fit, y_fit, axis=0, kind='linear', fill_value="extrapolate")
    noise_level = float(np.mean((y - f_back(t)) ** 2))

    # thresholds
    thres_S   = 0.9 - 0.05 * noise_level
    thres_TRS = 0.9 - 0.1  * noise_level
    thres_R   = 0.0
    max_D     = num_component - 1

    y_norm = y_fit.copy()  # change: normalize full series once instead of per-window; saves y_norm + t_fit instead of y_total
    for i in range(num_component):
        lo, hi = y_norm[:, i].min(), y_norm[:, i].max()
        y_norm[:, i] = (y_norm[:, i] - lo) / (hi - lo) if hi > lo else 0.0

    region_name = os.path.basename(csv_path).replace(".csv", "")

    os.makedirs("interpolation_results", exist_ok=True)
    np.savez(
        f"interpolation_results/{region_name}_interp.npz",
        t=t, y=y, t_fit=t_fit, y_fit=y_fit, y_norm=y_norm,
        method="spline", param=None,
        var_names=np.array(var_names)
    )

    os.makedirs("processed_data", exist_ok=True)
    np.savez(
        f"processed_data/{region_name}_with_options.npz",
        t=t, y=y, t_fit=t_fit, y_norm=y_norm,
        num_component=num_component,
        noise_level=noise_level, thres_R=thres_R,
        thres_S=thres_S, thres_TRS=thres_TRS,
        p_delta=P_DELTA, p_surrogate=P_SURROGATE,
        type_self=TYPE_SELF, max_D=max_D,
        var_names=np.array(var_names)
    )

    return region_name, len(t_fit), noise_level, thres_TRS


if __name__ == "__main__":
    already_done = {
        f.replace("_with_options.npz", "")
        for f in os.listdir("processed_data")
        if f.endswith("_with_options.npz")
    }

    csv_files = sorted([
        f for f in os.listdir("Time_series") if f.endswith(".csv")
    ])

    for csv_file in csv_files:
        region_name = csv_file.replace(".csv", "")
        if region_name in already_done:
            print(f"skip  {region_name}  (already processed)")
            continue
        name, n_pts, noise, thr = process_region(f"Time_series/{csv_file}")
        print(f"done  {name:35s}  T={n_pts}  noise={noise:.3f}  thres_TRS={thr:.3f}")
