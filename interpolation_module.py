import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.fft import fft, ifft
from scipy.ndimage import gaussian_filter1d
import os


# ==============================
# Load data
# ==============================
def load_data(csv_path):
    df = pd.read_csv(csv_path)

    t = np.arange(1, len(df) + 1)
    y = df.values

    var_names = list(df.columns)

    print(f"\nNumber of variables: {y.shape[1]}")
    print(f"Variables: {var_names}")

    return t, y, var_names


# ==============================
# Interpolation methods
# ==============================
def interpolate_linear(t, y, t_fit):
    f = interp1d(t, y, axis=0, kind='linear', fill_value="extrapolate")
    return f(t_fit)


def interpolate_spline(t, y, t_fit):
    f = interp1d(t, y, axis=0, kind='cubic', fill_value="extrapolate")
    return f(t_fit)


def interpolate_fourier(y_interp, order):
    y_fit = np.zeros_like(y_interp)
    for i in range(y_interp.shape[1]):
        Y = fft(y_interp[:, i])
        Y[order:-order] = 0
        y_fit[:, i] = np.real(ifft(Y))
    return y_fit


def interpolate_gaussian(t, y, t_fit, sigma):
    f = interp1d(t, y, axis=0, kind='linear', fill_value="extrapolate")
    y_interp = f(t_fit)

    y_smooth = np.zeros_like(y_interp)
    for i in range(y_interp.shape[1]):
        y_smooth[:, i] = gaussian_filter1d(y_interp[:, i], sigma=sigma)

    return y_smooth


# ==============================
# RMSE
# ==============================
def compute_rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


# ==============================
# Callable API
# ==============================
def run(csv_path, time_interval, out_dir="interpolation_results",  # change: removed overlapping_ratio and window_size_ori params
        force_method=None):
    """
    force_method: if given (e.g. "fourier_3", "gaussian_6", "spline", "linear"),
    skip the 16-method selection loop and apply that method directly. Pass the
    value returned by a prior real-data run to avoid redundant work in surrogates.
    """
    t, y, var_names = load_data(csv_path)
    num_component = y.shape[1]
    t_fit = np.linspace(1, t[-1], int(len(t) / time_interval))

    if force_method is not None:
        if force_method.startswith("fourier"):
            order  = int(force_method.split("_")[1])
            best_y = interpolate_fourier(interpolate_linear(t, y, t_fit), order)
        elif force_method.startswith("gaussian"):
            sigma  = int(force_method.split("_")[1])
            best_y = interpolate_gaussian(t, y, t_fit, sigma)
        elif force_method == "spline":
            best_y = interpolate_spline(t, y, t_fit)
        else:  # linear
            best_y = interpolate_linear(t, y, t_fit)
        best_key   = force_method
        best_param = int(force_method.split("_")[1]) if "_" in force_method else None
    else:
        results = {}
        y_base = interpolate_linear(t, y, t_fit)
        results["linear"] = (compute_rmse(y, interpolate_linear(t_fit, y_base, t)), y_base, None)

        y_spline = interpolate_spline(t, y, t_fit)
        results["spline"] = (compute_rmse(y, interpolate_spline(t_fit, y_spline, t)), y_spline, None)

        for order in range(1, 9):
            y_f = interpolate_fourier(y_base, order)
            results[f"fourier_{order}"] = (compute_rmse(y, interpolate_linear(t_fit, y_f, t)), y_f, order)

        for sigma in [1, 2, 4, 6, 8, 10]:
            y_g = interpolate_gaussian(t, y, t_fit, sigma)
            results[f"gaussian_{sigma}"] = (compute_rmse(y, interpolate_linear(t_fit, y_g, t)), y_g, sigma)

        print("\nRMSE Results:")
        for method, (rmse, _, _) in results.items():
            print(f"  {method}: {rmse:.5f}")

        best_key = min(results, key=lambda k: results[k][0])
        best_rmse, best_y, best_param = results[best_key]

        if "fourier" in best_key:
            print(f"\nBest: Fourier (order={best_param}), RMSE={best_rmse:.5f}")
        elif "gaussian" in best_key:
            print(f"\nBest: Gaussian (sigma={best_param}), RMSE={best_rmse:.5f}")
        else:
            print(f"\nBest: {best_key}, RMSE={best_rmse:.5f}")

    y_norm = best_y.copy()  # change: normalize once over the full series instead of per window
    for i in range(num_component):
        lo, hi = y_norm[:, i].min(), y_norm[:, i].max()
        y_norm[:, i] = (y_norm[:, i] - lo) / (hi - lo) if hi > lo else 0.0

    print(f"\nTime points after interpolation: {len(t_fit)}")

    region_name = os.path.basename(csv_path).replace(".csv", "")
    os.makedirs(out_dir, exist_ok=True)
    save_path = os.path.join(out_dir, f"{region_name}_interp.npz")

    np.savez(  # change : saves y_norm instead of y_total (list of window segments)
        save_path,
        t=t, y=y, t_fit=t_fit, y_fit=best_y, y_norm=y_norm,
        method=best_key, param=best_param,
        var_names=np.array(var_names),
    )
    print(f"\nSaved interpolation results to: {save_path}")
    return save_path


# ==============================
# Interactive entry point
# ==============================
def main():
    print("=== Interpolation Script ===")
    csv_path      = input("Enter path to CSV file: ")
    time_interval = float(input("Enter time interval (e.g., 0.1): "))
    run(csv_path, time_interval)


# ==============================
# Run script
# ==============================
if __name__ == "__main__":
    main()