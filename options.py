import numpy as np
import os


# ==============================
# Compute noise level from residuals
# ==============================
def compute_noise_level(t, y, t_fit, y_fit):
    from scipy.interpolate import interp1d

    interp_func = interp1d(t_fit, y_fit, axis=0, kind='linear', fill_value="extrapolate")
    y_fit_on_raw = interp_func(t)

    residuals = (y - y_fit_on_raw) ** 2

    # mean over time AND variables
    residual = np.mean(residuals)

    return residual


# ==============================
# Callable API
# ==============================
def run(interp_path, type_self, max_D=None, p_delta=0.01, p_surrogate=0.001,
        out_dir="processed_data"):
    if not os.path.exists(interp_path):
        print("File not found.")
        return None

    data = np.load(interp_path, allow_pickle=True)
    t, y      = data["t"], data["y"]
    t_fit     = data["t_fit"]
    y_fit     = data["y_fit"]
    y_norm    = data["y_norm"]    # change: load y_norm instead of y_total
    var_names = data["var_names"]

    num_component = y.shape[1]

    noise_level = compute_noise_level(t, y, t_fit, y_fit)
    thres_R   = 0
    thres_S   = 0.9 - 0.005 * noise_level
    thres_TRS = 0.9 - 0.01  * noise_level

    print(f"\nNoise level: {noise_level:.3f}  thres_S: {thres_S:.3f}  thres_TRS: {thres_TRS:.3f}")

    try:
        is_nan = np.isnan(float(type_self))
    except (TypeError, ValueError):
        is_nan = False
    natural_max_D  = num_component if is_nan else num_component - 1
    effective_max_D = natural_max_D if max_D is None else min(int(max_D), natural_max_D)

    print(f"max_D: {effective_max_D}")

    os.makedirs(out_dir, exist_ok=True)
    region_name = os.path.basename(interp_path).replace("_interp.npz", "")
    save_path   = os.path.join(out_dir, f"{region_name}_with_options.npz")

    np.savez(  # change: saves t_fit + y_norm instead of y_total + num_data
        save_path,
        t=t, y=y, t_fit=t_fit, y_norm=y_norm,
        num_component=num_component,
        noise_level=noise_level, thres_R=thres_R,
        thres_S=thres_S, thres_TRS=thres_TRS,
        p_delta=p_delta, p_surrogate=p_surrogate,
        type_self=type_self, max_D=effective_max_D,
        var_names=var_names,
    )
    print(f"\nSaved processed data to: {save_path}")
    return save_path


# ==============================
# Interactive entry point
# ==============================
def main():
    print("=== Prepare Options Script ===")

    file_path = input("Enter path to interpolation .npz file: ")
    p_delta     = float(input("Enter p_delta (default 0.01): ")     or 0.01)
    p_surrogate = float(input("Enter p_surrogate (default 0.001): ") or 0.001)

    type_self_input = input("Enter type_self (-1, 0, 1, or leave blank for NaN): ")
    type_self = np.nan if type_self_input.strip() == "" else int(type_self_input)

    run(file_path, type_self, max_D=None, p_delta=p_delta, p_surrogate=p_surrogate)


# ==============================
# Run
# ==============================
if __name__ == "__main__":
    main()