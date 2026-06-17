import itertools

DELAY_GRID = list(itertools.product(range(4), repeat=2))  # 16 (τR, τT) combos


def apply_raw_delay(df, tau_R, tau_T,
                    rain_col="y2_RAINFALL",
                    tmean_col="y1_TMEAN"):
    """
    Shift raw monthly DataFrame for a given delay combo.
    Returns trimmed DataFrame of length T - max(τR, τT).

    Convention: driver at time (t - τ) pairs with cases at time t.
    So RAINFALL shifted by τR means rainfall τR months ago predicts current cases.
    """
    max_tau = max(tau_R, tau_T)
    T = len(df)

    # Base: cases start at max_tau (so all drivers have enough history)
    out = df.iloc[max_tau:].copy().reset_index(drop=True)

    # Overwrite driver columns with their lagged versions
    out[rain_col]  = df[rain_col].iloc[max_tau - tau_R : T - tau_R].values
    out[tmean_col] = df[tmean_col].iloc[max_tau - tau_T : T - tau_T].values

    return out
