"""
Build a province-level regulation-type map from RAW S(k) results, BEFORE any
surrogate shuffle-test significance testing is applied.

figures/sk_lag_all_passing.csv (written by sk_lag_analysis.py) already only
contains (province, sign, lag) combos that cleared the S(k) fit threshold
(SK_THRESHOLD=0.85) - that's a data-quality prefilter, not a significance
test. The actual significance test (does shuffling rain/temp/both destroy the
signal?) happens later, in surrogate_all_passing.py, and is what
build_map_data.py's "mapped/conflicting/none" status is based on.

This script skips that step entirely: for each province it just takes the
single (sign, lag) combo with the highest S(k) among everything that passed
the S(k) threshold - i.e. the "best guess" regulation type with zero
robustness checking. Every province in the output is "mapped"; there is no
conflicting/none status because no significance test was run to produce one.

Outputs figures/regulation_maps_presig/province_map.csv in the same schema as
build_map_data.py's output, so render_world_map.py can draw it unchanged.

Usage:
    python scripts/build_presig_map_data.py
"""
import os

import pandas as pd

from build_map_data import COLOR, add_boundaries, load_adm1_names, norm

SK_CSV = "figures/sk_lag_all_passing.csv"
OUT_DIR = "figures/regulation_maps_presig"


def classify_top(df):
    rows = []
    for (region, country, prov), g in df.groupby(["region", "country", "province"]):
        best = g.loc[g["sk"].idxmax()]
        rain_eff, temp_eff, color = COLOR[best["sign"]]
        rows.append({
            "region": region, "country": country, "province": prov,
            "is_country_level": norm(prov) == norm(country),
            "status": "mapped", "color": color, "sign": best["sign"],
            "rain_effect": rain_eff, "temp_effect": temp_eff,
            "tauR": int(best["rlag"]), "tauT": int(best["tlag"]),
            "lag_label": f"({int(best['rlag'])},{int(best['tlag'])})",
            "passing_types": best["sign"],
        })
    return pd.DataFrame(rows)


def main():
    df = pd.read_csv(SK_CSV)
    prov = classify_top(df)
    prov = add_boundaries(prov, load_adm1_names())

    os.makedirs(OUT_DIR, exist_ok=True)
    cols = ["region", "country", "province", "is_country_level", "status", "color",
            "sign", "rain_effect", "temp_effect", "tauR", "tauT", "lag_label",
            "passing_types", "boundary_name", "match", "match_score"]
    out_path = f"{OUT_DIR}/province_map.csv"
    prov.sort_values(["region", "country", "province"])[cols].to_csv(out_path, index=False)
    print(f"wrote {out_path} ({len(prov)} provinces, all 'mapped' - "
          f"top S(k) combo only, no significance testing)")


if __name__ == "__main__":
    main()
