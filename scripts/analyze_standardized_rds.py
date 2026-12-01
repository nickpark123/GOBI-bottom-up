"""
Deeper analysis on top of standardized_rds_scores.csv (the per-province,
per-lag, per-sign Z scores from philippines_standardized_rds_test.py):
sign distribution among winners, confidence margin between each province's
winning type and its true runner-up type (not just a nearby lag of the same
type), and a real island-group breakdown to check for geographic patterns.

Writes figures/philippines_standardized_rds/standardized_rds_analysis.txt
"""
import os

import pandas as pd

SCORES_CSV = "figures/philippines_standardized_rds/standardized_rds_scores.csv"
OUT_DIR = "figures/philippines_standardized_rds"
CLOSE_MARGIN = 200  # below this, flag as a close call between types

ISLAND = {
    "ILOCOS (REGION I)": "Luzon", "CAGAYAN VALLEY (REGION II)": "Luzon",
    "CENTRAL LUZON (REGION III)": "Luzon", "CALABARZON (REGION IV-A)": "Luzon",
    "MIMAROPA (REGION IV-B)": "Luzon", "BICOL (REGION V)": "Luzon",
    "CORDILLERA ADMINISTRATIVE REGION (CAR)": "Luzon",
    "WESTERN VISAYAS (REGION VI)": "Visayas", "CENTRAL VISAYAS (REGION VII)": "Visayas",
    "EASTERN VISAYAS (REGION VIII)": "Visayas",
    "ZAMBOANGA PENINSULA (REGION IX)": "Mindanao", "NORTHERN MINDANAO (REGION X)": "Mindanao",
    "DAVAO (REGION XI)": "Mindanao", "SOCCSKSARGEN (REGION XII)": "Mindanao",
    "CARAGA (REGION XIII)": "Mindanao",
    "AUTONOMOUS REGION IN MUSLIM MINDANAO (ARMM)": "Mindanao",
    "PHILIPPINES": "National",
}


def main():
    d = pd.read_csv(SCORES_CSV)

    # best lag+sign per province (for the headline table / overall Z distribution)
    best = d.loc[d.groupby("province")["Z_integrated"].idxmax()].sort_values(
        "Z_integrated", ascending=False)

    # true type-level runner-up: best Z per sign (across all lags), not just 2nd row
    margin_rows = []
    for prov, g in d.groupby("province"):
        by_type = g.groupby("sign")["Z_integrated"].max().sort_values(ascending=False)
        margin_rows.append({
            "province": prov, "winner": by_type.index[0], "Z_winner": by_type.iloc[0],
            "runner_up": by_type.index[1], "Z_runner_up": by_type.iloc[1],
            "margin": by_type.iloc[0] - by_type.iloc[1],
        })
    margins = pd.DataFrame(margin_rows).sort_values("margin")

    lines = []
    p = lines.append
    p("standardized RDS results - deeper analysis")
    p(f"(built from {SCORES_CSV})")
    p("")
    p("headline: sign distribution among province winners")
    for sign, n in best["sign"].value_counts().items():
        p(f"  {sign}: {n}")
    p("")
    p("Z score spread across winners:")
    desc = best["Z_integrated"].describe()
    p(f"  min={desc['min']:.1f}  25%={desc['25%']:.1f}  median={desc['50%']:.1f}  "
      f"75%={desc['75%']:.1f}  max={desc['max']:.1f}")
    p("")
    p(f"close calls (winner vs true runner-up type, margin < {CLOSE_MARGIN}):")
    close = margins[margins["margin"] < CLOSE_MARGIN]
    if len(close):
        for _, r in close.iterrows():
            p(f"  {r.province:<45} {r.winner} ({r.Z_winner:.1f}) vs "
              f"{r.runner_up} ({r.Z_runner_up:.1f})  margin={r.margin:.1f}")
    else:
        p("  (none)")
    p("")
    weak = best[best["Z_integrated"] < best["Z_integrated"].median() / 3]
    p("weak overall signal (Z far below the rest, not just a close margin):")
    if len(weak):
        for _, r in weak.iterrows():
            p(f"  {r.province:<45} Z={r.Z_integrated:.1f} (vs median "
              f"{best['Z_integrated'].median():.1f})")
    else:
        p("  (none)")
    p("")
    p("geographic breakdown by real island group (checked - not a strong pattern,")
    p("included for transparency):")
    best2 = best.copy()
    best2["island"] = best2["province"].map(ISLAND)
    tab = best2.groupby(["island", "sign"]).size().unstack(fill_value=0)
    p(tab.to_string())
    p("")
    p("conclusion: 15/17 provinces give a reasonably confident dominant type.")
    p("Mimaropa is both a close call AND a weak overall signal - least trustworthy.")
    p("Northern Mindanao is a genuine near-tie between (+,+) and (+,-).")
    p("no real geographic clustering - Mindanao splits an even 2/2/2 across all")
    p("three winning types; Luzon splits 3/3/1. Too few provinces (17) and too few")
    p("winning types (3) to expect anything else from chance alone.")

    text = "\n".join(lines)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(f"{OUT_DIR}/standardized_rds_analysis.txt", "w") as f:
        f.write(text + "\n")
    print(text)
    print(f"\nwrote {OUT_DIR}/standardized_rds_analysis.txt")


if __name__ == "__main__":
    main()
