"""
Scans figures/surrogate_results/<region>/<country>.csv and writes a summary.

Each row is one (province, sign, tlag, rlag) test.
  significant_both  = shuffling rain+temp together kills the signal -> real
  significant_rain  = shuffling rain alone kills it  -> rain needed
  significant_tmean = shuffling temp alone kills it  -> temp needed
  "all three"       = all of the above true at once

sign is the regulation type as (TMEAN, RAINFALL). + promotes, - suppresses.
A province is "usable" if at least one of its combos passes both. Its dominant
type is the sign of its strongest passing combo (biggest best_sk). If more than
one sign passes for a province we count it as "conflicting".

Writes SUMMARY.txt + country_summary.csv + province_summary.csv into the results dir.
"""
import glob
import os
from collections import Counter

import pandas as pd

RESULTS_DIR = "figures/surrogate_results"
SIGNS = ["(+,+)", "(+,-)", "(-,+)", "(-,-)"]


def load_all():
    frames = []
    for path in sorted(glob.glob(f"{RESULTS_DIR}/*/*.csv")):
        df = pd.read_csv(path)
        df["region"] = os.path.basename(os.path.dirname(path)).replace("_", " ")
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    for c in ["significant_both", "significant_rain", "significant_tmean"]:
        df[c] = df[c].astype(str).str.strip().str.lower() == "true"
    # a combo only counts as a real regulation type if shuffling both together
    # kills it AND at least one driver matters on its own. "both passes but
    # rain+temp individually fail" (pass/fail/fail) is not counted.
    df["passes"] = df["significant_both"] & (df["significant_rain"] | df["significant_tmean"])
    df["all_three"] = df["significant_both"] & df["significant_rain"] & df["significant_tmean"]
    df["both_only"] = df["significant_both"] & ~df["significant_rain"] & ~df["significant_tmean"]
    return df


def summarize_provinces(df, pass_col="passes"):
    """pass_col picks which combos count: 'passes' (both + >=1 driver) or
    'all_three' (both + rain + temp all significant)."""
    rows = []
    for (region, country, prov), g in df.groupby(["region", "country", "province"]):
        passing = g[g[pass_col]]
        signs = sorted(passing["sign"].unique())
        if len(signs) > 0:
            best = passing.loc[passing["best_sk"].idxmax()]
            dom, sk = best["sign"], round(float(best["best_sk"]), 4)
        else:
            dom, sk = "", ""
        rows.append({
            "region": region, "country": country, "province": prov,
            "combos_tested": len(g),
            "usable": len(signs) > 0,
            "pass_all_three": bool(g["all_three"].any()),
            "dominant_type": dom,
            "best_sk": sk,
            "n_types_passing": len(signs),
            "conflicting": len(signs) > 1,
            "types_passing": "|".join(signs),
        })
    return pd.DataFrame(rows)


def summarize_countries(prov):
    rows = []
    for (region, country), g in prov.groupby(["region", "country"]):
        u = g[g["usable"]]
        counts = Counter(u["dominant_type"])
        if counts:
            dom, dom_n = counts.most_common(1)[0]
        else:
            dom, dom_n = "", 0
        rows.append({
            "region": region, "country": country,
            "provinces": len(g),
            "usable": int(g["usable"].sum()),
            "all_three": int(g["pass_all_three"].sum()),
            "conflicting": int(g["conflicting"].sum()),
            "clean_single_type": int((g["usable"] & ~g["conflicting"]).sum()),
            "dominant_type": dom,
            "dominant_agree_pct": round(100 * dom_n / len(u), 0) if len(u) else 0,
            "type_spread": " ".join(f"{s}:{counts[s]}" for s in SIGNS if counts.get(s)),
        })
    return pd.DataFrame(rows).sort_values("usable", ascending=False).reset_index(drop=True)


def write_summary(df, prov, country, country3):
    out = []
    p = out.append

    n_prov = len(prov)
    usable = prov[prov["usable"]]
    n_usable = len(usable)
    n_conflict = int(prov["conflicting"].sum())
    n_clean = n_usable - n_conflict

    p("surrogate results - summary")
    p("(run summarize_surrogate_results.py to regenerate)")
    p("")
    p("what counts as a real regulation type (a combo 'passes'):")
    p("  shuffling rain+temp together kills the signal (both), AND at least one")
    p("  of rain/temp also kills it on its own. a combo where both passes but")
    p("  rain and temp individually fail (pass/fail/fail) does NOT count.")
    p("  all three   = both + rain + temp all kill it (strongest)")
    p("  usable      = a province with at least one passing combo")
    p("  conflicting = more than one regulation type (sign) passes for that province")
    p("  sign order is (TMEAN, RAINFALL). + promotes cases, - suppresses.")
    p("")
    p("overall")
    p(f"  countries: {len(country)}   provinces tested: {n_prov}   total test rows: {len(df)}")
    p(f"  rows that pass (both + >=1 driver): {int(df['passes'].sum())} of {len(df)} "
      f"({100*df['passes'].mean():.0f}%)")
    p(f"  rows passing all three: {int(df['all_three'].sum())} "
      f"({100*df['all_three'].mean():.0f}%)")
    p(f"  rows excluded as both-only (pass/fail/fail): {int(df['both_only'].sum())}")
    p(f"  usable provinces: {n_usable} of {n_prov} ({100*n_usable/n_prov:.0f}%)")
    p(f"    - {n_clean} have ONE clean regulation type")
    p(f"    - {n_conflict} are conflicting (more than one type passes)")
    p(f"  provinces with a pass-all-three combo: {int(prov['pass_all_three'].sum())}")
    p("")
    p("  dominant type across usable provinces:")
    dom_counts = Counter(usable["dominant_type"])
    for s in SIGNS:
        if dom_counts.get(s):
            p(f"    {s}: {dom_counts[s]}")
    p("")
    p("by country")
    p("")
    p("what each column means:")
    p("  provinces = provinces tested in this country")
    p("  usable    = provinces that are usable (definition changes per table below)")
    p("  clean     = usable provinces with ONE clear regulation type")
    p("  mixed     = usable provinces where more than one type passes")
    p("  all_three = provinces with a pass-all-three combo")
    p("  dominant  = dominant regulation type (sign of the strongest passing combo)")
    p("  agree     = % of usable provinces that agree with the dominant type")
    p("  (region + full per-type breakdown are in country_summary.csv)")
    p("  (LAO_PDR = Lao People's Democratic Republic)")

    def short(name):
        return "LAO_PDR" if name == "LAO_PEOPLES_DEMOCRATIC_REPUBLIC" else name

    cw = max(len(short(c)) for c in country["country"]) + 2

    def render(country_df):
        p(f"  {'country':<{cw}}{'provinces':>10}{'usable':>7}{'clean':>6}"
          f"{'mixed':>6}{'all_three':>11}{'dominant':>9}{'agree':>6}")
        for _, r in country_df.iterrows():
            agree = f"{r['dominant_agree_pct']:.0f}%"
            p(f"  {short(r['country']):<{cw}}{r['provinces']:>10}{r['usable']:>7}"
              f"{r['clean_single_type']:>6}{r['conflicting']:>6}{r['all_three']:>11}"
              f"{r['dominant_type'] or '-':>9}{agree:>6}")

    p("")
    p("TABLE 1 - usable = has >=1 combo that passes (both + at least one driver)")
    p("(sorted by usable provinces)")
    p("")
    render(country)
    p("")
    p("note: a high 'mixed' count means many provinces pass under several")
    p("regulation types, so the dominant type is less trustworthy for those. the")
    p("countries with lots of 'clean' provinces are the safest to map.")
    p("")
    p("=" * 72)
    p("")
    p("TABLE 2 - stricter: usable = has >=1 combo that passes ALL THREE")
    p("(both + rain + temp all significant). same columns; clean/mixed recomputed")
    p("over only the all-three combos. sorted by usable provinces.")
    p("")
    render(country3)
    p("")
    p("compare tables 1 vs 2: countries whose 'clean' count barely drops have a")
    p("robust dominant type; those that lose most usable/clean provinces under the")
    p("stricter rule were relying on weaker (both + single driver) evidence.")
    return "\n".join(out)


def main():
    df = load_all()
    prov = summarize_provinces(df, "passes")
    country = summarize_countries(prov)
    prov3 = summarize_provinces(df, "all_three")
    country3 = summarize_countries(prov3)

    text = write_summary(df, prov, country, country3)
    with open(f"{RESULTS_DIR}/SUMMARY.txt", "w") as f:
        f.write(text)
    country.to_csv(f"{RESULTS_DIR}/country_summary.csv", index=False)
    country3.to_csv(f"{RESULTS_DIR}/country_summary_all_three.csv", index=False)
    prov[prov["usable"]].to_csv(f"{RESULTS_DIR}/province_summary.csv", index=False)

    print(text)
    print(f"\nwrote SUMMARY.txt, country_summary.csv, province_summary.csv into {RESULTS_DIR}")


if __name__ == "__main__":
    main()
