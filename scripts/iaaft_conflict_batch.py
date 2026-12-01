"""
For conflicting provinces (loose "both-pass" rule) across a few countries,
rerun the both-shuffle surrogate test on EACH competing regulation type using
IAAFT surrogates, and compare against the plain-random-shuffle p-value already
on record from surrogate_all_passing.py.

Writes into figures/iaaft_conflict_check/:
    iaaft_conflict_results.txt              summary table + interpretation
    iaaft_conflict_results.csv              same data, machine-readable
    <country>_<province>_iaaft_null.png      one panel per competing type
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from all_countries import get_province_df
from surrogate_test2 import run_pipeline
from surrogate_iaaft import iaaft
from delay_utils import apply_raw_delay

SIGN = ["(+,+)", "(+,-)", "(-,+)", "(-,-)"]
N = 200
OUT_DIR = "figures/iaaft_conflict_check"

# (region_folder, country, data_csv, province, [(sign, tlag, rlag), ...])
# each province's cells are its competing ("conflicting") regulation types
# under the loose both-pass rule, picked as each type's best-scoring cell.
CASES = [
    ("Caribbean", "DOMINICAN_REPUBLIC",
     "Time_series/Caribbean/DOMINICAN_REPUBLIC/data.csv", "AZUA",
     [("(-,+)", 3, 0), ("(+,+)", 0, 0)]),
    ("Southeast_Asia", "THAILAND",
     "Time_series/Southeast Asia/THAILAND/data.csv", "BANGKOK",
     [("(+,+)", 0, 1), ("(+,-)", 3, 3)]),
    ("South_America", "BRAZIL",
     "Time_series/South America/BRAZIL/data.csv", "MARANHAO",
     [("(-,-)", 0, 3), ("(+,+)", 3, 0)]),
]


def pidx(names, pairs):
    cc = names.index("y4_CASES")
    drv = {names.index("y1_TMEAN"), names.index("y2_RAINFALL")}
    return next(i for i, (a, b) in enumerate(pairs) if b == cc and set(a) == drv)


def plain_shuffle_p(region_folder, country, province, sign, tlag, rlag):
    df = pd.read_csv(f"figures/surrogate_results/{region_folder}/{country}.csv")
    row = df[(df.province == province) & (df.sign == sign) &
             (df.tlag == tlag) & (df.rlag == rlag)]
    return float(row["p_both"].iloc[0])


def run_case(region_folder, country, data_csv, province, cells):
    base_df = get_province_df(data_csv, province)[0]
    fig, axes = plt.subplots(1, len(cells), figsize=(6 * len(cells), 4.5))
    if len(cells) == 1:
        axes = [axes]
    rows = []

    for ax, (sign, tlag, rlag) in zip(axes, cells):
        d = apply_raw_delay(base_df, rlag, tlag)  # (df, tau_R, tau_T)
        S_real, thres_S, names, pairs, _, method = run_pipeline(d)
        pi = pidx(names, pairs)
        s_idx = SIGN.index(sign)
        real_final = float(S_real[pi, s_idx, -1])

        r0 = d["y2_RAINFALL"].values.copy()
        t0 = d["y1_TMEAN"].values.copy()
        null = np.zeros(N)
        for i in range(N):
            su = d.copy()
            su["y2_RAINFALL"] = iaaft(r0)
            su["y1_TMEAN"] = iaaft(t0)
            Sn, _, _, _, _, _ = run_pipeline(su, force_method=method, silent=True)
            null[i] = Sn[pi, s_idx, -1]

        p_iaaft = (1 + np.sum(null >= real_final)) / (1 + N)
        p_plain = plain_shuffle_p(region_folder, country, province, sign, tlag, rlag)
        skew = float(stats.skew(null))

        rows.append({
            "region": region_folder.replace("_", " "), "country": country,
            "province": province, "sign": sign, "tlag": tlag, "rlag": rlag,
            "real_final_sk": real_final, "p_plain_shuffle": p_plain,
            "p_iaaft": p_iaaft, "null_mean": float(null.mean()),
            "null_std": float(null.std()), "skew": skew,
        })

        ax.hist(null, bins=25, color="steelblue", alpha=0.75, edgecolor="white")
        ax.axvline(real_final, color="crimson", linewidth=2,
                   label=f"real={real_final:.3f}")
        ax.set_title(f"{sign}  lag(tauR={rlag},tauT={tlag})\n"
                     f"p_plain={p_plain:.3f}  p_iaaft={p_iaaft:.3f}  skew={skew:.2f}",
                     fontsize=10)
        ax.set_xlabel("final S(k) under IAAFT null (both shuffled)")
        ax.legend(fontsize=8)

    fig.suptitle(f"{country} / {province} - competing regulation types", fontsize=12)
    plt.tight_layout()
    out_png = f"{OUT_DIR}/{country}_{province.replace(' ', '_')}_iaaft_null.png"
    fig.savefig(out_png, dpi=140)
    plt.close(fig)
    return rows, out_png


def write_report(all_rows, pngs):
    lines = []
    p = lines.append
    p("IAAFT vs plain-shuffle check on conflicting provinces (loose both-pass rule)")
    p(f"N surrogates per test = {N}")
    p("")
    p("what this checks: each of these provinces has >1 regulation type that")
    p("passes the both-shuffle test under plain random permutation (the pipeline's")
    p("default null). Plain shuffle destroys ALL structure in rain/temp, including")
    p("their normal seasonal rhythm - a weak null. IAAFT instead keeps each")
    p("variable's amplitude distribution + power spectrum and only re-times it, so")
    p("a shuffled rainy season still looks like a plausible rainy season - a much")
    p("stricter, more realistic null. If a competing type only survives under")
    p("plain shuffle but fails under IAAFT, that type's significance was likely an")
    p("artifact of a too-easy null, not a real regulation effect.")
    p("")
    p(f"{'country':<20}{'province':<14}{'sign':<8}{'lag(tR,tT)':<12}"
      f"{'real_sk':>9}{'p_plain':>9}{'p_iaaft':>9}{'skew':>7}")
    for r in all_rows:
        lag = f"({r['tlag']},{r['rlag']})"
        p(f"{r['country']:<20}{r['province']:<14}{r['sign']:<8}{lag:<12}"
          f"{r['real_final_sk']:>9.3f}{r['p_plain_shuffle']:>9.3f}"
          f"{r['p_iaaft']:>9.3f}{r['skew']:>7.2f}")
    p("")
    p("by province:")
    seen = set()
    for r in all_rows:
        key = (r["country"], r["province"])
        if key in seen:
            continue
        seen.add(key)
        rows = [x for x in all_rows if (x["country"], x["province"]) == key]
        both_hold = all(x["p_iaaft"] < 0.05 for x in rows)
        verdict = ("both competing types still significant under IAAFT -> "
                   "conflict looks REAL, not a null-choice artifact") if both_hold else (
                   "at least one competing type FAILS under IAAFT -> "
                   "conflict may be partly a plain-shuffle-null artifact")
        p(f"  {key[0]} / {key[1]}: {verdict}")
    p("")
    p("note on null shape: skew values near 0 don't mean these are normal nulls -")
    p("see the PNGs. several are U-shaped/bimodal (piling up near both S(k) ends")
    p("rather than a single central hump). p-values above are direct empirical")
    p("tail counts, which stay valid regardless of that shape.")
    p("")
    p("images:")
    for png in pngs:
        p(f"  {os.path.basename(png)}")

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(f"{OUT_DIR}/iaaft_conflict_results.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    all_rows = []
    pngs = []
    for region_folder, country, data_csv, province, cells in CASES:
        print(f"=== {country} / {province} ===")
        rows, png = run_case(region_folder, country, data_csv, province, cells)
        all_rows += rows
        pngs.append(png)
    write_report(all_rows, pngs)
    pd.DataFrame(all_rows).to_csv(f"{OUT_DIR}/iaaft_conflict_results.csv", index=False)
    print(f"\nwrote results into {OUT_DIR}/")


if __name__ == "__main__":
    main()
