"""
For every usable province: how many of the 4 possible regulation types were
candidates BEFORE surrogate testing (i.e. had a real S(k) strong enough to
even get tested, from figures/surrogate_results/), and how many survived
AFTER the surrogate significance test? Then, for the conflicting ones (>1
type survived), checks for the same "1 real driver + 1 fluke" signature found
in the synthetic 1D-regulation test (see synthetic_1d_regulation_test.py): if
a province's competing types all share the same sign on one driver (R or T)
and only differ on the other, that's consistent with one real driver plus a
spurious extra combo - not two genuinely competing mechanisms.

"before" is the same regardless of rule (it's just which signs had >=1 combo
clear the S(k) > 0.85 gate in sk_lag_analysis, upstream of any significance
test). "after" is computed for both rule sets:
    figures/regulation_maps/province_map.csv            strict (all three)
    figures/regulation_maps_both_pass/province_map.csv  loose (both-pass only)

Writes into figures/conflict_sign_overlap/:
    conflict_sign_overlap.txt   summary + interpretation
    conflict_sign_overlap.csv   per-province detail (before, after, fractions)
"""
import glob
import os
from collections import Counter

import pandas as pd

RESULTS_DIR = "figures/surrogate_results"
OUT_DIR = "figures/conflict_sign_overlap"
RULESETS = [
    ("strict (all three)", "figures/regulation_maps/province_map.csv"),
    ("loose (both-pass)", "figures/regulation_maps_both_pass/province_map.csv"),
]


def parse_types(s):
    return s.split("|")


def shares_a_sign(types):
    """True if every passing type has the same R-sign, or every one has the
    same T-sign (the synthetic test's spurious-conflict signature)."""
    r_signs = {t.strip("()").split(",")[0] for t in types}
    t_signs = {t.strip("()").split(",")[1] for t in types}
    return len(r_signs) == 1 or len(t_signs) == 1


def load_before_counts():
    """How many distinct regulation types (signs) had >=1 combo clear the
    S(k) > 0.85 gate and get surrogate-tested at all, per province - this is
    the same for both rule sets since it happens before either test."""
    frames = []
    for path in glob.glob(f"{RESULTS_DIR}/*/*.csv"):
        frames.append(pd.read_csv(path))
    raw = pd.concat(frames, ignore_index=True)
    before = (raw.groupby(["country", "province"])["sign"]
              .nunique().reset_index(name="n_types_before"))
    return before


def analyze(path, before):
    d = pd.read_csv(path)
    usable = d[d.status.isin(["mapped", "conflicting"])].copy()
    usable["types_list"] = usable["passing_types"].apply(parse_types)
    usable["n_types_after"] = usable["types_list"].apply(len)
    usable["frac_after"] = usable["n_types_after"] / 4
    usable["shares_sign"] = usable["types_list"].apply(
        lambda t: shares_a_sign(t) if len(t) > 1 else None)
    usable = usable.merge(before, on=["country", "province"], how="left")
    usable["frac_before"] = usable["n_types_before"] / 4
    usable["n_filtered_out"] = usable["n_types_before"] - usable["n_types_after"]
    return usable
 

def write_section(name, usable):
    lines = []
    p = lines.append
    conf = usable[usable.status == "conflicting"]
    n_all = len(usable)
    n_conf = len(conf)

    p(f"{name}")
    p(f"  usable provinces (passed >=1 type): {n_all}")
    p(f"  conflicting (passed >1 type): {n_conf}")
    p("")

    p("  regulation types out of 4 possible, BEFORE vs AFTER surrogate testing:")
    p(f"    before (cleared the S(k) > 0.85 gate): "
      f"avg {usable['n_types_before'].mean():.2f}/4 "
      f"({100*usable['frac_before'].mean():.0f}%)")
    p(f"    after  (also passed the surrogate test): "
      f"avg {usable['n_types_after'].mean():.2f}/4 "
      f"({100*usable['frac_after'].mean():.0f}%)")
    p(f"    surrogate testing filtered out {usable['n_filtered_out'].mean():.2f}/4 "
      f"types on average")
    p("")
    p("    before  (candidates going into the surrogate test):")
    counts_b = Counter(usable["n_types_before"])
    for k in sorted(counts_b):
        p(f"      {k}/4: {counts_b[k]} provinces ({100*counts_b[k]/n_all:.0f}%)")
    p("    after   (types that survived):")
    counts_a = Counter(usable["n_types_after"])
    for k in sorted(counts_a):
        p(f"      {k}/4: {counts_a[k]} provinces ({100*counts_a[k]/n_all:.0f}%)")
    p("")

    if n_conf == 0:
        p("  no conflicting provinces - nothing more to check")
        p("")
        return lines

    n_share = int(conf["shares_sign"].sum())
    p(f"  of the conflicting ones, share a sign (1 real driver + 1 fluke")
    p(f"  pattern from the synthetic test): {n_share}/{n_conf} "
      f"({100*n_share/n_conf:.0f}%)")
    p("")
    p("  examples that DON'T share a sign (genuinely different on both "
      "drivers):")
    not_sharing = conf[~conf["shares_sign"].astype(bool)]
    if len(not_sharing):
        for _, r in not_sharing.head(8).iterrows():
            p(f"    {r['country']:<22} {r['province']:<20} "
              f"before {r['n_types_before']}/4 -> after {r['n_types_after']}/4  "
              f"{r['passing_types']}")
    else:
        p("    (none - every conflicting province shares a sign)")
    p("")
    return lines


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    before = load_before_counts()

    lines = []
    p = lines.append
    p("how many regulation types survive surrogate testing (before vs after),")
    p("and do real conflicts look like the synthetic test's fake ones (share")
    p("a sign, differ on the other driver)?")
    p("")

    all_usable = []
    for name, path in RULESETS:
        usable = analyze(path, before)
        usable["ruleset"] = name
        all_usable.append(usable)
        lines += write_section(name, usable)
        lines.append("-" * 60)
        lines.append("")

    text = "\n".join(lines)
    with open(f"{OUT_DIR}/conflict_sign_overlap.txt", "w") as f:
        f.write(text)
    print(text)

    cols = ["ruleset", "region", "country", "province", "status",
            "n_types_before", "frac_before", "n_types_after", "frac_after",
            "n_filtered_out", "shares_sign", "passing_types"]
    out = pd.concat(all_usable, ignore_index=True)[cols]
    out.to_csv(f"{OUT_DIR}/conflict_sign_overlap.csv", index=False)
    print(f"wrote {OUT_DIR}/conflict_sign_overlap.txt")
    print(f"wrote {OUT_DIR}/conflict_sign_overlap.csv")


if __name__ == "__main__":
    main()
