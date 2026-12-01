"""
Slide visual: the ORIGINAL regulation-type map (same fill colors as the
regular renders), with one addition - provinces with NO signal at all
(status == "none", fill == WHITE) get a bold red outline drawn on top, so
you can drop this in to swap the plain map on a slide without changing any
of the existing color coding, just adding the highlight border.

Usage:
    python slide_assets/render_no_signal_border.py "Southeast Asia"
    python slide_assets/render_no_signal_border.py "South America"
    python slide_assets/render_no_signal_border.py "South America" --rule both

Writes into slide_assets/: <Region>_no_signal_border.png
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import matplotlib.pyplot as plt
import pandas as pd
import render_regulation_maps as rrm

OUT_DIR = os.path.dirname(__file__)
HIGHLIGHT_COLOR = "#e63946"
HIGHLIGHT_WIDTH = 1.2

# per-region opt-outs from the border highlight - e.g. South America's no-signal
# provinces form two separate visual clusters up north (Venezuela = "top",
# Ecuador/Peru/Colombia-Amazonas = "left"); only the left one should be
# outlined on the slide, so the top one is excluded here. None as the
# province means "exclude the whole country".
EXCLUDE_BORDER = {
    "South America": {
        ("VENEZUELA", None), ("COLOMBIA", "RISARALDA"),
        ("BOLIVIA", None), ("URUGUAY", None), ("BRAZIL", "PERNAMBUCO"),
        ("BRAZIL", "SANTA CATARINA"), ("BRAZIL", "RIO GRANDE DO SUL"),
    },
}


def excluded(region, country, province):
    excl = EXCLUDE_BORDER.get(region, set())
    return (country, None) in excl or (country, province) in excl


def render_region_with_border(region, prov_csv, out_dir):
    d = pd.read_csv(prov_csv)
    region_df = d[d["region"] == region]
    if region_df.empty:
        print(f"  no rows for region '{region}' in {prov_csv}")
        return None
    gdf = rrm.build_gdf(region_df)
    context = rrm.build_context_gdf(region_df)
    if gdf.empty and context.empty:
        print(f"  no plottable geometry for '{region}' (no boundary matches)")
        return None

    no_signal = gdf[gdf["color"] == rrm.FILL["WHITE"]]
    no_signal = no_signal[~no_signal.apply(
        lambda r: excluded(region, r["country"], r["province"]), axis=1)]

    # some countries have BOTH a country-level "no signal" row (the whole
    # nation tested as one aggregate) AND separate per-province rows (which
    # may have real signal, e.g. Ecuador: country-level = none, but El Oro/
    # Manabi = mapped). Bordering the ADM0 shape in that case draws a giant
    # loop around provinces that do have signal, and doubles up with the
    # specific no-signal province's own outline right where they meet -
    # so skip the ADM0 border whenever province-level rows exist too.
    multi_row_countries = set(region_df["country"].value_counts()[
        region_df["country"].value_counts() > 1].index)
    no_signal = no_signal[~(no_signal["is_adm0"] & no_signal["country"].isin(multi_row_countries))]

    context = context.copy()
    context["max_dim"] = context["geometry"].apply(
        lambda g: max(g.bounds[2] - g.bounds[0], g.bounds[3] - g.bounds[1]))
    small = sorted(context[context["max_dim"] < rrm.SMALL_MAX_DIM]["country"])

    n_insets = len(small)
    fig = plt.figure(figsize=(10, 8 + (2.2 if n_insets else 0)))
    if n_insets:
        ax = fig.add_axes([0.05, 0.22, 0.9, 0.73])
    else:
        ax = fig.add_axes([0.05, 0.05, 0.9, 0.9])

    main_context = context[~context["country"].isin(small)]
    main_gdf = gdf[~gdf["country"].isin(small)]
    rrm.plot_layers(ax, main_context, main_gdf)
    main_no_signal = no_signal[~no_signal["country"].isin(small)]
    if len(main_no_signal):
        main_no_signal.plot(ax=ax, facecolor="none", edgecolor=HIGHLIGHT_COLOR,
                             linewidth=HIGHLIGHT_WIDTH)
    ax.set_title(region, fontsize=14)
    ax.set_axis_off()

    for i, country in enumerate(small):
        left = 0.03 + i * (0.94 / n_insets)
        iax = fig.add_axes([left, 0.02, 0.94 / n_insets - 0.02, 0.16])
        c_ctx = context[context["country"] == country]
        c_gdf = gdf[gdf["country"] == country]
        rrm.plot_layers(iax, c_ctx, c_gdf, label=False)
        c_no_signal = no_signal[no_signal["country"] == country]
        if len(c_no_signal):
            c_no_signal.plot(ax=iax, facecolor="none", edgecolor=HIGHLIGHT_COLOR,
                              linewidth=HIGHLIGHT_WIDTH)
        minx, miny, maxx, maxy = c_ctx.iloc[0]["geometry"].bounds
        pad_x, pad_y = (maxx - minx) * 0.15 + 1e-3, (maxy - miny) * 0.15 + 1e-3
        iax.set_xlim(minx - pad_x, maxx + pad_x)
        iax.set_ylim(miny - pad_y, maxy + pad_y)
        iax.set_title(rrm.display_name(country), fontsize=8)
        iax.set_axis_off()

    os.makedirs(out_dir, exist_ok=True)
    out_path = f"{out_dir}/{region.replace(' ', '_')}_no_signal_border.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"  wrote {out_path}  ({len(gdf)} polygons, {len(no_signal)} no-signal outlined"
          f"{', insets: ' + ', '.join(small) if small else ''})")
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("region", help='e.g. "South America" (quote it)')
    ap.add_argument("--rule", choices=["all_three", "both"], default="all_three")
    args = ap.parse_args()

    map_dir = rrm.MAP_DIRS[args.rule]
    prov_csv = f"{map_dir}/province_map.csv"
    render_region_with_border(args.region, prov_csv, OUT_DIR)


if __name__ == "__main__":
    main()
