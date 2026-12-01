"""
Slide visual: a copy of one rendered region map, recolored to highlight ONLY
the "no signal" provinces (originally white) in bright red. Everything else
(any detected regulation type, and conflicting/grey provinces) is muted to a
single neutral grey, so red means one thing on this slide - it does NOT reuse
the normal RED = (+,+) meaning from the regular maps, since that would be
visually indistinguishable from "no signal" here.

Usage:
    python slide_assets/render_no_signal_highlight.py "Southeast Asia"
    python slide_assets/render_no_signal_highlight.py "Southeast Asia" --rule both

Writes into slide_assets/: <Region>_no_signal_highlight.png
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import pandas as pd
import render_regulation_maps as rrm

# override the fill palette just for this script - "no signal" (was WHITE) is
# now the one bright color; every other status is muted to the same neutral
# grey so it recedes and doesn't compete with the highlight
rrm.FILL = {
    "RED": "#cfcfcf", "BLUE": "#cfcfcf", "PURPLE": "#cfcfcf",
    "GREEN": "#cfcfcf", "GREY": "#cfcfcf",
    "WHITE": "#e63946",  # no signal -> bright red highlight
}

OUT_DIR = os.path.dirname(__file__)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("region", help='e.g. "Southeast Asia" (quote it)')
    ap.add_argument("--rule", choices=["all_three", "both"], default="all_three")
    args = ap.parse_args()

    map_dir = rrm.MAP_DIRS[args.rule]
    prov_csv = f"{map_dir}/province_map.csv"

    out_path = rrm.render_region(args.region, prov_csv, OUT_DIR)
    if out_path:
        # render_region names the file "<Region>.png" - rename to be explicit
        final_name = f"{OUT_DIR}/{args.region.replace(' ', '_')}_no_signal_highlight.png"
        os.replace(out_path, final_name)
        print(f"wrote {final_name}")


if __name__ == "__main__":
    main()
