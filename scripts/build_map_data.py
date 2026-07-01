"""
Build everything needed to draw the regulation-type maps, from the surrogate
results, in one pass.

Rule (Table 2, strict): a province gets a regulation-type color ONLY if it has
at least one combo that passes ALL THREE surrogate tests (shuffling rain+temp,
rain-only, and temp-only each destroy the signal) AND only ONE regulation type
does so. Otherwise it is:
    conflicting = passes all three under >1 type -> grey
    none        = no combo passes all three      -> white

Regulation type = how (rainfall, temperature) act on dengue (+ promotes / - suppresses).
sign in the CSVs is ordered (TMEAN, RAINFALL). Colors decoded from the reference
figure (Bangladesh (+,+)=red, Sri Lanka (-,-)=green):
    (rain +, temp +) RED    (rain -, temp +) BLUE
    (rain +, temp -) PURPLE (rain -, temp -) GREEN
Lag label = (tauR, tauT) = (rainfall lag, temperature lag) months.

Province names are matched to the geoBoundaries ADM1 shapeNames in boundaries/
when a country's file is present; only exact matches are trusted, fuzzy guesses
are flagged CHECK, and countries with no file are flagged no_adm1_file.

Outputs into figures/regulation_maps/:
    province_map.csv           one row per tested province, incl. boundary_name
    boundary_match_report.txt  per-country matched / CHECK / missing-file
    bundles/<Region>/          region prompt .txt + that region's geojson files
                               (this is what you hand to the LLM, one per map)
"""
import glob
import json
import os
import re
import shutil
import unicodedata
from difflib import SequenceMatcher

import pandas as pd

RESULTS_DIR = "figures/surrogate_results"
MAP_DIR = "figures/regulation_maps"
BOUND_DIR = f"{MAP_DIR}/boundaries"

# sign (TMEAN, RAINFALL) -> (rain_effect, temp_effect, color)
COLOR = {
    "(+,+)": ("promotes", "promotes", "RED"),
    "(+,-)": ("suppresses", "promotes", "BLUE"),
    "(-,+)": ("promotes", "suppresses", "PURPLE"),
    "(-,-)": ("suppresses", "suppresses", "GREEN"),
}
ARROW = {"promotes": "->", "suppresses": "-|"}

# country (as spelled in the data) -> ISO3 used by geoBoundaries filenames
ISO3 = {
    "ANTIGUA_AND_BARBUDA": "ATG", "DOMINICAN_REPUBLIC": "DOM", "JAMAICA": "JAM",
    "PUERTO_RICO": "PRI", "SAINT_BARTHELEMY": "BLM", "BELIZE": "BLZ",
    "COSTA_RICA": "CRI", "EL_SALVADOR": "SLV", "GUATEMALA": "GTM",
    "HONDURAS": "HND", "PANAMA": "PAN", "CHINA": "CHN", "JAPAN": "JPN",
    "TAIWAN": "TWN", "SAUDI_ARABIA": "SAU", "MEXICO": "MEX", "AUSTRALIA": "AUS",
    "NEW_CALEDONIA": "NCL", "ARGENTINA": "ARG", "BOLIVIA": "BOL", "BRAZIL": "BRA",
    "COLOMBIA": "COL", "ECUADOR": "ECU", "PERU": "PER", "URUGUAY": "URY",
    "VENEZUELA": "VEN", "BANGLADESH": "BGD", "SRI_LANKA": "LKA",
    "CAMBODIA": "KHM", "INDONESIA": "IDN", "LAO_PEOPLES_DEMOCRATIC_REPUBLIC": "LAO",
    "MALAYSIA": "MYS", "PHILIPPINES": "PHL", "THAILAND": "THA", "VIET_NAM": "VNM",
}

NOISE = {"PROVINCE", "PREFECTURE", "CITY", "COUNTY", "SHENG", "SHI", "XIAN",
         "METROPOLIS", "MUNICIPALITY", "DISTRICT", "REGION", "AUTONOMOUS",
         "ZHUANG", "HUI", "SPECIAL", "OF", "THE", "DE", "STATE"}

# manual fixes for names the auto-matcher can't (or shouldn't) guess -
# (country, province) -> correct boundary shapeName. checked before fuzzy match.
OVERRIDES = {
    ("CHINA", "GUANGDONG SHENG"): "Guangzhou Province",  # geoBoundaries mislabels this
    ("INDONESIA", "DKI JAKARTA"): "Jakarta",
    ("INDONESIA", "NANGROE ACEH DARUSSALAM"): "Aceh",
    ("PHILIPPINES", "AUTONOMOUS REGION IN MUSLIM MINDANAO (ARMM)"): "ARMM",
    ("PHILIPPINES", "CORDILLERA ADMINISTRATIVE REGION (CAR)"): "CAR",
    ("PHILIPPINES", "BICOL (REGION V)"): "Bicol Region",
    ("PHILIPPINES", "CALABARZON (REGION IV-A)"): "Calabarzon",
    ("PHILIPPINES", "MIMAROPA (REGION IV-B)"): "Mimaropa",
}


# ----- load + classify -------------------------------------------------------

def load_all():
    frames = []
    for path in sorted(glob.glob(f"{RESULTS_DIR}/*/*.csv")):
        df = pd.read_csv(path)
        df["region"] = os.path.basename(os.path.dirname(path)).replace("_", " ")
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    for c in ["significant_both", "significant_rain", "significant_tmean"]:
        df[c] = df[c].astype(str).str.strip().str.lower() == "true"
    df["all_three"] = df["significant_both"] & df["significant_rain"] & df["significant_tmean"]
    return df


def classify(df):
    rows = []
    for (region, country, prov), g in df.groupby(["region", "country", "province"]):
        a3 = g[g["all_three"]]
        signs = sorted(a3["sign"].unique())
        rec = {"region": region, "country": country, "province": prov,
               "status": "none", "color": "WHITE", "sign": "",
               "rain_effect": "", "temp_effect": "", "tauR": "", "tauT": "",
               "lag_label": "", "all_three_types": "|".join(signs)}
        if len(signs) == 1:
            best = a3.loc[a3["best_sk"].idxmax()]
            rain_eff, temp_eff, color = COLOR[best["sign"]]
            rec.update(status="mapped", sign=best["sign"], rain_effect=rain_eff,
                       temp_effect=temp_eff, color=color,
                       tauR=int(best["rlag"]), tauT=int(best["tlag"]),
                       lag_label=f"({int(best['rlag'])},{int(best['tlag'])})")
        elif len(signs) > 1:
            rec.update(status="conflicting", color="GREY")
        rows.append(rec)
    return pd.DataFrame(rows)


# ----- boundary matching -----------------------------------------------------

def norm(name):
    # strip accents so e.g. "Bà Rịa–Vũng Tàu" -> "BA RIA VUNG TAU"
    s = unicodedata.normalize("NFKD", str(name))
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.replace("'", "").replace("’", "")   # PEOPLE'S -> PEOPLES
    toks = re.sub(r"[^A-Z0-9 ]", " ", s.upper()).split()
    return " ".join(t for t in toks if t not in NOISE)


def load_adm1_names():
    out = {}
    for path in glob.glob(f"{BOUND_DIR}/geoBoundaries-*-ADM1*.geojson"):
        iso = os.path.basename(path).split("-")[1]
        with open(path) as f:
            gj = json.load(f)
        out[iso] = [ft["properties"].get("shapeName", "") for ft in gj["features"]]
    return out


def best_match(prov, names):
    pn = norm(prov)
    for n in names:
        if norm(n) == pn:
            return n, 1.0
    best, score = "", 0.0
    for n in names:
        r = SequenceMatcher(None, pn, norm(n)).ratio()
        if r > score:
            best, score = n, round(r, 2)
    return best, score


def add_boundaries(prov, adm1):
    bname, match, mscore = [], [], []
    for _, r in prov.iterrows():
        iso = ISO3.get(r["country"])
        if iso is None:
            bname.append(""); match.append("unknown_country"); mscore.append("")
        elif norm(r["province"]) == norm(r["country"]):  # country-level row -> outline
            bname.append(f"{iso} ADM0"); match.append("adm0"); mscore.append(1.0)
        elif (r["country"], r["province"]) in OVERRIDES:
            bname.append(OVERRIDES[(r["country"], r["province"])])
            match.append("override"); mscore.append(1.0)
        elif iso not in adm1:
            bname.append(""); match.append("no_adm1_file"); mscore.append("")
        else:
            bn, sc = best_match(r["province"], adm1[iso])
            bname.append(bn)
            # exact -> yes; high score -> likely (spelling/spacing variant, usually
            # right); low score -> CHECK (verify, e.g. Guangdong vs Shandong 0.71)
            match.append("yes" if sc >= 0.999 else "likely" if sc >= 0.85 else "CHECK")
            mscore.append(sc)
    prov = prov.copy()
    prov["boundary_name"] = bname
    prov["match"] = match
    prov["match_score"] = mscore
    return prov


# ----- prompt text -----------------------------------------------------------

def legend_lines():
    return [
        "HOW TO COLOR EACH PROVINCE",
        "  A province is colored by regulation type ONLY if it passes all three",
        "  surrogate tests (rain+temp, rain-only, temp-only all destroy the signal)",
        "  AND a single regulation type does so. Otherwise:",
        "    conflicting = passes all three under >1 type  -> GREY",
        "    none        = does not pass all three         -> WHITE (leave uncolored)",
        "",
        "  regulation type = how (rainfall, temperature) act on dengue",
        "    -> promotes (positive)      -| suppresses (negative)",
        "  colors:",
        "    RED    Rain-> Temp->   (rain promotes, temp promotes)",
        "    BLUE   Rain-| Temp->   (rain suppresses, temp promotes)",
        "    PURPLE Rain-> Temp-|   (rain promotes, temp suppresses)",
        "    GREEN  Rain-| Temp-|   (rain suppresses, temp suppresses)",
        "    GREY   conflicting     WHITE  none",
        "",
        "  province label = lag (tauR, tauT) = (rainfall lag, temperature lag) months",
        "  provinces not listed under a country were not tested -> leave WHITE",
    ]


def region_block(gr):
    out = []
    for country, gc in gr.groupby("country"):
        mapped = gc[gc["status"] == "mapped"]
        conflicting = gc[gc["status"] == "conflicting"]
        none = gc[gc["status"] == "none"]
        out.append("")
        out.append(f"{country}  ({len(gc)} tested: {len(mapped)} mapped, "
                   f"{len(conflicting)} conflicting, {len(none)} none)")
        if len(mapped):
            out.append(f"  {'province':<26}{'color':<8}{'rain/temp':<22}{'lag(tauR,tauT)'}")
            for _, r in mapped.sort_values("province").iterrows():
                rt = f"Rain{ARROW[r['rain_effect']]} Temp{ARROW[r['temp_effect']]}"
                out.append(f"  {r['province']:<26}{r['color']:<8}{rt:<22}{r['lag_label']}")
        if len(conflicting):
            out.append(f"  conflicting (GREY): {', '.join(sorted(conflicting['province']))}")
        if len(none):
            out.append(f"  none (WHITE): {', '.join(sorted(none['province']))}")
    return out


# ----- outputs ---------------------------------------------------------------

def write_bundles(prov):
    bdir = f"{MAP_DIR}/bundles"
    if os.path.isdir(bdir):
        shutil.rmtree(bdir)
    for region, gr in prov.groupby("region"):
        slug = region.replace(" ", "_")
        dest = f"{bdir}/{slug}"
        os.makedirs(dest, exist_ok=True)
        lines = [f"MAP TO DRAW: {region}",
                 "Color each province below on a blank map of this region.", ""]
        lines += legend_lines() + region_block(gr)
        with open(f"{dest}/{slug}.txt", "w") as f:
            f.write("\n".join(lines) + "\n")
        for country in gr["country"].unique():
            iso = ISO3.get(country)
            for gj in glob.glob(f"{BOUND_DIR}/geoBoundaries-{iso}-*.geojson"):
                shutil.copy(gj, dest)


def write_report(prov):
    rep = []
    for country, g in prov.groupby("country"):
        if (g["match"] == "no_adm1_file").all():
            rep.append(f"{country:<32} NO ADM1 FILE (need geoBoundaries-{ISO3.get(country,'?')}-ADM1)")
        else:
            ok = int(g["match"].isin(["yes", "adm0", "likely", "override"]).sum())
            lk = int((g["match"] == "likely").sum())
            extra = f" ({lk} likely - eyeball)" if lk else ""
            rep.append(f"{country:<32} matched {ok}/{len(g)}{extra}")
            for _, r in g[g["match"] == "CHECK"].iterrows():
                rep.append(f"    CHECK  {r['province']} -> {r['boundary_name']} "
                           f"(score {r['match_score']})")
    with open(f"{MAP_DIR}/boundary_match_report.txt", "w") as f:
        f.write("boundary matching report\n"
                "  yes      = exact name match\n"
                "  adm0     = country-level row -> country outline\n"
                "  likely   = high-score match, spelling/spacing variant (usually right)\n"
                "  override = manually verified fix (see OVERRIDES in the script)\n"
                "  CHECK    = low score, verify by hand (listed below each country)\n"
                "  no_adm1_file = download that boundary then re-run this script\n\n")
        f.write("\n".join(rep) + "\n")
    return rep


def main():
    os.makedirs(MAP_DIR, exist_ok=True)
    prov = classify(load_all())
    prov = add_boundaries(prov, load_adm1_names())

    cols = ["region", "country", "province", "status", "color", "sign",
            "rain_effect", "temp_effect", "tauR", "tauT", "lag_label",
            "all_three_types", "boundary_name", "match", "match_score"]
    prov.sort_values(["region", "country", "province"])[cols].to_csv(
        f"{MAP_DIR}/province_map.csv", index=False)
    write_bundles(prov)
    rep = write_report(prov)

    print("\n".join(rep))
    counts = prov["status"].value_counts()
    print(f"\nprovinces: {len(prov)}  "
          f"mapped: {counts.get('mapped', 0)}  "
          f"conflicting: {counts.get('conflicting', 0)}  none: {counts.get('none', 0)}")
    print(f"wrote province_map.csv, boundary_match_report.txt, bundles/ into {MAP_DIR}")


if __name__ == "__main__":
    main()
