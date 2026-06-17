"""
Extends Time_series/North America/MEXICO/data.csv with weekly 2021-onwards data.

Sources:
  Time_series/mexico updated/<Province>.csv  — weekly Tmean (°C), Rainfall (mm), Cases
  Data starts week 1 of 2021 (Jan 1, 2021). 260 rows = 5 years of weekly data.

Existing data.csv (2002-2020) is kept as-is. New rows (2021+) are appended for the
29 provinces present in the updated source. DISTRITO FEDERAL, TLAXCALA, and ZACATECAS
are not in the new source and retain only their existing data.
"""
import os
import glob
import pandas as pd

SRC_DIR  = "Time_series/mexico updated"
EXISTING = "Time_series/North America/MEXICO/data.csv"
OUT      = EXISTING
WEEK_ONE = pd.Timestamp("2021-01-01")

# Filename stem -> existing province name
PROV_MAP = {
    "Aguascalientes":    "AGUASCALIENTES",
    "Baja_California":   "BAJA CALIFORNIA",
    "Baja_California_Sur": "BAJA CALIFORNIA SUR",
    "Campeche":          "CAMPECHE",
    "Chiapas":           "CHIAPAS",
    "Chihuahua":         "CHIHUAHUA",
    "Coahuila":          "COAHUILA",
    "Colima":            "COLIMA",
    "Durango":           "DURANGO",
    "Guanajuato":        "GUANAJUATO",
    "Guerrero":          "GUERRERO",
    "Hidalgo":           "HIDALGO",
    "Jalisco":           "JALISCO",
    "Mexico":            "MEXICO",
    "Michoacan":         "MICHOACAN",
    "Morelos":           "MORELOS",
    "Nayarit":           "NAYARIT",
    "Nuevo_Leon":        "NUEVO LEON",
    "Oaxaca":            "OAXACA",
    "Puebla":            "PUEBLA",
    "Queretaro":         "QUERETARO",
    "Quintana_Roo":      "QUINTANA ROO",
    "San_Luis_Potosi":   "SAN LUIS POTOSI",
    "Sinaloa":           "SINALOA",
    "Sonora":            "SONORA",
    "Tabasco":           "TABASCO",
    "Tamaulipas":        "TAMAULIPAS",
    "Veracruz":          "VERACRUZ",
    "Yucatan":           "YUCATAN",
}

COLS_OUT = ['country', 'country_code', 'province', 'province_code',
            'year', 'month', 'date', 'total_cases',
            'latitude', 'longitude', 'population', 'population_density',
            'tmin', 'tmean', 'tmax', 'total_prec',
            'Forest', 'Grassland', 'Barren', 'Cropland', 'Urban', 'GDP']


def load_province(path, province_name):
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["Tmean"]    = pd.to_numeric(df["Tmean"],    errors="coerce")
    df["Rainfall"] = pd.to_numeric(df["Rainfall"], errors="coerce")
    df["Cases"]    = pd.to_numeric(df["Cases"],    errors="coerce")

    # Assign week-start dates from Jan 1 2021
    df["date_week"] = [WEEK_ONE + pd.Timedelta(weeks=i) for i in range(len(df))]
    df["year"]      = df["date_week"].dt.year
    df["month"]     = df["date_week"].dt.month

    # Fill null cases with 0
    df["Cases"] = df["Cases"].fillna(0)

    # Aggregate to monthly
    monthly = df.groupby(["year", "month"], as_index=False).agg(
        tmean       = ("Tmean",    "mean"),   # mean of weekly means -> monthly mean (°C)
        total_prec  = ("Rainfall", "sum"),    # sum of weekly mm -> monthly total mm
        total_cases = ("Cases",    "sum"),
    )

    # Unit conversions to match existing format
    monthly["tmean"]      = monthly["tmean"] + 273.15        # °C -> K
    monthly["total_prec"] = monthly["total_prec"] / 1000.0   # mm -> m
    monthly["tmin"]       = monthly["tmean"]
    monthly["tmax"]       = monthly["tmean"]
    monthly["total_cases"] = monthly["total_cases"].astype(int)
    monthly["province"]   = province_name
    monthly["date"]       = pd.to_datetime(
        {"year": monthly["year"], "month": monthly["month"], "day": 1}
    ).dt.strftime("%Y-%m-%d")

    return monthly


def main():
    ex = pd.read_csv(EXISTING)

    # Static metadata: most recent row per province
    meta_cols = ['country_code', 'province_code', 'latitude', 'longitude',
                 'population', 'population_density',
                 'Forest', 'Grassland', 'Barren', 'Cropland', 'Urban', 'GDP']
    meta = (ex.sort_values("year")
              .groupby("province")
              .last()[meta_cols]
              .reset_index())

    new_parts = []
    for path in sorted(glob.glob(f"{SRC_DIR}/*.csv")):
        stem     = os.path.basename(path).replace(".csv", "")
        prov_name = PROV_MAP.get(stem)
        if prov_name is None:
            print(f"  skipping unmapped file: {stem}")
            continue

        monthly = load_province(path, prov_name)
        new_parts.append(monthly)
        print(f"  loaded {prov_name}: {len(monthly)} months "
              f"({monthly['year'].min()}-{monthly['year'].max()})")

    new_df = pd.concat(new_parts, ignore_index=True)
    new_df["country"] = "MEXICO"

    # Attach metadata
    new_df = new_df.merge(meta, on="province", how="left")

    final = (pd.concat([ex[COLS_OUT], new_df[COLS_OUT]], ignore_index=True)
               .sort_values(["province", "year", "month"])
               .reset_index(drop=True))

    final.to_csv(OUT, index=False)

    print(f"\nWritten: {OUT}")
    print(f"  Provinces : {final['province'].nunique()}")
    print(f"  Years     : {final['year'].min()} - {final['year'].max()}")
    print(f"  Rows      : {len(final)}")


if __name__ == "__main__":
    main()
