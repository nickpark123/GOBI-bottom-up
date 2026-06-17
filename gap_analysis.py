import glob
import pandas as pd

over_6 = over_12 = 0
countries_6 = set()
countries_12 = set()
for path in sorted(glob.glob("Time_series/*/*/data.csv")):
    if "zz " in path or "(excluded)" in path:
        continue
    country = path.replace("\\", "/").split("/")[-2]
    df = pd.read_csv(path, usecols=["province", "year", "month"])
    for prov, grp in df.groupby("province"):
        dates = pd.to_datetime(
            {"year": grp["year"], "month": grp["month"], "day": 1}
        ).sort_values().reset_index(drop=True)
        max_gap = 0
        for i in range(1, len(dates)):
            gap = (dates[i].year - dates[i-1].year)*12 + dates[i].month - dates[i-1].month - 1
            if gap > max_gap:
                max_gap = gap
        if max_gap > 6:
            over_6 += 1
            countries_6.add(country)
            print(f"{country}/{prov}: {max_gap}mo")
        if max_gap > 12:
            over_12 += 1
            countries_12.add(country)

print(f"\nProvinces with gap >6mo:  {over_6} ({len(countries_6)} countries)")
print(f"Provinces with gap >12mo: {over_12} ({len(countries_12)} countries)")
