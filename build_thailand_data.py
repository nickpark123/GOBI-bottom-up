"""
Builds Time_series/Southeast Asia/THAILAND/data.csv from the updated source files.

Sources:
  Time_series/thailand updated/climate.csv   — Year, Month, Province, t2m_mean, tp_mean
  Time_series/thailand updated/finalcases.csv — Year, Month, Province, DF (dengue fever)

Existing data.csv is used only to borrow static metadata (lat, lon, province_code,
population, land cover, GDP) and to preserve BUNGKAN (absent from new source).
"""
import os
import pandas as pd

SRC_DIR  = "Time_series/thailand updated"
EXISTING = "Time_series/Southeast Asia/THAILAND/data.csv"
OUT      = EXISTING

# Province name mapping: new source (title case) -> existing format (UPPERCASE SPACES)
PROV_MAP = {
    'Amnat Charoen':            'AMNAT CHAROEN',
    'Ang Thong':                'ANG THONG',
    'Bangkok':                  'BANGKOK',
    'Buri Ram':                 'BURIRAM',
    'Chachoengsao':             'CHACHOENGSAO',
    'Chai Nat':                 'CHAINAT',
    'Chaiyaphum':               'CHAIYAPHUM',
    'Chanthaburi':              'CHANTHABURI',
    'Chiang Mai':               'CHIANG MAI',
    'Chiang Rai':               'CHIANG RAI',
    'Chon Buri':                'CHONBURI',
    'Chumphon':                 'CHUMPHON',
    'Kalasin':                  'KALASIN',
    'Kamphaeng Phet':           'KAMPAENG PHET',
    'Kanchanaburi':             'KANCHANABURI',
    'Khon Kaen':                'KHON KAEN',
    'Krabi':                    'KRABI',
    'Lampang':                  'LAMPANG',
    'Lamphun':                  'LAMPHUN',
    'Loei':                     'LOEI',
    'Lop Buri':                 'LOPBURI',
    'Mae Hong Son':             'MAE HONG SON',
    'Maha Sarakham':            'MAHA SARAKHAM',
    'Mukdahan':                 'MUKDAHAN',
    'Nakhon Nayok':             'NAKHON NAYOK',
    'Nakhon Pathom':            'NAKHON PATHOM',
    'Nakhon Phanom':            'NAKHON PHANOM',
    'Nakhon Ratchasima':        'NAKHON RATCHASIMA',
    'Nakhon Sawan':             'NAKHON SAWAN',
    'Nakhon Si Thammarat':      'NAKHON SI THAMMARAT',
    'Nan':                      'NAN',
    'Narathiwat':               'NARATHIWAT',
    'Nong Bua Lam Phu':         'NONG BUA LAMPHU',
    'Nong Khai':                'NONG KHAI',
    'Nonthaburi':               'NONTHABURI',
    'Pathum Thani':             'PATHUM THANI',
    'Pattani':                  'PATTANI',
    'Phangnga':                 'PHANGNGA',
    'Phatthalung':              'PHATTHALUNG',
    'Phayao':                   'PHAYAO',
    'Phetchabun':               'PHETCHABUN',
    'Phetchaburi':              'PHETCHABURI',
    'Phichit':                  'PHICHIT',
    'Phitsanulok':              'PHITSANULOK',
    'Phra Nakhon Si Ayutthaya': 'PHRA NAKHON SI AYUDHYA',
    'Phrae':                    'PHRAE',
    'Phuket':                   'PHUKET',
    'Prachin Buri':             'PHACHINBURI',
    'Prachuap Khiri Khan':      'PRACHUAP KHILIKHAN',
    'Ranong':                   'RANONG',
    'Ratchaburi':               'RATCHABURI',
    'Rayong':                   'RAYONG',
    'Roi Et':                   'ROI ET',
    'Sa Kaeo':                  'SA KAEO',
    'Sakon Nakhon':             'SAKON NAKHON',
    'Samut Prakan':             'SAMUT PRAKARN',
    'Samut Sakhon':             'SAMUT SAKHON',
    'Samut Songkhram':          'SAMUT SONGKHAM',
    'Saraburi':                 'SARABURI',
    'Satun':                    'SATUN',
    'Si Sa Ket':                'SI SAKET',
    'Sing Buri':                'SINGBURI',
    'Songkhla':                 'SONGKHLA',
    'Sukhothai':                'SUKHOTHAI',
    'Suphan Buri':              'SUPHANBURI',
    'Surat Thani':              'SURAT THANI',
    'Surin':                    'SURIN',
    'Tak':                      'TAK',
    'Trang':                    'TRANG',
    'Trat':                     'TRAD',
    'Ubon Ratchathani':         'UBON RATCHATHANI',
    'Udon Thani':               'UDON THANI',
    'Uthai Thani':              'UTHAI THANI',
    'Uttaradit':                'UTTARADIT',
    'Yala':                     'YALA',
    'Yasothon':                 'YASOTHON',
}

COLS_OUT = ['country', 'country_code', 'province', 'province_code',
            'year', 'month', 'date', 'total_cases',
            'latitude', 'longitude', 'population', 'population_density',
            'tmin', 'tmean', 'tmax', 'total_prec',
            'Forest', 'Grassland', 'Barren', 'Cropland', 'Urban', 'GDP']


def main():
    clim  = pd.read_csv(os.path.join(SRC_DIR, "climate.csv"))
    cases = pd.read_csv(os.path.join(SRC_DIR, "finalcases.csv"))
    ex    = pd.read_csv(EXISTING)

    # Merge climate + dengue cases on Year/Month/Province
    merged = pd.merge(
        clim[['Year', 'Month', 'Province', 't2m_mean', 'tp_mean']],
        cases[['Year', 'Month', 'Province', 'DF']],
        on=['Year', 'Month', 'Province'],
        how='inner'
    )

    merged['province'] = merged['Province'].map(PROV_MAP)
    unmapped = merged['province'].isna().sum()
    if unmapped:
        print(f"WARNING: {unmapped} rows with unmapped province names")

    # Static metadata from existing data (most recent year per province)
    meta_cols = ['country_code', 'province_code', 'latitude', 'longitude',
                 'population', 'population_density',
                 'Forest', 'Grassland', 'Barren', 'Cropland', 'Urban', 'GDP']
    meta = (ex.sort_values('year')
              .groupby('province')
              .last()[meta_cols]
              .reset_index())

    df = merged.merge(meta, on='province', how='left')
    df['country']     = 'THAILAND'
    df['year']        = df['Year']
    df['month']       = df['Month']
    df['date']        = pd.to_datetime(
        {'year': df['year'], 'month': df['month'], 'day': 1}
    ).dt.strftime('%Y-%m-%d')
    df['total_cases'] = df['DF'].fillna(0).astype(int)
    df['tmean']       = df['t2m_mean']
    df['total_prec']  = df['tp_mean']
    df['tmin']        = df['t2m_mean']   # not in new source
    df['tmax']        = df['t2m_mean']   # not in new source

    # Preserve BUNGKAN from existing data (not in new source)
    bungkan = ex[ex['province'] == 'BUNGKAN'][COLS_OUT].copy()

    final = (pd.concat([df[COLS_OUT], bungkan], ignore_index=True)
               .sort_values(['province', 'year', 'month'])
               .reset_index(drop=True))

    final.to_csv(OUT, index=False)

    print(f"Written: {OUT}")
    print(f"  Provinces : {final['province'].nunique()}")
    print(f"  Years     : {final['year'].min()} - {final['year'].max()}")
    print(f"  Rows      : {len(final)}")


if __name__ == "__main__":
    main()
