"""
clean_data.py  -  STEP 1: clean the raw land dataset

What this script does:
  1. Reads the raw CSV file               (data/raw/morocco_land_prices_fr.csv)
  2. Renames the columns to clear English names
  3. Removes duplicate rows
  4. Removes extra spaces in the text columns
  5. Fills the missing values
  6. Removes impossible values (outliers)
  7. Saves the clean file                 (data/clean/land_clean.csv)

Run it from the project folder:
    python scripts/clean_data.py
"""
from pathlib import Path
import pandas as pd

# --------------------------------------------------
# 0. File paths
# --------------------------------------------------
# BASE = the main project folder (the parent of the "scripts" folder).
# Using BASE means the script works from any place you run it.
BASE = Path(__file__).resolve().parent.parent
RAW_FILE = BASE / "data" / "raw" / "morocco_land_prices_fr.csv"
CLEAN_FILE = BASE / "data" / "clean" / "land_clean.csv"

# Limits used to remove impossible values (see step 6)
MIN_AREA, MAX_AREA = 100, 20_000        # land area in square meters
MIN_PRICE, MAX_PRICE = 100, 20_000      # price per square meter in Moroccan Dirham (MAD)


# --------------------------------------------------
# 1. Read the raw file
# --------------------------------------------------
data = pd.read_csv(RAW_FILE)
n_start = len(data)
print(f"1) Raw file read: {n_start} rows, {data.shape[1]} columns")


# --------------------------------------------------
# 2. Rename the columns (old name -> new clear name)
# --------------------------------------------------
data = data.rename(columns={
    "mainlocation": "city",              # the city
    "sublocation": "zone",               # the part of the city (North Riyadh, ...)
    "neighborhood": "neighborhood",      # the neighborhood
    "frontage": "facing",                # direction of the land, or number of streets
    "purpose": "land_use",               # residential / commercial
    "streetwidth": "street_width_m",     # width of the street in meters
    "size": "area_m2",                   # land area in square meters
    "Pricepm": "price_per_m2",           # TARGET: price of one square meter (MAD)
})
print("2) Columns renamed:", list(data.columns))


# --------------------------------------------------
# 3. Remove duplicate rows
# --------------------------------------------------
# The same ad can be scraped two times. We keep only the first copy.
n_before = len(data)
data = data.drop_duplicates()
print(f"3) Duplicates removed: {n_before - len(data)}")


# --------------------------------------------------
# 4. Clean the text columns
# --------------------------------------------------
# The values are already in French: we only remove extra spaces.
for column in ["city", "zone", "neighborhood", "facing", "land_use"]:
    data[column] = data[column].str.strip()
print("4) Text columns cleaned")


# --------------------------------------------------
# 5. Fill the missing values
# --------------------------------------------------
# Missing land_use / zone: we write "Non défini". We do NOT delete these rows,
# because the rest of the row is good.
missing = data.isna().sum()
print("5) Missing values before:", missing[missing > 0].to_dict())
data["land_use"] = data["land_use"].fillna("Non défini")
data["zone"] = data["zone"].fillna("Non défini")
data["facing"] = data["facing"].fillna("Non défini")

# Missing street width (if any): we use the median (the "middle" value).
data["street_width_m"] = data["street_width_m"].fillna(data["street_width_m"].median())


# --------------------------------------------------
# 6. Remove impossible values (outliers)
# --------------------------------------------------
# Example: a land of 10,000,000 m2 or a price of 1 MAD per m2 is almost surely
# a mistake (or a huge farm). These values would confuse the model.
n_before = len(data)
data = data[(data["area_m2"] >= MIN_AREA) & (data["area_m2"] <= MAX_AREA)]
n_area = n_before - len(data)

n_before = len(data)
data = data[(data["price_per_m2"] >= MIN_PRICE) & (data["price_per_m2"] <= MAX_PRICE)]
n_price = n_before - len(data)
print(f"6) Outliers removed: {n_area} (area outside {MIN_AREA}-{MAX_AREA} m2) "
      f"+ {n_price} (price outside {MIN_PRICE}-{MAX_PRICE} MAD/m2)")

# Make sure the types are correct
data["area_m2"] = data["area_m2"].astype(float)
data["price_per_m2"] = data["price_per_m2"].astype(float)
data = data.reset_index(drop=True)


# --------------------------------------------------
# 7. Save the clean file
# --------------------------------------------------
CLEAN_FILE.parent.mkdir(parents=True, exist_ok=True)
# utf-8-sig: Excel can open the French accents correctly
data.to_csv(CLEAN_FILE, index=False, encoding="utf-8-sig")

print("\n================ REPORT ================")
print(f"Rows: {n_start} -> {len(data)}  ({n_start - len(data)} removed, {(n_start - len(data)) / n_start:.1%})")
print("Missing values left:", int(data.isna().sum().sum()))
print(f"Cities: {data['city'].nunique()} | Neighborhoods: {data['neighborhood'].nunique()}")
print(f"Saved: {CLEAN_FILE}")
print("\nFirst rows:")
print(data.head())
print("\nSummary of the numbers:")
print(data[["street_width_m", "area_m2", "price_per_m2"]].describe().round(1))
