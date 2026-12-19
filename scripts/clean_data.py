"""
clean_data.py  -  STEP 1: clean the raw land dataset

What this script does:
  1. Reads the raw CSV file               (data/raw/aqardata_2.csv)
  2. Renames the columns to clear English names
  3. Removes duplicate rows
  4. Cleans the neighborhood names and translates small categories to English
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
RAW_FILE = BASE / "data" / "raw" / "aqardata_2.csv"
CLEAN_FILE = BASE / "data" / "clean" / "land_clean.csv"

# Limits used to remove impossible values (see step 6)
MIN_AREA, MAX_AREA = 100, 20_000        # land area in square meters
MIN_PRICE, MAX_PRICE = 100, 20_000      # price per square meter in Saudi Riyal (SAR)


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
    "Pricepm": "price_per_m2",           # TARGET: price of one square meter (SAR)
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
# 4a. City and neighborhood stay in Arabic (they are proper names).
#     We remove extra spaces, and the word "حي" (= "neighborhood") at the start of each name.
data["city"] = data["city"].str.strip()
data["neighborhood"] = (data["neighborhood"].str.strip()
                        .str.replace(r"^حي\s+", "", regex=True))

# 4b. These columns have only a few values, so we translate them to English.
facing_map = {
    "شمال": "North", "جنوب": "South", "شرق": "East", "غرب": "West",
    "شمال شرقي": "North-East", "شمال غربي": "North-West",
    "جنوب شرقي": "South-East", "جنوب غربي": "South-West",
    "3 شوارع": "3 streets", "4 شوارع": "4 streets",
}
land_use_map = {
    "سكني": "Residential", "تجاري": "Commercial",
    "سكني أو تجاري": "Residential or Commercial", "غير محدد": "Unknown",
}
zone_map = {
    "شمال الرياض": "North Riyadh", "شرق الرياض": "East Riyadh",
    "غرب الرياض": "West Riyadh", "جنوب الرياض": "South Riyadh",
    "وسط الرياض": "Central Riyadh", "شمال جدة": "North Jeddah", "جنوب جدة": "South Jeddah",
}
data["facing"] = data["facing"].map(facing_map)
data["land_use"] = data["land_use"].map(land_use_map)
data["zone"] = data["zone"].map(zone_map)
print("4) Text columns cleaned and translated")


# --------------------------------------------------
# 5. Fill the missing values
# --------------------------------------------------
# Missing land_use / zone: we write "Unknown". We do NOT delete these rows,
# because they are many (347 and 675) and the rest of the row is good.
missing = data.isna().sum()
print("5) Missing values before:", missing[missing > 0].to_dict())
data["land_use"] = data["land_use"].fillna("Unknown")
data["zone"] = data["zone"].fillna("Unknown")
data["facing"] = data["facing"].fillna("Unknown")

# Missing street width (only 3 rows): we use the median (the "middle" value).
data["street_width_m"] = data["street_width_m"].fillna(data["street_width_m"].median())


# --------------------------------------------------
# 6. Remove impossible values (outliers)
# --------------------------------------------------
# Example: a land of 10,000,000 m2 or a price of 1 SAR per m2 is almost surely
# a mistake (or a huge farm). These values would confuse the model.
n_before = len(data)
data = data[(data["area_m2"] >= MIN_AREA) & (data["area_m2"] <= MAX_AREA)]
n_area = n_before - len(data)

n_before = len(data)
data = data[(data["price_per_m2"] >= MIN_PRICE) & (data["price_per_m2"] <= MAX_PRICE)]
n_price = n_before - len(data)
print(f"6) Outliers removed: {n_area} (area outside {MIN_AREA}-{MAX_AREA} m2) "
      f"+ {n_price} (price outside {MIN_PRICE}-{MAX_PRICE} SAR/m2)")

# Make sure the types are correct
data["area_m2"] = data["area_m2"].astype(float)
data["price_per_m2"] = data["price_per_m2"].astype(float)
data = data.reset_index(drop=True)


# --------------------------------------------------
# 7. Save the clean file
# --------------------------------------------------
CLEAN_FILE.parent.mkdir(parents=True, exist_ok=True)
# utf-8-sig: Excel can open the Arabic names correctly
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
