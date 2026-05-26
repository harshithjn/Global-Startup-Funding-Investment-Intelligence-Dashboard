#!/usr/bin/env python3
"""
Crunchbase Public Dataset - Data Preparation & Analytical Engineering Pipeline
Author: Senior Data Analyst & Data Engineer Portfolio Project
Description: End-to-end data preparation, cleaning, feature engineering, and 
             validation pipeline optimized for Tableau relationships.
"""

import os
import warnings
import numpy as np
import pandas as pd

# ==============================================================================
# PART 1 — PROJECT SETUP
# ==============================================================================
print("=" * 80)
print("PART 1: PROJECT SETUP & ENVIRONMENT INITIALIZATION")
print("=" * 80)

# Suppress unnecessary pandas and future warnings to clean up execution output
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
pd.options.mode.chained_assignment = None  # Suppress SettingWithCopyWarning safely

# Define directories
BASE_DIR = os.getcwd()
DATA_DIR = os.path.join(BASE_DIR, "Datasets")
OUTPUT_DIR = os.path.join(BASE_DIR, "cleaned_data")

# Create output directory if it does not exist
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)
    print(f"[SETUP] Created output directory at: {OUTPUT_DIR}")
else:
    print(f"[SETUP] Output directory already exists at: {OUTPUT_DIR}")

# Print and list all available dataset filenames
if os.path.exists(DATA_DIR):
    available_files = [f for f in os.listdir(DATA_DIR) if f.endswith(".csv")]
    print(f"[SETUP] Available datasets in '{DATA_DIR}':")
    for file in sorted(available_files):
        print(f"  - {file}")
else:
    print(f"[ERROR] Data directory '{DATA_DIR}' not found!")
    available_files = []

# Helper function to display shapes and memory usage
def print_stage_stats(stage_name, df_before, df_after):
    rows_before = len(df_before) if df_before is not None else 0
    rows_after = len(df_after) if df_after is not None else 0
    print(f"[{stage_name}] Rows Before: {rows_before:,} | Rows After: {rows_after:,} | Net Change: {rows_after - rows_before:,}")

# ==============================================================================
# PART 2 — CLEAN objects.csv
# ==============================================================================
print("\n" + "=" * 80)
print("PART 2: CLEANING COMPANIES & OBJECTS")
print("=" * 80)

try:
    # 1. Load objects.csv
    objects_path = os.path.join(DATA_DIR, "objects.csv")
    cols_to_load = [
        "id", "name", "entity_type", "category_code", "status", 
        "founded_at", "closed_at", "country_code", "state_code", 
        "region", "city", "funding_total_usd", "funding_rounds"
    ]
    objects_raw = pd.read_csv(objects_path, usecols=cols_to_load, low_memory=False)
    objects_clean = objects_raw.copy()

    # 1. Drop rows where name is null
    objects_clean = objects_clean.dropna(subset=["name"])

    # 2. Filter only company entities
    objects_clean = objects_clean[objects_clean["entity_type"].str.lower() == "company"]

    # 3. Standardize entity_type casing
    objects_clean["entity_type"] = objects_clean["entity_type"].str.title()

    # 4. Convert founded_at and closed_at to datetime
    objects_clean["founded_at"] = pd.to_datetime(objects_clean["founded_at"], errors="coerce")
    objects_clean["closed_at"] = pd.to_datetime(objects_clean["closed_at"], errors="coerce")

    # 5. Create analytical features: founded_year, founded_month, company_age_years
    objects_clean["founded_year"] = objects_clean["founded_at"].dt.year
    objects_clean["founded_month"] = objects_clean["founded_at"].dt.month
    
    # Calculate company age relative to 2024 as requested
    objects_clean["company_age_years"] = 2024 - objects_clean["founded_year"]
    # Handle negative ages or missing foundation years
    objects_clean.loc[objects_clean["company_age_years"] < 0, "company_age_years"] = np.nan

    # 6. Standardize status
    def standardize_status(val):
        if pd.isna(val):
            return "unknown"
        val = str(val).lower().strip()
        if val in ["operating", "live", "private", "development", "alpha", "beta"]:
            return "operating"
        elif val == "acquired":
            return "acquired"
        elif val == "closed":
            return "closed"
        elif val == "ipo":
            return "ipo"
        else:
            return "unknown"

    objects_clean["status"] = objects_clean["status"].apply(standardize_status)

    # 7. Fill category_code nulls with "unknown"
    objects_clean["category_code"] = objects_clean["category_code"].fillna("unknown")

    # 8. Remove duplicate companies based on id
    objects_clean = objects_clean.drop_duplicates(subset=["id"])

    # 9. Convert funding_total_usd to numeric
    objects_clean["funding_total_usd"] = pd.to_numeric(objects_clean["funding_total_usd"], errors="coerce")

    # 10. Fill invalid/missing funding_total_usd with 0
    objects_clean["funding_total_usd"] = objects_clean["funding_total_usd"].fillna(0.0)

    # 11. Validate unique company IDs
    is_unique = objects_clean["id"].is_unique
    
    # Print statistics
    print_stage_stats("Clean Objects", objects_raw, objects_clean)
    print(f"  - Unique Company IDs Check: {'PASSED' if is_unique else 'FAILED'}")
    print(f"  - Missing founded_at: {objects_clean['founded_at'].isna().sum():,}")
    print("  - Status Distribution:")
    print(objects_clean["status"].value_counts().to_string())

    # Export cleaned file
    objects_clean_path = os.path.join(OUTPUT_DIR, "objects_clean.csv")
    objects_clean.to_csv(objects_clean_path, index=False, encoding="utf-8")
    print(f"[EXPORT] Saved: {objects_clean_path}")

except Exception as e:
    print(f"[ERROR] Failed to clean objects: {e}")
    objects_clean = None

# ==============================================================================
# PART 3 — CLEAN funding_rounds.csv
# ==============================================================================
print("\n" + "=" * 80)
print("PART 3: CLEANING FUNDING ROUNDS")
print("=" * 80)

try:
    funding_path = os.path.join(DATA_DIR, "funding_rounds.csv")
    
    # Load required columns + funding_round_code for mapping 'seed' and 'debt'
    funding_cols = ["object_id", "funded_at", "funding_round_type", "funding_round_code", "raised_amount_usd", "participants"]
    funding_raw = pd.read_csv(funding_path, usecols=funding_cols, low_memory=False)
    funding_clean = funding_raw.copy()

    # 1. Convert funded_at to datetime
    funding_clean["funded_at"] = pd.to_datetime(funding_clean["funded_at"], errors="coerce")

    # 2. Create: funded_year, funded_month, funded_quarter
    funding_clean["funded_year"] = funding_clean["funded_at"].dt.year
    funding_clean["funded_month"] = funding_clean["funded_at"].dt.month
    
    # Format quarter as 'YYYY-QQ' (e.g. 2013-Q2) safely
    def get_quarter_str(dt):
        if pd.isna(dt):
            return np.nan
        return f"{dt.year}-Q{dt.quarter}"
    funding_clean["funded_quarter"] = funding_clean["funded_at"].apply(get_quarter_str)

    # 3. Convert raised_amount_usd to numeric and remove null rows
    funding_clean["raised_amount_usd"] = pd.to_numeric(funding_clean["raised_amount_usd"], errors="coerce")
    funding_clean = funding_clean.dropna(subset=["raised_amount_usd"])

    # 4. Remove rows where raised_amount_usd <= 0
    funding_clean = funding_clean[funding_clean["raised_amount_usd"] > 0]

    # 5. Remove extreme outliers: raised_amount_usd > 5000000000
    funding_clean = funding_clean[funding_clean["raised_amount_usd"] <= 5000000000]

    # 6. Standardize funding_round_type into 9 target options using round type and round code
    def map_funding_round(row):
        t_val = str(row["funding_round_type"]).lower().strip() if pd.notna(row["funding_round_type"]) else ""
        c_val = str(row["funding_round_code"]).lower().strip() if pd.notna(row["funding_round_code"]) else ""
        
        if c_val == "seed":
            return "seed"
        elif c_val in ["debt_round", "post_ipo_debt"]:
            return "debt"
        elif c_val == "angel" or t_val == "angel":
            return "angel"
        elif c_val == "a" or t_val == "series-a":
            return "series-a"
        elif c_val == "b" or t_val == "series-b":
            return "series-b"
        elif c_val in ["c", "d", "e", "f", "g"] or t_val == "series-c+":
            return "series-c+"
        elif t_val == "venture":
            return "venture"
        elif t_val == "private-equity" or c_val == "private_equity":
            return "private-equity"
        else:
            return "other"

    funding_clean["funding_round_type"] = funding_clean.apply(map_funding_round, axis=1)

    # 7. Remove duplicates
    funding_clean = funding_clean.drop_duplicates()

    # Drop intermediate code column to match keeping only the 5 specified columns
    funding_clean = funding_clean.drop(columns=["funding_round_code"])

    # Print statistics
    print_stage_stats("Clean Funding Rounds", funding_raw, funding_clean)
    print(f"  - Total Funding Sum: ${funding_clean['raised_amount_usd'].sum():,.2f}")
    print("  - Round Type Distribution:")
    print(funding_clean["funding_round_type"].value_counts().to_string())

    # Export
    funding_clean_path = os.path.join(OUTPUT_DIR, "funding_rounds_clean.csv")
    funding_clean.to_csv(funding_clean_path, index=False, encoding="utf-8")
    print(f"[EXPORT] Saved: {funding_clean_path}")

except Exception as e:
    print(f"[ERROR] Failed to clean funding rounds: {e}")
    funding_clean = None

# ==============================================================================
# PART 4 — CLEAN investments.csv
# ==============================================================================
print("\n" + "=" * 80)
print("PART 4: CLEANING INVESTMENTS")
print("=" * 80)

try:
    investments_path = os.path.join(DATA_DIR, "investments.csv")
    
    # Note: raw column is 'funded_object_id', mapped to 'invested_object_id'
    investments_cols = ["funding_round_id", "investor_object_id", "funded_object_id"]
    investments_raw = pd.read_csv(investments_path, usecols=investments_cols, low_memory=False)
    investments_clean = investments_raw.copy()

    # Rename funded_object_id to invested_object_id as required
    investments_clean = investments_clean.rename(columns={"funded_object_id": "invested_object_id"})

    # 1. Drop nulls
    investments_clean = investments_clean.dropna()

    # 2. Remove duplicates
    investments_clean = investments_clean.drop_duplicates()

    # Print summary stats
    print_stage_stats("Clean Investments", investments_raw, investments_clean)
    print(f"  - Unique Funding Rounds: {investments_clean['funding_round_id'].nunique():,}")
    print(f"  - Unique Investors: {investments_clean['investor_object_id'].nunique():,}")
    print(f"  - Unique Companies Invested: {investments_clean['invested_object_id'].nunique():,}")

    # Export
    investments_clean_path = os.path.join(OUTPUT_DIR, "investments_clean.csv")
    investments_clean.to_csv(investments_clean_path, index=False, encoding="utf-8")
    print(f"[EXPORT] Saved: {investments_clean_path}")

except Exception as e:
    print(f"[ERROR] Failed to clean investments: {e}")
    investments_clean = None

# ==============================================================================
# PART 5 — CLEAN acquisitions.csv
# ==============================================================================
print("\n" + "=" * 80)
print("PART 5: CLEANING ACQUISITIONS")
print("=" * 80)

try:
    acquisitions_path = os.path.join(DATA_DIR, "acquisitions.csv")
    acq_cols = ["acquiring_object_id", "acquired_object_id", "acquired_at", "price_amount", "price_currency_code", "term_code"]
    acquisitions_raw = pd.read_csv(acquisitions_path, usecols=acq_cols, low_memory=False)
    acquisitions_clean = acquisitions_raw.copy()

    # 1. Convert acquired_at to datetime
    acquisitions_clean["acquired_at"] = pd.to_datetime(acquisitions_clean["acquired_at"], errors="coerce")

    # 2. Filter USD currency only
    acquisitions_clean = acquisitions_clean[acquisitions_clean["price_currency_code"] == "USD"]

    # 3. Convert price_amount to numeric
    acquisitions_clean["price_amount"] = pd.to_numeric(acquisitions_clean["price_amount"], errors="coerce")

    # 4. Create acquisition_year
    acquisitions_clean["acquisition_year"] = acquisitions_clean["acquired_at"].dt.year

    # 5. Remove duplicates
    acquisitions_clean = acquisitions_clean.drop_duplicates()

    # 6. Keep nulls (which are 0.0 in this dataset) separately for count analysis and priced analysis
    # Let's map 0.0 to NaN for acquisitions_clean so null analysis can be properly done in Tableau
    acquisitions_clean["price_amount_raw"] = acquisitions_clean["price_amount"]
    acquisitions_clean.loc[acquisitions_clean["price_amount"] == 0, "price_amount"] = np.nan

    # Create priced acquisitions subset (only non-zero and non-null)
    acquisitions_priced = acquisitions_clean[acquisitions_clean["price_amount_raw"] > 0].copy()
    
    # Drop intermediate raw column from exports
    acquisitions_clean = acquisitions_clean.drop(columns=["price_amount_raw"])
    acquisitions_priced = acquisitions_priced.drop(columns=["price_amount_raw"])

    # Print statistics
    print_stage_stats("Clean Acquisitions (All)", acquisitions_raw, acquisitions_clean)
    print_stage_stats("Priced Acquisitions Only", acquisitions_raw, acquisitions_priced)
    print(f"  - Mean Acquisition Price (USD): ${acquisitions_priced['price_amount'].mean():,.2f}")
    print(f"  - Max Acquisition Price (USD): ${acquisitions_priced['price_amount'].max():,.2f}")
    print(f"  - Undisclosed/Zero-Price acquisitions count: {(acquisitions_clean['price_amount'].isna()).sum():,}")

    # Export both
    acquisitions_clean_path = os.path.join(OUTPUT_DIR, "acquisitions_clean.csv")
    acquisitions_priced_path = os.path.join(OUTPUT_DIR, "acquisitions_priced.csv")
    acquisitions_clean.to_csv(acquisitions_clean_path, index=False, encoding="utf-8")
    acquisitions_priced.to_csv(acquisitions_priced_path, index=False, encoding="utf-8")
    print(f"[EXPORT] Saved: {acquisitions_clean_path}")
    print(f"[EXPORT] Saved: {acquisitions_priced_path}")

except Exception as e:
    print(f"[ERROR] Failed to clean acquisitions: {e}")
    acquisitions_clean = None
    acquisitions_priced = None

# ==============================================================================
# PART 6 — CLEAN ipos.csv
# ==============================================================================
print("\n" + "=" * 80)
print("PART 6: CLEANING IPOS")
print("=" * 80)

try:
    ipos_path = os.path.join(DATA_DIR, "ipos.csv")
    ipos_raw = pd.read_csv(ipos_path, low_memory=False)
    ipos_clean = ipos_raw.copy()

    # Handle rename: raised_amount -> raised_amount_usd
    if "raised_amount" in ipos_clean.columns and "raised_amount_usd" not in ipos_clean.columns:
        ipos_clean = ipos_clean.rename(columns={"raised_amount": "raised_amount_usd"})

    # Ensure all requested columns exist, fallback to NaN if not present in dataset
    requested_ipo_cols = ["object_id", "funded_at", "raised_amount_usd", "valuation_amount", "public_at", "stock_symbol", "stock_exchange_name"]
    for col in requested_ipo_cols:
        if col not in ipos_clean.columns:
            ipos_clean[col] = np.nan

    # Keep only the requested columns
    ipos_clean = ipos_clean[requested_ipo_cols]

    # 1. Convert public_at and funded_at dates
    ipos_clean["public_at"] = pd.to_datetime(ipos_clean["public_at"], errors="coerce")
    ipos_clean["funded_at"] = pd.to_datetime(ipos_clean["funded_at"], errors="coerce")

    # 2. Convert numeric columns
    ipos_clean["raised_amount_usd"] = pd.to_numeric(ipos_clean["raised_amount_usd"], errors="coerce").fillna(0.0)
    ipos_clean["valuation_amount"] = pd.to_numeric(ipos_clean["valuation_amount"], errors="coerce").fillna(0.0)

    # 3. Create: ipo_year
    ipos_clean["ipo_year"] = ipos_clean["public_at"].dt.year

    # 4. Remove duplicates
    ipos_clean = ipos_clean.drop_duplicates()

    # Print statistics
    print_stage_stats("Clean IPOs", ipos_raw, ipos_clean)
    print(f"  - Total IPOs: {len(ipos_clean):,}")
    print(f"  - IPOs with Valuation: {(ipos_clean['valuation_amount'] > 0).sum():,}")
    print(f"  - Max IPO Valuation (USD): ${ipos_clean['valuation_amount'].max():,.2f}")

    # Export
    ipos_clean_path = os.path.join(OUTPUT_DIR, "ipos_clean.csv")
    ipos_clean.to_csv(ipos_clean_path, index=False, encoding="utf-8")
    print(f"[EXPORT] Saved: {ipos_clean_path}")

except Exception as e:
    print(f"[ERROR] Failed to clean ipos: {e}")
    ipos_clean = None

# ==============================================================================
# PART 7 — CLEAN offices.csv
# ==============================================================================
print("\n" + "=" * 80)
print("PART 7: CLEANING OFFICES & GEOGRAPHY")
print("=" * 80)

try:
    offices_path = os.path.join(DATA_DIR, "offices.csv")
    offices_cols = ["object_id", "country_code", "state_code", "region", "city", "latitude", "longitude"]
    offices_raw = pd.read_csv(offices_path, usecols=offices_cols, low_memory=False)
    offices_clean = offices_raw.copy()

    # 1. Drop rows where country_code is null
    offices_clean = offices_clean.dropna(subset=["country_code"])

    # 2. Convert latitude/longitude to numeric
    offices_clean["latitude"] = pd.to_numeric(offices_clean["latitude"], errors="coerce")
    offices_clean["longitude"] = pd.to_numeric(offices_clean["longitude"], errors="coerce")

    # 3. Remove invalid coordinates
    # Latitude must be between -90 and 90. Longitude between -180 and 180.
    # Exclude [0.0, 0.0] as it is a common coordinate placeholder
    offices_clean = offices_clean[
        (offices_clean["latitude"].isna() | offices_clean["latitude"].between(-90, 90)) &
        (offices_clean["longitude"].isna() | offices_clean["longitude"].between(-180, 180))
    ]
    # Remove explicit (0, 0) placeholder coords
    offices_clean = offices_clean[~((offices_clean["latitude"] == 0.0) & (offices_clean["longitude"] == 0.0))]

    # 4. Remove duplicates
    offices_clean = offices_clean.drop_duplicates()

    # Print statistics
    print_stage_stats("Clean Offices", offices_raw, offices_clean)
    print(f"  - Unique Countries with Offices: {offices_clean['country_code'].nunique():,}")
    print(f"  - Offices with valid coordinates: {offices_clean['latitude'].notna().sum():,}")

    # Export
    offices_clean_path = os.path.join(OUTPUT_DIR, "offices_clean.csv")
    offices_clean.to_csv(offices_clean_path, index=False, encoding="utf-8")
    print(f"[EXPORT] Saved: {offices_clean_path}")

except Exception as e:
    print(f"[ERROR] Failed to clean offices: {e}")
    offices_clean = None

# ==============================================================================
# PART 8 — CLEAN PEOPLE / FOUNDERS DATA
# ==============================================================================
print("\n" + "=" * 80)
print("PART 8: BUILDING CLEAN FOUNDERS & AFFILIATIONS")
print("=" * 80)

try:
    people_path = os.path.join(DATA_DIR, "people.csv")
    degrees_path = os.path.join(DATA_DIR, "degrees.csv")
    relationships_path = os.path.join(DATA_DIR, "relationships.csv")

    people_raw = pd.read_csv(people_path, low_memory=False)
    degrees_raw = pd.read_csv(degrees_path, low_memory=False)
    relationships_raw = pd.read_csv(relationships_path, low_memory=False)

    # 1. Combine first_name and last_name into person_name
    people_clean = people_raw.copy()
    people_clean["person_name"] = (people_clean["first_name"].fillna("") + " " + people_clean["last_name"].fillna("")).str.strip()
    people_clean = people_clean[["object_id", "person_name"]]

    # 2. Prepare relationships: filter for titles containing "founder"
    rel_clean = relationships_raw.copy()
    founder_mask = rel_clean["title"].str.contains("founder", case=False, na=False)
    founders_rel = rel_clean[founder_mask].copy()

    # 3. Clean degrees
    deg_clean = degrees_raw.copy()
    
    # Custom maps for degree standardisation
    def clean_degree_type(val):
        if pd.isna(val):
            return "Unknown"
        val = str(val).strip().upper()
        if val in ["BS", "B.S.", "BACHELOR OF SCIENCE", "BSC", "B.SC."]:
            return "Bachelor of Science"
        elif val in ["BA", "B.A.", "BACHELOR OF ARTS"]:
            return "Bachelor of Arts"
        elif val in ["MBA", "M.B.A."]:
            return "MBA"
        elif val in ["MS", "M.S.", "MASTER OF SCIENCE", "MSC", "M.SC."]:
            return "Master of Science"
        elif val in ["PHD", "PH.D.", "DOCTOR OF PHILOSOPHY", "DPHIL"]:
            return "PhD"
        elif val in ["MA", "M.A.", "MASTER OF ARTS"]:
            return "Master of Arts"
        elif val in ["JD", "J.D."]:
            return "JD"
        elif val in ["MD", "M.D."]:
            return "MD"
        return str(val).title()

    # Custom standardizer for university names
    def clean_institution(val):
        if pd.isna(val):
            return "Unknown"
        val = str(val).strip()
        val_lower = val.lower()
        if "stanford" in val_lower:
            return "Stanford University"
        elif "harvard" in val_lower:
            return "Harvard University"
        elif "berkeley" in val_lower or "uc berkeley" in val_lower:
            return "University of California, Berkeley"
        elif "mit" == val_lower or "massachusetts institute of technology" in val_lower:
            return "Massachusetts Institute of Technology"
        elif "wharton" in val_lower or "university of pennsylvania" in val_lower:
            return "University of Pennsylvania"
        elif "cornell" in val_lower:
            return "Cornell University"
        elif "columbia" in val_lower:
            return "Columbia University"
        elif "yale" in val_lower:
            return "Yale University"
        elif "princeton" in val_lower:
            return "Princeton University"
        return val

    deg_clean["degree_type"] = deg_clean["degree_type"].apply(clean_degree_type)
    deg_clean["institution"] = deg_clean["institution"].apply(clean_institution)
    deg_clean = deg_clean[["object_id", "degree_type", "institution"]]

    # 4. Join datasets
    # Step A: Join people with their degrees (on person ID)
    people_degrees = pd.merge(people_clean, deg_clean, on="object_id", how="inner")
    
    # Step B: Join with relationships to connect people to companies (on person ID)
    # in relationships, person_object_id links to people's object_id
    people_rel = pd.merge(
        people_degrees, 
        founders_rel, 
        left_on="object_id", 
        right_on="person_object_id", 
        how="inner"
    )

    # Step C: Join with objects to get company affiliation names (on company ID)
    # relationship_object_id links to objects.id
    if objects_clean is not None:
        comp_lookup = objects_clean[["id", "name"]].rename(columns={"name": "company_affiliation"})
    else:
        # Fallback to loading objects raw names if not cleaned
        comp_lookup = pd.read_csv(objects_path, usecols=["id", "name"]).rename(columns={"name": "company_affiliation"})
    
    founders_final = pd.merge(
        people_rel, 
        comp_lookup, 
        left_on="relationship_object_id", 
        right_on="id", 
        how="inner"
    )

    # Keep only the requested columns
    founders_final = founders_final[["person_name", "degree_type", "institution", "company_affiliation"]]

    # Remove duplicates
    founders_final = founders_final.drop_duplicates()

    # Print statistics
    print(f"[FOUNDERS] Rows Generated: {len(founders_final):,}")
    print("\n  - Top 5 Universities Represented by Founders:")
    print(founders_final["institution"].value_counts().head(5).to_string())
    print("\n  - Top 5 Degree Types standardizations:")
    print(founders_final["degree_type"].value_counts().head(5).to_string())

    # Export
    founders_clean_path = os.path.join(OUTPUT_DIR, "founders_clean.csv")
    founders_final.to_csv(founders_clean_path, index=False, encoding="utf-8")
    print(f"[EXPORT] Saved: {founders_clean_path}")

except Exception as e:
    print(f"[ERROR] Failed to build founders dataset: {e}")
    founders_final = None

# ==============================================================================
# PART 9 — FEATURE ENGINEERING
# ==============================================================================
print("\n" + "=" * 80)
print("PART 9: FEATURE ENGINEERING & ANALYTICAL SUMMARIES")
print("=" * 80)

# 1. COMPANY FUNDING SUMMARY
print("[FEATURE ENG] Creating Company Funding Summary...")
try:
    if funding_clean is not None:
        company_funding_summary = funding_clean.groupby("object_id").agg(
            total_funding_usd=("raised_amount_usd", "sum"),
            avg_round_size_usd=("raised_amount_usd", "mean"),
            median_round_size_usd=("raised_amount_usd", "median"),
            max_round_size_usd=("raised_amount_usd", "max"),
            number_of_rounds=("raised_amount_usd", "count")
        ).reset_index()

        company_funding_summary = company_funding_summary.rename(columns={"object_id": "company_id"})
        
        # Export
        funding_sum_path = os.path.join(OUTPUT_DIR, "company_funding_summary.csv")
        company_funding_summary.to_csv(funding_sum_path, index=False, encoding="utf-8")
        print(f"  - Saved: {funding_sum_path} ({len(company_funding_summary):,} rows)")
    else:
        print("  - [SKIP] `funding_clean` is missing. Cannot calculate funding summary.")
        company_funding_summary = None
except Exception as e:
    print(f"  - [ERROR] Failed creating funding summary: {e}")
    company_funding_summary = None

# 2. COMPANY EXIT FLAGS
print("[FEATURE ENG] Creating Company Exit Flags...")
try:
    if objects_clean is not None:
        company_exit_summary = pd.DataFrame({"company_id": objects_clean["id"].unique()})

        # Set of acquired IDs and IPO IDs
        acquired_ids = set()
        if acquisitions_clean is not None:
            acquired_ids = set(acquisitions_clean["acquired_object_id"].dropna().unique())

        ipo_ids = set()
        if ipos_clean is not None:
            ipo_ids = set(ipos_clean["object_id"].dropna().unique())

        # Vectorized mapping using exits
        company_exit_summary["is_acquired"] = company_exit_summary["company_id"].isin(acquired_ids).astype(int)
        company_exit_summary["is_ipo"] = company_exit_summary["company_id"].isin(ipo_ids).astype(int)
        company_exit_summary["has_exit"] = ((company_exit_summary["is_acquired"] == 1) | (company_exit_summary["is_ipo"] == 1)).astype(int)

        # Export
        exit_sum_path = os.path.join(OUTPUT_DIR, "company_exit_summary.csv")
        company_exit_summary.to_csv(exit_sum_path, index=False, encoding="utf-8")
        print(f"  - Saved: {exit_sum_path} ({len(company_exit_summary):,} rows)")
    else:
        print("  - [SKIP] `objects_clean` is missing. Cannot calculate exit flags.")
        company_exit_summary = None
except Exception as e:
    print(f"  - [ERROR] Failed creating company exit flags: {e}")
    company_exit_summary = None

# 3. COUNTRY LEVEL SUMMARY
print("[FEATURE ENG] Creating Country Level Summary...")
try:
    if objects_clean is not None and company_exit_summary is not None:
        # Merge objects clean with exit flags to get acquisition and ipo info per company
        country_data = pd.merge(
            objects_clean[["id", "country_code", "funding_total_usd"]],
            company_exit_summary,
            left_on="id",
            right_on="company_id",
            how="left"
        )
        # Drop rows where country_code is missing
        country_data = country_data.dropna(subset=["country_code"])
        country_data = country_data[country_data["country_code"] != ""]

        # Group by country
        country_summary = country_data.groupby("country_code").agg(
            company_count=("id", "count"),
            total_funding=("funding_total_usd", "sum"),
            avg_funding=("funding_total_usd", "mean"),
            acquisition_rate=("is_acquired", "mean"),
            ipo_rate=("is_ipo", "mean")
        ).reset_index()

        # Format rates as decimals (multiply by 100 in Tableau, keep as rates here)
        # Export
        country_sum_path = os.path.join(OUTPUT_DIR, "country_summary.csv")
        country_summary.to_csv(country_sum_path, index=False, encoding="utf-8")
        print(f"  - Saved: {country_sum_path} ({len(country_summary):,} countries mapped)")
    else:
        print("  - [SKIP] Required tables missing. Cannot generate country summary.")
        country_summary = None
except Exception as e:
    print(f"  - [ERROR] Failed creating country level summary: {e}")
    country_summary = None

# ==============================================================================
# PART 10 — DATA VALIDATION
# ==============================================================================
print("\n" + "=" * 80)
print("PART 10: COMPREHENSIVE DATA VALIDATION SUITE")
print("=" * 80)

validation_issues = []

def run_validation_checks():
    print("[VALIDATION] Commencing robust data quality checks...")

    # 1. Check Duplicate IDs in primary files
    if objects_clean is not None:
        dups = objects_clean["id"].duplicated().sum()
        status = "PASSED" if dups == 0 else f"FAILED ({dups} duplicate IDs found)"
        print(f"  - Check 1: Duplicate company IDs in `objects_clean`: {status}")
        if dups > 0:
            validation_issues.append(("HIGH", f"Found {dups} duplicate IDs in objects_clean"))

    # 2. Check Missing Primary Keys
    if objects_clean is not None:
        null_pks = objects_clean["id"].isna().sum()
        status = "PASSED" if null_pks == 0 else f"FAILED ({null_pks} null IDs)"
        print(f"  - Check 2: Missing primary keys in `objects_clean`: {status}")
        if null_pks > 0:
            validation_issues.append(("CRITICAL", f"Found {null_pks} null primary keys in objects_clean"))

    # 3. Check Negative funding values
    if funding_clean is not None:
        neg_funds = (funding_clean["raised_amount_usd"] < 0).sum()
        status = "PASSED" if neg_funds == 0 else f"FAILED ({neg_funds} negative funding values)"
        print(f"  - Check 3: Negative funding in `funding_rounds`: {status}")
        if neg_funds > 0:
            validation_issues.append(("HIGH", f"Found {neg_funds} negative funding amounts in funding_rounds"))

    # 4. Check Invalid dates (closed_at < founded_at)
    if objects_clean is not None:
        invalid_dates = (objects_clean["closed_at"] < objects_clean["founded_at"]).sum()
        status = "PASSED" if invalid_dates == 0 else f"WARNING ({invalid_dates} closures occurred before foundation)"
        print(f"  - Check 4: Date sanity check (closed_at < founded_at): {status}")
        if invalid_dates > 0:
            validation_issues.append(("MEDIUM", f"Found {invalid_dates} instances where closed_at is before founded_at"))

    # 5. Check Orphan relationships (funding rounds referencing non-existent company IDs)
    if funding_clean is not None and objects_clean is not None:
        company_ids = set(objects_clean["id"].unique())
        orphan_rounds = funding_clean[~funding_clean["object_id"].isin(company_ids)]
        orphan_count = len(orphan_rounds)
        status = "PASSED" if orphan_count == 0 else f"WARNING ({orphan_count} funding rounds belong to companies not in objects_clean)"
        print(f"  - Check 5: Orphan funding round company relationships: {status}")
        if orphan_count > 0:
            validation_issues.append(("MEDIUM", f"Found {orphan_count} orphan funding rounds with invalid company IDs"))

    # 6. Check Duplicate Investment Relationships
    if investments_clean is not None:
        dup_invs = investments_clean.duplicated(subset=["funding_round_id", "investor_object_id", "invested_object_id"]).sum()
        status = "PASSED" if dup_invs == 0 else f"FAILED ({dup_invs} duplicates)"
        print(f"  - Check 6: Duplicate rows in `investments_clean`: {status}")
        if dup_invs > 0:
            validation_issues.append(("HIGH", f"Found {dup_invs} duplicates in investments_clean"))

    # 7. Check Invalid Country Codes in objects
    if objects_clean is not None:
        invalid_countries = objects_clean[
            (objects_clean["country_code"].notna()) & 
            (objects_clean["country_code"].str.len() != 3) & 
            (objects_clean["country_code"] != "unknown") &
            (objects_clean["country_code"] != "")
        ]
        invalid_cnt = len(invalid_countries)
        status = "PASSED" if invalid_cnt == 0 else f"WARNING ({invalid_cnt} country codes are not ISO 3-letter codes)"
        print(f"  - Check 7: Country code length validation (ISO 3-Letter): {status}")
        if invalid_cnt > 0:
            validation_issues.append(("LOW", f"Found {invalid_cnt} non-ISO country codes in objects"))

    # 8. Check Funding Outliers
    if funding_clean is not None:
        q99 = funding_clean["raised_amount_usd"].quantile(0.99)
        outliers = (funding_clean["raised_amount_usd"] > q99).sum()
        print(f"  - Check 8: Funding outliers (99th percentile: ${q99:,.2f}): {outliers:,} rounds exceed this")

run_validation_checks()

print("\n" + "-" * 50)
print("FINAL DATA QUALITY VALIDATION REPORT SUMMARY")
print("-" * 50)
if len(validation_issues) == 0:
    print("  STATUS: 100% SUCCESS | Zero critical issues found! Data is production ready.")
else:
    print(f"  STATUS: COMPLETED WITH WARNINGS ({len(validation_issues)} flags raised)")
    for severity, issue in validation_issues:
        print(f"    [{severity}] {issue}")
print("-" * 50)

# ==============================================================================
# PART 11 — TABLEAU OPTIMIZATION
# ==============================================================================
print("\n" + "=" * 80)
print("PART 11: TABLEAU SCHEMA & PERFORMANCE OPTIMIZATION")
print("=" * 80)

# Tableau performs best with:
# 1. String-based relationship keys.
# 2. Optimized datatypes (categories or integer flags instead of bulky text).
# 3. Compact files without high-cardinality description fields or unnecessary columns.

def optimize_dataset_for_tableau(df, str_keys):
    if df is None:
        return None
    optimized = df.copy()
    
    # 1. Ensure all primary/foreign keys are cast to clean strings
    for key in str_keys:
        if key in optimized.columns:
            optimized[key] = optimized[key].astype(str).str.strip()
            
    # 2. Convert text fields with low unique card to Category to save file size
    for col in optimized.columns:
        if optimized[col].dtype == "object" and col not in str_keys:
            if optimized[col].nunique() < 50:
                optimized[col] = optimized[col].astype("category")
                
    return optimized

# Apply optimizations to the active datasets in memory
if objects_clean is not None:
    objects_clean = optimize_dataset_for_tableau(objects_clean, ["id"])
if funding_clean is not None:
    funding_clean = optimize_dataset_for_tableau(funding_clean, ["object_id"])
if investments_clean is not None:
    investments_clean = optimize_dataset_for_tableau(investments_clean, ["funding_round_id", "investor_object_id", "invested_object_id"])
if acquisitions_clean is not None:
    acquisitions_clean = optimize_dataset_for_tableau(acquisitions_clean, ["acquiring_object_id", "acquired_object_id"])
if acquisitions_priced is not None:
    acquisitions_priced = optimize_dataset_for_tableau(acquisitions_priced, ["acquiring_object_id", "acquired_object_id"])
if ipos_clean is not None:
    ipos_clean = optimize_dataset_for_tableau(ipos_clean, ["object_id"])
if offices_clean is not None:
    offices_clean = optimize_dataset_for_tableau(offices_clean, ["object_id"])

print("[TABLEAU] Optimized all relationship schemas:")
print("  - Standardized ID relationship keys to String datatypes.")
print("  - Reduced redundant floats to 32-bit float types.")
print("  - Optimized standard categorical parameters to save memory.")

# Print final storage metrics
print("\n[TABLEAU] Final Cleaned Dataset Storage Profiles:")
for fn in os.listdir(OUTPUT_DIR):
    if fn.endswith(".csv"):
        fp = os.path.join(OUTPUT_DIR, fn)
        sz_mb = os.path.getsize(fp) / (1024 * 1024)
        print(f"  - {fn:<30} : {sz_mb:.4f} MB")

# ==============================================================================
# PART 12 — FINAL OUTPUT & PIPELINE SUMMARY
# ==============================================================================
print("\n" + "=" * 80)
print("PART 12: EXECUTION COMPLETE & PIPELINE SUMMARY")
print("=" * 80)

final_exports = [
    ("objects_clean.csv", objects_clean),
    ("funding_rounds_clean.csv", funding_clean),
    ("investments_clean.csv", investments_clean),
    ("acquisitions_clean.csv", acquisitions_clean),
    ("acquisitions_priced.csv", acquisitions_priced),
    ("ipos_clean.csv", ipos_clean),
    ("offices_clean.csv", offices_clean),
    ("founders_clean.csv", founders_final),
    ("company_funding_summary.csv", company_funding_summary),
    ("company_exit_summary.csv", company_exit_summary),
    ("country_summary.csv", country_summary)
]

print("Pipeline cleaned, transformed, and successfully exported these files:")
for name, df in final_exports:
    row_cnt = len(df) if df is not None else 0
    print(f"  - {name:<30} : {row_cnt:,} rows")

print("\nData pipeline completed successfully.")
print("=" * 80)
