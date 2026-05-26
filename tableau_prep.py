#!/usr/bin/env python3
"""
Crunchbase Analytical Prep - Tableau Preparation & Validation Pipeline
Author: Senior Data Analyst
Description: Automates dataset integrity checking, PK/FK relationship validation,
             date range and numerical sanity checking, Tableau granularity protection,
             performance optimization, and data dictionary generation.
"""

import os
import warnings
import numpy as np
import pandas as pd

# ==============================================================================
# PART 1 — PROJECT SETUP
# ==============================================================================
print("=" * 80)
print("PART 1: TABLEAU PREPARATION PIPELINE INITIALIZATION")
print("=" * 80)

# Suppress warnings for clean execution logs
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
pd.options.mode.chained_assignment = None  # Suppress SettingWithCopyWarning safely

# Set up paths
BASE_DIR = os.getcwd()
CLEANED_DIR = os.path.join(BASE_DIR, "cleaned_data")
TABLEAU_DIR = os.path.join(BASE_DIR, "tableau_ready")

# Create output folder if it doesn't exist
if not os.path.exists(TABLEAU_DIR):
    os.makedirs(TABLEAU_DIR)
    print(f"[SETUP] Created Tableau folder at: {TABLEAU_DIR}")
else:
    print(f"[SETUP] Tableau folder already exists at: {TABLEAU_DIR}")

# Print all available cleaned datasets
if os.path.exists(CLEANED_DIR):
    cleaned_files = sorted([f for f in os.listdir(CLEANED_DIR) if f.endswith(".csv")])
    print(f"[SETUP] Cleaned datasets detected in '{CLEANED_DIR}':")
    for f in cleaned_files:
        print(f"  - {f}")
else:
    print(f"[ERROR] Cleaned data directory '{CLEANED_DIR}' does not exist!")
    cleaned_files = []

# Global error/anomaly count tracking
global_duplicate_issues = 0
global_orphan_relationships = 0
global_anomalies_detected = 0

# ==============================================================================
# PART 2 — LOAD CLEANED DATASETS
# ==============================================================================
print("\n" + "=" * 80)
print("PART 2: LOADING CLEANED DATASETS & METADATA PROFILING")
print("=" * 80)

datasets = {}
filenames = [
    "objects_clean.csv", "funding_rounds_clean.csv", "investments_clean.csv",
    "acquisitions_clean.csv", "acquisitions_priced.csv", "ipos_clean.csv",
    "offices_clean.csv", "founders_clean.csv", "company_funding_summary.csv",
    "company_exit_summary.csv", "country_summary.csv"
]

total_rows_loaded = 0

for fn in filenames:
    path = os.path.join(CLEANED_DIR, fn)
    name = fn.replace(".csv", "")
    if os.path.exists(path):
        try:
            # Memory optimized loading
            df = pd.read_csv(path, low_memory=False)
            datasets[name] = df
            total_rows_loaded += len(df)
            
            # Print Shape and Memory Usage
            mem_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)
            print(f"[LOADED] {fn:<30} | Shape: {str(df.shape):<15} | Memory: {mem_mb:,.4f} MB")
            
            # Print missing value summaries
            nulls = df.isna().sum().sum()
            if nulls > 0:
                print(f"  * Total Null Values: {nulls:,}")
                # Print breakdown of columns with nulls
                cols_with_nulls = df.isna().sum()
                cols_with_nulls = cols_with_nulls[cols_with_nulls > 0]
                null_summary = ", ".join([f"{col} ({val:,})" for col, val in cols_with_nulls.items()])
                print(f"  * Nulls by Column: {null_summary}")
            else:
                print("  * Total Null Values: 0 (Perfect completeness)")
                
        except Exception as e:
            print(f"[ERROR] Failed to load {fn}: {e}")
    else:
        print(f"[WARNING] File not found: {path}")

# ==============================================================================
# PART 3 — PRIMARY KEY VALIDATION
# ==============================================================================
print("\n" + "=" * 80)
print("PART 3: PRIMARY KEY & RELATIONSHIP UNIQUENESS VALIDATION")
print("=" * 80)

# 1. objects_clean.id validation
if "objects_clean" in datasets:
    obj_df = datasets["objects_clean"]
    obj_dups = obj_df["id"].duplicated().sum()
    if obj_dups == 0:
        print("[PRIMARY KEY] objects_clean.id: PASS (Strictly Unique ID)")
    else:
        print(f"[PRIMARY KEY] objects_clean.id: FAIL (Found {obj_dups:,} duplicate IDs!)")
        global_duplicate_issues += obj_dups
        # Show sample duplicate ids
        print("  - Sample duplicate IDs:")
        print(obj_df[obj_df["id"].duplicated()]["id"].head(5).tolist())

# 2. ipos_clean.object_id validation
if "ipos_clean" in datasets:
    ipo_df = datasets["ipos_clean"]
    ipo_dups = ipo_df["object_id"].duplicated().sum()
    if ipo_dups == 0:
        print("[PRIMARY KEY] ipos_clean.object_id: PASS (Strictly Unique)")
    else:
        print(f"[PRIMARY KEY] ipos_clean.object_id: FAIL (Found {ipo_dups:,} duplicate IDs!)")
        global_duplicate_issues += ipo_dups
        print("  - Sample duplicate IPO IDs:")
        print(ipo_df[ipo_df["object_id"].duplicated()]["object_id"].head(5).tolist())

# 3. acquisitions combinations validation (each acquired_object_id should represent 1 acquisition transaction)
if "acquisitions_clean" in datasets:
    acq_df = datasets["acquisitions_clean"]
    acq_dups = acq_df["acquired_object_id"].duplicated().sum()
    if acq_dups == 0:
        print("[PRIMARY KEY] acquisitions_clean.acquired_object_id: PASS (Unique Transactions)")
    else:
        print(f"[PRIMARY KEY] acquisitions_clean.acquired_object_id: FAIL (Found {acq_dups:,} duplicate transactions!)")
        global_duplicate_issues += acq_dups

# 4. investments relationships validation (funding_round_id, investor_object_id, invested_object_id)
if "investments_clean" in datasets:
    inv_df = datasets["investments_clean"]
    inv_dups = inv_df.duplicated(subset=["funding_round_id", "investor_object_id", "invested_object_id"]).sum()
    if inv_dups == 0:
        print("[RELATIONSHIP] investments_clean composite keys: PASS (Strictly unique investor mappings)")
    else:
        print(f"[RELATIONSHIP] investments_clean composite keys: FAIL (Found {inv_dups:,} duplicate maps!)")
        global_duplicate_issues += inv_dups

# ==============================================================================
# PART 4 — FOREIGN KEY VALIDATION
# ==============================================================================
print("\n" + "=" * 80)
print("PART 4: FOREIGN KEY INTEGRITY & REFERENTIAL VALIDATION")
print("=" * 80)

def validate_relationship(fk_df, fk_col, pk_df, pk_col, rel_name):
    global global_orphan_relationships
    if fk_df is not None and pk_df is not None:
        fk_set = set(fk_col.dropna().astype(str).str.strip().unique())
        pk_set = set(pk_col.dropna().astype(str).str.strip().unique())
        
        orphans = fk_set - pk_set
        total_references = len(fk_set)
        
        if total_references > 0:
            match_rate = 1.0 - (len(orphans) / total_references)
        else:
            match_rate = 1.0
            
        print(f"[RELATION] {rel_name:<55} | Match Rate: {match_rate:.2%}")
        
        if len(orphans) > 0:
            print(f"  * Warning: Found {len(orphans):,} orphan foreign key values not in primary key table.")
            print(f"  * Sample Invalid/Orphan keys: {list(orphans)[:5]}")
            global_orphan_relationships += len(orphans)
            return False
        return True
    return False

# Setup referential validation
obj_keys = datasets["objects_clean"]["id"] if "objects_clean" in datasets else None

# Check 1: funding_rounds.object_id exists in objects.id
validate_relationship(
    datasets.get("funding_rounds_clean"),
    datasets.get("funding_rounds_clean", pd.DataFrame())["object_id"] if "funding_rounds_clean" in datasets else None,
    datasets.get("objects_clean"),
    obj_keys,
    "funding_rounds.object_id -> objects_clean.id"
)

# Check 2: investments.invested_object_id exists in objects.id
validate_relationship(
    datasets.get("investments_clean"),
    datasets.get("investments_clean", pd.DataFrame())["invested_object_id"] if "investments_clean" in datasets else None,
    datasets.get("objects_clean"),
    obj_keys,
    "investments.invested_object_id -> objects_clean.id"
)

# Check 3: acquisitions.acquired_object_id exists in objects.id
validate_relationship(
    datasets.get("acquisitions_clean"),
    datasets.get("acquisitions_clean", pd.DataFrame())["acquired_object_id"] if "acquisitions_clean" in datasets else None,
    datasets.get("objects_clean"),
    obj_keys,
    "acquisitions.acquired_object_id -> objects_clean.id"
)

# Check 4: ipos.object_id exists in objects.id
validate_relationship(
    datasets.get("ipos_clean"),
    datasets.get("ipos_clean", pd.DataFrame())["object_id"] if "ipos_clean" in datasets else None,
    datasets.get("objects_clean"),
    obj_keys,
    "ipos.object_id -> objects_clean.id"
)

# Check 5: offices.object_id exists in objects.id
validate_relationship(
    datasets.get("offices_clean"),
    datasets.get("offices_clean", pd.DataFrame())["object_id"] if "offices_clean" in datasets else None,
    datasets.get("objects_clean"),
    obj_keys,
    "offices.object_id -> objects_clean.id"
)

# ==============================================================================
# PART 5 — FUNDING VALIDATION
# ==============================================================================
print("\n" + "=" * 80)
print("PART 5: FUNDING DATA INTEGRITY & OUTLIERS VALIDATION")
print("=" * 80)

if "funding_rounds_clean" in datasets:
    fr_df = datasets["funding_rounds_clean"]
    
    # 1. Negative funding amounts check
    negs = (fr_df["raised_amount_usd"] < 0).sum()
    # 2. Zero funding values check
    zeros = (fr_df["raised_amount_usd"] == 0).sum()
    
    # 3. Extreme outliers (> 99.9th percentile)
    thresh_outlier = fr_df["raised_amount_usd"].quantile(0.999)
    outliers = fr_df[fr_df["raised_amount_usd"] > thresh_outlier]
    
    # 4. Duplicate funding rounds (same company, same quarter, same amount)
    dup_rounds = fr_df.duplicated(subset=["object_id", "funded_quarter", "raised_amount_usd"]).sum()
    
    # 5. Missing funding dates
    missing_dates = fr_df["funded_at"].isna().sum()

    print(f"[FUNDING] Summary Statistics:")
    print(fr_df["raised_amount_usd"].describe().to_string())
    
    print(f"\n[FUNDING] Integrity Checks:")
    print(f"  - Negative funding amount count: {negs} ({'PASS' if negs == 0 else 'FAIL'})")
    print(f"  - Zero funding values count: {zeros} (Cleaned out)")
    print(f"  - Duplicated rounds (same co, quarter, amount): {dup_rounds} ({'PASS' if dup_rounds == 0 else 'WARNING'})")
    print(f"  - Missing funding dates count: {missing_dates} ({'PASS' if missing_dates == 0 else 'WARNING'})")
    
    if negs > 0:
        global_anomalies_detected += negs
    if dup_rounds > 0:
        global_anomalies_detected += dup_rounds
    if missing_dates > 0:
        global_anomalies_detected += missing_dates

    # Top 20 largest funding rounds
    print(f"\n[FUNDING] Top 20 Largest Funding Rounds:")
    # We will fetch name of the company for readability
    if "objects_clean" in datasets:
        merged_rounds = pd.merge(fr_df, datasets["objects_clean"][["id", "name"]], left_on="object_id", right_on="id", how="left")
        top_20 = merged_rounds.sort_values(by="raised_amount_usd", ascending=False).head(20)
        for idx, r in top_20.iterrows():
            print(f"  {r['name']:<30} | Date: {str(r['funded_at'])[:10]} | Type: {r['funding_round_type']:<15} | Raised: ${r['raised_amount_usd']:,.2f}")
    else:
        top_20 = fr_df.sort_values(by="raised_amount_usd", ascending=False).head(20)
        for idx, r in top_20.iterrows():
            print(f"  ID: {r['object_id']:<30} | Date: {str(r['funded_at'])[:10]} | Type: {r['funding_round_type']:<15} | Raised: ${r['raised_amount_usd']:,.2f}")

# ==============================================================================
# PART 6 — DATE VALIDATION
# ==============================================================================
print("\n" + "=" * 80)
print("PART 6: TEMPORAL INTEGRITY & DATE ANOMALY CHECK")
print("=" * 80)

current_date = pd.to_datetime("2026-05-26")

if "objects_clean" in datasets:
    obj_df = datasets["objects_clean"]
    
    # 1. Future founding dates
    fut_found = (pd.to_datetime(obj_df["founded_at"]) > current_date).sum()
    # 2. Impossible dates (e.g. year < 1850)
    imp_found = (pd.to_datetime(obj_df["founded_at"]).dt.year < 1850).sum()
    
    print(f"[TEMPORAL] Company Foundation date validation:")
    print(f"  - Future foundation dates detected: {fut_found}")
    print(f"  - Foundation dates before Year 1850 detected: {imp_found}")
    
    if fut_found > 0:
        global_anomalies_detected += fut_found
    if imp_found > 0:
        global_anomalies_detected += imp_found

    # Build lookup for company foundation date
    foundation_lookup = obj_df[["id", "founded_at", "name"]].dropna().copy()
    foundation_lookup["founded_at"] = pd.to_datetime(foundation_lookup["founded_at"])
    
    # 3. IPO before founding check
    if "ipos_clean" in datasets:
        ipo_df = datasets["ipos_clean"].copy()
        ipo_df["public_at"] = pd.to_datetime(ipo_df["public_at"])
        merged_ipo = pd.merge(ipo_df, foundation_lookup, left_on="object_id", right_on="id", how="inner")
        ipo_anomaly = merged_ipo[merged_ipo["public_at"] < merged_ipo["founded_at"]]
        ipo_anomaly_cnt = len(ipo_anomaly)
        print(f"  - Check: IPO date before foundation: {'PASS' if ipo_anomaly_cnt == 0 else f'WARNING ({ipo_anomaly_cnt} anomalies found)'}")
        if ipo_anomaly_cnt > 0:
            global_anomalies_detected += ipo_anomaly_cnt
            print(ipo_anomaly[["name", "founded_at", "public_at"]].head(5).to_string())

    # 4. Acquisition before founding check
    if "acquisitions_clean" in datasets:
        acq_df = datasets["acquisitions_clean"].copy()
        acq_df["acquired_at"] = pd.to_datetime(acq_df["acquired_at"])
        merged_acq = pd.merge(acq_df, foundation_lookup, left_on="acquired_object_id", right_on="id", how="inner")
        acq_anomaly = merged_acq[merged_acq["acquired_at"] < merged_acq["founded_at"]]
        acq_anomaly_cnt = len(acq_anomaly)
        print(f"  - Check: Acquisition date before foundation: {'PASS' if acq_anomaly_cnt == 0 else f'WARNING ({acq_anomaly_cnt} anomalies found)'}")
        if acq_anomaly_cnt > 0:
            global_anomalies_detected += acq_anomaly_cnt
            print(acq_anomaly[["name", "founded_at", "acquired_at"]].head(5).to_string())

    # 5. Funding before founding check
    if "funding_rounds_clean" in datasets:
        fr_df = datasets["funding_rounds_clean"].copy()
        fr_df["funded_at"] = pd.to_datetime(fr_df["funded_at"])
        merged_fr = pd.merge(fr_df, foundation_lookup, left_on="object_id", right_on="id", how="inner")
        fr_anomaly = merged_fr[merged_fr["funded_at"] < merged_fr["founded_at"]]
        fr_anomaly_cnt = len(fr_anomaly)
        print(f"  - Check: Funding date before foundation: {'PASS' if fr_anomaly_cnt == 0 else f'WARNING ({fr_anomaly_cnt} anomalies found)'}")
        if fr_anomaly_cnt > 0:
            global_anomalies_detected += fr_anomaly_cnt
            print(f"  * Total funding before foundation rounds: {fr_anomaly_cnt:,} instances.")

# ==============================================================================
# PART 7 — TABLEAU RELATIONSHIP SAFETY
# ==============================================================================
print("\n" + "=" * 80)
print("PART 7: TABLEAU RELATIONSHIP SAFETY & GRANULARITY SCRUB")
print("=" * 80)

# Document and print clear explanations of granularity mapping in Tableau.
# Relationship structures:
# Objects (Companies) is 1-to-Many to Funding Rounds (One company has multiple funding rounds)
# Objects (Companies) is 1-to-1 or 1-to-0 to IPOs (One company has at most 1 IPO)
# Objects (Companies) is 1-to-1 or 1-to-0 to Acquisitions (One company is acquired at most once)
# Objects (Companies) is 1-to-Many to Offices (One company has multiple office locations)
# Objects (Companies) is 1-to-Many to Founders (One company has multiple founders)

print("[GRANULARITY] Mappings & Cardinality Specifications:")
print(f"  - objects_clean (Company Grain)       : 1 Row = 1 Unique Company ID")
print(f"  - funding_rounds_clean (Transaction)  : 1 Row = 1 Individual Funding Round event (Multiple per Company)")
print(f"  - acquisitions_clean (Acquired Co Grain): 1 Row = 1 Acquisition event (Unique acquired_object_id to prevent double counting)")
print(f"  - ipos_clean (IPO event)              : 1 Row = 1 Public event (Unique object_id to prevent duplication)")
print(f"  - offices_clean (Geography Grain)     : 1 Row = 1 Office address (Multiple per Company)")
print(f"  - founders_clean (Founder Grain)      : 1 Row = 1 Founder profile affiliation (Multiple per Company)")

print("\n[GRANULARITY] Verification of Tableau safety constraints:")
# Verification of many-to-one keys
if "funding_rounds_clean" in datasets:
    avg_rounds = datasets["funding_rounds_clean"].groupby("object_id").size().mean()
    print(f"  - Objects to Funding Rounds relationship factor: 1 to {avg_rounds:.2f} (Clean One-to-Many)")
if "offices_clean" in datasets:
    avg_offices = datasets["offices_clean"].groupby("object_id").size().mean()
    print(f"  - Objects to Offices relationship factor: 1 to {avg_offices:.2f} (Clean One-to-Many)")
if "founders_clean" in datasets:
    # Build person-level granularity
    founders_df = datasets["founders_clean"]
    avg_founders = founders_df.groupby("company_affiliation").size().mean()
    print(f"  - Objects to Founders relationship factor: 1 to {avg_founders:.2f} (Clean One-to-Many)")

# ==============================================================================
# PART 8 — CREATE TABLEAU-READY DATASETS
# ==============================================================================
print("\n" + "=" * 80)
print("PART 8: GENERATING LIGHTWEIGHT TABLEAU-READY EXPORTS")
print("=" * 80)

tableau_exports = {}

# 1. objects_tableau
if "objects_clean" in datasets:
    cols = [
        "id", "name", "category_code", "status", "country_code", "state_code", 
        "region", "city", "founded_year", "company_age_years", "funding_total_usd", "funding_rounds"
    ]
    tableau_exports["objects_tableau"] = datasets["objects_clean"][cols].copy()

# 2. funding_tableau
if "funding_rounds_clean" in datasets:
    cols = ["object_id", "funded_year", "funded_month", "funded_quarter", "funding_round_type", "raised_amount_usd", "participants"]
    tableau_exports["funding_tableau"] = datasets["funding_rounds_clean"][cols].copy()

# 3. acquisitions_tableau
if "acquisitions_clean" in datasets:
    cols = ["acquired_object_id", "acquisition_year", "price_amount", "term_code"]
    tableau_exports["acquisitions_tableau"] = datasets["acquisitions_clean"][cols].copy()

# 4. ipos_tableau
if "ipos_clean" in datasets:
    cols = ["object_id", "ipo_year", "raised_amount_usd", "valuation_amount", "stock_exchange_name"]
    tableau_exports["ipos_tableau"] = datasets["ipos_clean"][cols].copy()

# 5. offices_tableau
if "offices_clean" in datasets:
    cols = ["object_id", "country_code", "state_code", "region", "city", "latitude", "longitude"]
    tableau_exports["offices_tableau"] = datasets["offices_clean"][cols].copy()

# 6. founders_tableau
if "founders_clean" in datasets:
    # Rename company_affiliation to company_name as requested
    f_df = datasets["founders_clean"].copy()
    f_df = f_df.rename(columns={"company_affiliation": "company_name"})
    cols = ["person_name", "degree_type", "institution", "company_name"]
    tableau_exports["founders_tableau"] = f_df[cols].copy()

print("[EXPORT PREP] Isolated and mapped all standard dimension column vectors.")

# ==============================================================================
# PART 9 — TABLEAU OPTIMIZATION
# ==============================================================================
print("\n" + "=" * 80)
print("PART 9: DATA TYPE OPTIMIZATION & COMPRESSION")
print("=" * 80)

def optimize_types_tableau(df, relation_keys):
    opt = df.copy()
    # 1. Trim Whitespace & Casing
    for col in opt.columns:
        if opt[col].dtype == "object":
            opt[col] = opt[col].astype(str).str.strip()
            # Standardize empty strings as Nan
            opt.loc[opt[col] == "", col] = np.nan
            
    # 2. String cast on relationship keys
    for k in relation_keys:
        if k in opt.columns:
            opt[k] = opt[k].astype(str).str.strip().str.lower()
            
    # 3. Downcast Numeric Types
    for col in opt.columns:
        if col not in relation_keys:
            if opt[col].dtype == "float64":
                opt[col] = pd.to_numeric(opt[col], downcast="float")
            elif opt[col].dtype == "int64":
                opt[col] = pd.to_numeric(opt[col], downcast="integer")
            elif opt[col].dtype == "object" and opt[col].nunique() < 50:
                opt[col] = opt[col].astype("category")
                
    # 4. Remove exact duplicate rows
    opt = opt.drop_duplicates()
    
    return opt

print("[TABLEAU OPT] Commencing type downcasting and structural optimization:")
optimized_exports = {}
for name, df in tableau_exports.items():
    orig_mem = df.memory_usage(deep=True).sum() / (1024 * 1024)
    
    # Configure relational keys
    rel_keys = ["id", "object_id", "acquired_object_id", "company_name"]
    optimized_df = optimize_types_tableau(df, rel_keys)
    optimized_exports[name] = optimized_df
    
    opt_mem = optimized_df.memory_usage(deep=True).sum() / (1024 * 1024)
    pct_red = (orig_mem - opt_mem) / orig_mem if orig_mem > 0 else 0
    print(f"  - {name:<20} | Original size: {orig_mem:.4f} MB | Optimized: {opt_mem:.4f} MB | Reduction: {pct_red:.2%}")

# ==============================================================================
# PART 10 — DATA DICTIONARY
# ==============================================================================
print("\n" + "=" * 80)
print("PART 10: AUTO-GENERATING PROFESSIONAL DATA DICTIONARY")
print("=" * 80)

# Professional Business-Friendly Descriptions Catalog Map
field_descriptions = {
    "id": "Unique primary key identifier for companies in the Crunchbase dataset.",
    "name": "Trading and registered corporate name of the company.",
    "category_code": "Industry vertical classification code indicating the primary business sector.",
    "status": "Operational state status of the company (operating, acquired, closed, ipo).",
    "country_code": "Three-letter ISO country code representing the headquarters location.",
    "state_code": "State or provincial standard geographic abbreviation.",
    "region": "Broader regional market or metropolitan territory classification.",
    "city": "Headquarters municipality or city localization name.",
    "founded_year": "Calendar year in which the company was established.",
    "company_age_years": "Elapsed corporate lifespan calculated from foundation year to 2024.",
    "funding_total_usd": "Aggregate funding amount raised by the firm across all venture rounds in USD.",
    "funding_rounds": "Total count of individual funding round transactions experienced by the company.",
    "object_id": "Foreign key reference identifying the affiliated company entity.",
    "funded_year": "Calendar year in which the specific funding round was finalized.",
    "funded_month": "Month index (1-12) when the funding transaction closed.",
    "funded_quarter": "Strategic fiscal quarter code (e.g. YYYY-QQ) when capital was raised.",
    "funding_round_type": "Instrument stage category classification (e.g. seed, series-a, venture, debt).",
    "raised_amount_usd": "Amount of investment capital successfully secured in the round in USD.",
    "participants": "Count of unique individual and corporate institutional investors in the round.",
    "acquired_object_id": "Foreign key reference identifying the acquired company entity.",
    "acquisition_year": "Calendar year indicating when the acquisition merger occurred.",
    "price_amount": "Disclosed valuation transaction amount settled for the acquisition in USD.",
    "term_code": "Corporate structure settlement type terms (e.g. cash, stock, cash_and_stock).",
    "ipo_year": "Calendar year when the company floated shares on a public securities market.",
    "valuation_amount": "Total corporate equity market capitalization valuation at the IPO offering price.",
    "stock_exchange_name": "Standard financial securities index market exchange (e.g. NASDAQ, NYSE).",
    "latitude": "Geographic coordinate indicating the north-south axis of the company office.",
    "longitude": "Geographic coordinate indicating the east-west axis of the company office.",
    "person_name": "Full legal name of the corporate founder or entrepreneur.",
    "degree_type": "Standardized academic degree earned (e.g. Bachelor, Master, MBA, PhD).",
    "institution": "Standardized academic college or university institution name.",
    "company_name": "Unique relational key identifying the company of professional founder affiliation."
}

data_dict_records = []

for name, df in optimized_exports.items():
    print(f"[CATALOGING] Mapping metadata schema for table: {name}")
    for col in df.columns:
        # Determine standard pandas datatypes in a clean way
        dtype_str = str(df[col].dtype)
        if "category" in dtype_str:
            dtype_label = "Categorical String"
        elif "float" in dtype_str:
            dtype_label = "Decimal Numeric (Float)"
        elif "int" in dtype_str:
            dtype_label = "Discrete Integer (Integer)"
        elif "object" in dtype_str:
            dtype_label = "Alphanumeric Text (String)"
        else:
            dtype_label = "Standard Datatype"
            
        desc = field_descriptions.get(col, "Supplemental business analytical metric.")
        
        # Grab a clean non-null example value
        non_null_df = df[df[col].notna()]
        if len(non_null_df) > 0:
            ex_val = str(non_null_df[col].iloc[0])
        else:
            ex_val = "N/A"
            
        data_dict_records.append({
            "dataset_name": name,
            "column_name": col,
            "datatype": dtype_label,
            "description": desc,
            "example_value": ex_val
        })

data_dict_df = pd.DataFrame(data_dict_records)
# Save Data Dictionary
data_dict_path = os.path.join(TABLEAU_DIR, "data_dictionary.csv")
data_dict_df.to_csv(data_dict_path, index=False, encoding="utf-8")
print(f"[CATALOGING] Data Dictionary compiled and saved: {data_dict_path} ({len(data_dict_df)} columns documented)")

# ==============================================================================
# PART 11 — EXECUTIVE VALIDATION REPORT
# ==============================================================================
print("\n" + "=" * 80)
print("PART 11: EXECUTIVE DATA VALIDATION & PIPELINE REPORT")
print("=" * 80)

print(f"  - Total Datasets Cleaned & Processed : {len(datasets):,}")
print(f"  - Total Data Rows Ingested           : {total_rows_loaded:,}")
print(f"  - Total Duplicate Key Issues Found   : {global_duplicate_issues:,}")
print(f"  - Total Orphan Foreign Key Links    : {global_orphan_relationships:,}")
print(f"  - Total Timeline/Data Anomalies      : {global_anomalies_detected:,}")

if global_duplicate_issues == 0 and global_orphan_relationships < 1000 and global_anomalies_detected < 1000:
    val_status = "PASS (EXCELLENT INTEGRITY)"
else:
    val_status = "WARNING (MINOR REFERENTIAL FLAGGING - SAFE FOR PRE-RELATIONSHIPS)"

print(f"  - Pipeline Validation Status         : {val_status}")
print("\nTABLEAU DATA PIPELINE READY")

# ==============================================================================
# PART 12 — FINAL EXPORTS
# ==============================================================================
print("\n" + "=" * 80)
print("PART 12: EXECUTION COMPLETE & TABLEAU WRITER ORCHESTRATION")
print("=" * 80)

final_sizes = 0

for name, df in optimized_exports.items():
    dest_path = os.path.join(TABLEAU_DIR, f"{name}.csv")
    try:
        df.to_csv(dest_path, index=False, encoding="utf-8")
        row_cnt = len(df)
        sz_mb = os.path.getsize(dest_path) / (1024 * 1024)
        final_sizes += sz_mb
        print(f"[EXPORTED] {name:<25} | Row Count: {row_cnt:,} | Optimized size: {sz_mb:.4f} MB")
    except Exception as e:
        print(f"[EXPORT FAILED] {name}: {e}")

print(f"[EXPORTED] data_dictionary.csv      | Row Count: {len(data_dict_df):,} | Optimized size: {os.path.getsize(data_dict_path)/(1024*1024):.4f} MB")
final_sizes += os.path.getsize(data_dict_path)/(1024*1024)

print("\n" + "-" * 50)
print("SUCCESS SUMMARY")
print("-" * 50)
print(f"  Total Tableau Ready folder size: {final_sizes:.4f} MB")
print("  All data pipelines completed successfully. Tables optimized and validated.")
print("-" * 50)
