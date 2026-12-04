"""
Daily Ad Performance Pipeline

Reads the partner's daily ad-performance files and the campaign list from data/,
cleans them into one consistent table, and writes two gold tables to output/:

    gold_daily_campaign_performance.csv   one row per date per campaign
    gold_channel_summary.csv              one row per channel for the whole week

Run it with:
    python pipeline.py

Every run rebuilds the outputs from all files in data/ and overwrites the old ones,
so running it twice gives the same result, and a new ad_performance_YYYYMMDD.csv
dropped into data/ is picked up automatically.
"""
import re
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
OUTPUT_DIR = Path(__file__).parent / "output"

# The columns every daily file should end up with, in this order.
STANDARD_COLUMNS = ["report_date", "campaign_id", "region", "impressions", "clicks", "spend", "conversions"]

# Later files call the spend column "cost". Map any alternative names to the standard name.
COLUMN_RENAMES = {"cost": "spend"}

# Each campaign should have one row per region per day.
REGIONS_PER_CAMPAIGN = 4

# Every problem the pipeline finds and fixes is added here and printed at the end.
problems_found = []


def note(message):
    problems_found.append(message)


# ---------------------------------------------------------------------------
# Step 1: Read and clean each daily file
# ---------------------------------------------------------------------------

def read_csv(path):
    """Read a CSV with every value as text, so we control how numbers and dates are converted.

    One file (10/07) is saved as UTF-16 instead of UTF-8. A UTF-16 file starts with two
    special bytes (the "byte order mark"), so we look at those to pick the right encoding.
    """
    if path.read_bytes()[:2] in (b"\xff\xfe", b"\xfe\xff"):
        note(f"{path.name}: file is UTF-16 encoded instead of UTF-8; read it with the correct encoding")
        encoding = "utf-16"
    else:
        encoding = "utf-8-sig"  # plain UTF-8, also tolerates a UTF-8 byte order mark
    return pd.read_csv(path, dtype=str, encoding=encoding)


def parse_dates(values, file_name):
    """Convert date text to real dates. Most files use 2026-10-05; one uses 10/10/2026.

    We try each format explicitly rather than letting pandas guess, so a date like
    10/11/2026 can never be silently read as 10 November instead of October 11.
    """
    values = values.str.strip()
    iso_dates = pd.to_datetime(values, format="%Y-%m-%d", errors="coerce")
    us_dates = pd.to_datetime(values, format="%m/%d/%Y", errors="coerce")
    if us_dates.notna().any():
        note(f"{file_name}: dates written as MM/DD/YYYY instead of YYYY-MM-DD; converted")

    dates = iso_dates.fillna(us_dates)
    if dates.isna().any():
        raise ValueError(f"{file_name}: could not read some report_date values")
    return dates


def parse_numbers(values):
    """Convert number text to numbers, removing thousands separators ("17,092") and dollar signs ("$624.61")."""
    cleaned = values.str.replace(",", "", regex=False).str.replace("$", "", regex=False).str.strip()
    return pd.to_numeric(cleaned)  # raises an error if anything still isn't a number


def clean_daily_file(path):
    """Turn one raw daily file into a clean table with STANDARD_COLUMNS."""
    df = read_csv(path)

    # Column names: tidy them up and rename "cost" to "spend". Selecting columns by
    # name (below) also handles files where the columns are in a different order.
    df.columns = df.columns.str.strip().str.lower()
    renamed = [old for old in COLUMN_RENAMES if old in df.columns]
    if renamed:
        note(f"{path.name}: column(s) {renamed} renamed to the standard names; columns may be reordered")
    df = df.rename(columns=COLUMN_RENAMES)

    missing = [col for col in STANDARD_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"{path.name}: missing required columns {missing}")

    # Later files add a currency column. Everything is in USD; we have no exchange rates,
    # so stop if anything else ever shows up rather than mixing currencies.
    if "currency" in df.columns:
        currencies = set(df["currency"].dropna().str.strip().str.upper())
        if currencies - {"USD"}:
            raise ValueError(f"{path.name}: non-USD currency found: {currencies}")

    df = df[STANDARD_COLUMNS]  # keep only the standard columns, in the standard order

    # Drop rows that are completely empty (one appears in 10/06 as ",,,,,,").
    blank = df.isna().all(axis=1)
    if blank.any():
        note(f"{path.name}: {blank.sum()} completely blank row(s); dropped")
        df = df[~blank]

    # Text columns: remove stray spaces and make the casing consistent
    # ("C101  " -> "C101", " West" / "CENTRAL " / "east" -> "West" / "Central" / "East").
    campaign_id = df["campaign_id"].str.strip().str.upper()
    region = df["region"].str.strip().str.title()
    if (campaign_id != df["campaign_id"]).any() or (region != df["region"]).any():
        note(f"{path.name}: extra spaces / inconsistent capitalisation in campaign_id or region; cleaned")
    df = df.assign(campaign_id=campaign_id, region=region)

    df["report_date"] = parse_dates(df["report_date"], path.name)

    # Sanity check: every row should be for the date in the file name.
    match = re.search(r"(\d{8})", path.name)
    if match:
        file_date = pd.to_datetime(match.group(1), format="%Y%m%d")
        if (df["report_date"] != file_date).any():
            raise ValueError(f"{path.name}: contains rows for a different date than the file name")

    for col in ["impressions", "clicks", "spend", "conversions"]:
        df[col] = parse_numbers(df[col])

    # Blank conversions are left empty (unknown) rather than set to 0. See write-up.
    blank_conversions = df["conversions"].isna().sum()
    if blank_conversions:
        note(f"{path.name}: {blank_conversions} row(s) with blank conversions; left as unknown")

    if df[["impressions", "clicks", "spend"]].isna().any().any():
        raise ValueError(f"{path.name}: blank impressions, clicks or spend")

    return df


# ---------------------------------------------------------------------------
# Step 2: Combine all days and apply checks that need the full picture
# ---------------------------------------------------------------------------

def load_all_days():
    """Read every ad_performance_*.csv in data/ and stack them into one table."""
    paths = sorted(DATA_DIR.glob("ad_performance_*.csv"))
    if not paths:
        raise ValueError(f"no ad_performance_*.csv files found in {DATA_DIR}")
    rows = pd.concat([clean_daily_file(path) for path in paths], ignore_index=True)

    # Exact duplicate rows (10/08 repeats six rows): keep the first copy.
    duplicates = rows.duplicated()
    if duplicates.any():
        note(f"{duplicates.sum()} exact duplicate row(s) found; dropped the extra copies")
        rows = rows[~duplicates]

    # After that, each date + campaign + region should appear only once. If not, the
    # partner sent two different numbers for the same thing and we can't pick one.
    if rows.duplicated(["report_date", "campaign_id", "region"]).any():
        raise ValueError("same date/campaign/region appears more than once with different numbers")

    return rows


def load_campaigns():
    campaigns = pd.read_csv(DATA_DIR / "campaigns.csv", dtype=str)
    campaigns["campaign_id"] = campaigns["campaign_id"].str.strip().str.upper()
    return campaigns


def remove_unknown_campaigns(rows, campaigns):
    """Drop rows whose campaign isn't in campaigns.csv (C999 on 10/11), since they have no name or channel."""
    unknown = ~rows["campaign_id"].isin(campaigns["campaign_id"])
    if unknown.any():
        ids = sorted(rows.loc[unknown, "campaign_id"].unique())
        spend = rows.loc[unknown, "spend"].sum()
        note(f"campaign(s) {ids} not in campaigns.csv: {unknown.sum()} rows, ${spend:,.2f} spend; "
             "excluded from gold tables")
    return rows[~unknown]


def check_every_day_is_complete(rows):
    """Warn if a campaign is missing regions on any day, so a gap doesn't go unnoticed."""
    rows_per_campaign_day = rows.groupby(["report_date", "campaign_id"]).size()
    incomplete = rows_per_campaign_day[rows_per_campaign_day != REGIONS_PER_CAMPAIGN]
    for (day, campaign_id), count in incomplete.items():
        note(f"{campaign_id} on {day.date()} has {count} region rows instead of {REGIONS_PER_CAMPAIGN}")


# ---------------------------------------------------------------------------
# Step 3: Build the gold tables
# ---------------------------------------------------------------------------

def safe_divide(numerator, denominator):
    """Divide, but return blank instead of infinity when the denominator is 0."""
    return numerator / denominator.replace(0, float("nan"))


def sum_conversions(values):
    """Add up conversions, skipping blanks. Only blank if every value is blank."""
    return values.sum(min_count=1)


def build_daily_campaign_performance(rows, campaigns):
    daily = rows.groupby(["report_date", "campaign_id"], as_index=False).agg(
        impressions=("impressions", "sum"),
        clicks=("clicks", "sum"),
        spend=("spend", "sum"),
        conversions=("conversions", sum_conversions),
    )
    daily = daily.merge(campaigns[["campaign_id", "campaign_name", "channel"]], on="campaign_id")

    daily["conversions"] = daily["conversions"].astype("Int64")  # whole numbers (1, not 1.0) that can be blank
    daily["spend"] = daily["spend"].round(2)
    daily["ctr"] = safe_divide(daily["clicks"], daily["impressions"]).round(4)
    daily["cpc"] = safe_divide(daily["spend"], daily["clicks"]).round(2)
    daily["report_date"] = daily["report_date"].dt.date

    columns = ["report_date", "campaign_id", "campaign_name", "channel",
               "impressions", "clicks", "spend", "conversions", "ctr", "cpc"]
    return daily[columns].sort_values(["report_date", "campaign_id"]).reset_index(drop=True)


def build_channel_summary(daily):
    channel = daily.groupby("channel", as_index=False).agg(
        impressions=("impressions", "sum"),
        clicks=("clicks", "sum"),
        spend=("spend", "sum"),
        conversions=("conversions", sum_conversions),
    )
    channel["conversions"] = channel["conversions"].astype("Int64")
    channel["spend"] = channel["spend"].round(2)
    channel["ctr"] = safe_divide(channel["clicks"], channel["impressions"]).round(4)
    channel["cpc"] = safe_divide(channel["spend"], channel["clicks"]).round(2)
    channel["cpa"] = safe_divide(channel["spend"], channel["conversions"]).round(2)
    return channel.sort_values("channel").reset_index(drop=True)


def check_gold_tables(rows, daily, channel):
    """Final checks before writing. If any fail, nothing is written."""
    if daily.duplicated(["report_date", "campaign_id"]).any():
        raise ValueError("daily table has more than one row for a date + campaign")

    # The totals must be the same at every level, otherwise rows were lost or double counted.
    for col in ["impressions", "clicks", "spend", "conversions"]:
        totals = {round(rows[col].sum(), 2), round(daily[col].sum(), 2), round(channel[col].sum(), 2)}
        if len(totals) != 1:
            raise ValueError(f"{col} totals don't match between cleaned rows and gold tables: {totals}")


# ---------------------------------------------------------------------------
# Run everything
# ---------------------------------------------------------------------------

def main():
    campaigns = load_campaigns()
    rows = load_all_days()
    rows = remove_unknown_campaigns(rows, campaigns)
    check_every_day_is_complete(rows)

    daily = build_daily_campaign_performance(rows, campaigns)
    channel = build_channel_summary(daily)
    check_gold_tables(rows, daily, channel)

    OUTPUT_DIR.mkdir(exist_ok=True)
    daily.to_csv(OUTPUT_DIR / "gold_daily_campaign_performance.csv", index=False)
    channel.to_csv(OUTPUT_DIR / "gold_channel_summary.csv", index=False)

    print(f"Wrote {len(daily)} daily rows and {len(channel)} channel rows to {OUTPUT_DIR}")
    print("\nProblems found and handled:")
    for message in problems_found:
        print(f"  - {message}")


if __name__ == "__main__":
    main()
