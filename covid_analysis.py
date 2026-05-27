"""
=============================================================
  COVID-19 Data Analysis Project
  Dataset: https://www.kaggle.com/datasets/imdevskp/corona-virus-report
=============================================================
"""

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# 2. GRAPH STYLE
# ============================================================

sns.set(style="darkgrid")

OUTPUT_DIR = "covid_charts"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 3. LOAD DATA
# ============================================================

def load_data(filepath):

    print("\n=======================================================")
    print("  COVID-19 Data Analysis")
    print("=======================================================")

    print(f"\n[1/5] Loading dataset from '{filepath}' ...")

    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"\nFile not found: {filepath}\n"
            "Download dataset from:\n"
            "https://www.kaggle.com/datasets/imdevskp/corona-virus-report"
        )

    df = pd.read_csv(filepath)

    print(f"   ✔ Loaded {len(df):,} rows × {len(df.columns)} columns")
    print(f"   Columns: {list(df.columns)}")

    return df

# ============================================================
# 4. CLEAN DATA
# ============================================================

def clean_data(df):

    print("\n[2/5] Cleaning data ...")

    # Rename columns properly
    df.columns = [
        "province_state",
        "country",
        "lat",
        "lon",
        "date",
        "confirmed",
        "deaths",
        "recovered",
        "active",
        "who_region"
    ]

    print(f"   Renamed columns: {list(df.columns)}")

    # Convert date column
    df["date"] = pd.to_datetime(df["date"])

    print(
        f"   ✔ 'date' → datetime "
        f"(range: {df['date'].min().date()} → {df['date'].max().date()})"
    )

    # Drop unnecessary columns
    df.drop(columns=["lat", "lon", "province_state"], inplace=True)

    print("   ✔ Dropped columns: ['lat', 'lon', 'province_state']")

    # Fill missing values
    df["confirmed"] = df["confirmed"].fillna(0).astype(int)
    df["deaths"] = df["deaths"].fillna(0).astype(int)
    df["recovered"] = df["recovered"].fillna(0).astype(int)

    print(f"   ✔ Missing values handled ({len(df):,} rows remain)")

    # Active cases
    df["active"] = (
        df["confirmed"] -
        df["deaths"] -
        df["recovered"]
    )

    # Death rate
    df["death_rate_%"] = np.where(
        df["confirmed"] > 0,
        (df["deaths"] / df["confirmed"]) * 100,
        0
    ).round(2)

    # Recovery rate
    df["recovery_rate_%"] = np.where(
        df["confirmed"] > 0,
        (df["recovered"] / df["confirmed"]) * 100,
        0
    ).round(2)

    print("   ✔ Added columns: active, death_rate_%, recovery_rate_%")
    print(f"\n   Final shape: {df.shape}")

    return df

# ============================================================
# 5. BUILD DAILY DATA
# ============================================================

def build_global_daily(df):

    print("\n[3/5] Building global daily aggregates ...")

    daily = (
        df.groupby("date")[["confirmed", "deaths", "recovered", "active"]]
        .sum()
        .reset_index()
    )

    daily["new_confirmed"] = daily["confirmed"].diff().fillna(0)
    daily["new_deaths"] = daily["deaths"].diff().fillna(0)
    daily["new_recovered"] = daily["recovered"].diff().fillna(0)

    print(f"   ✔ {len(daily)} daily data points")

    return daily

# ============================================================
# 6. SUMMARY
# ============================================================

def print_summary(df, daily):

    print("\n[3/5] Summary Statistics")
    print("─────────────────────────────────────────────")

    latest = daily.iloc[-1]

    total_confirmed = int(latest["confirmed"])
    total_deaths = int(latest["deaths"])
    total_recovered = int(latest["recovered"])
    total_active = int(latest["active"])

    cfr = round((total_deaths / total_confirmed) * 100, 2)
    recovery_rate = round((total_recovered / total_confirmed) * 100, 2)

    peak_cases = int(daily["new_confirmed"].max())
    peak_day = daily.loc[daily["new_confirmed"].idxmax(), "date"]

    print(f"  Total Confirmed : {total_confirmed:,}")
    print(f"  Total Deaths    : {total_deaths:,} (CFR: {cfr}%)")
    print(f"  Total Recovered : {total_recovered:,} (Recovery Rate: {recovery_rate}%)")
    print(f"  Active Cases    : {total_active:,}")
    print(f"  Countries       : {df['country'].nunique()}")
    print(f"  Date Range      : {daily['date'].min().date()} → {daily['date'].max().date()}")
    print(f"  Peak Single Day : {peak_cases:,} ({peak_day.date()})")

    # Top countries
    top10 = (
        df.groupby("country")["confirmed"]
        .max()
        .sort_values(ascending=False)
        .head(10)
    )

    print("\nTop 10 Countries by Confirmed Cases:")

    for i, (country, cases) in enumerate(top10.items(), start=1):
        print(f"{i}. {country}: {cases:,}")

# ============================================================
# 7. VISUALIZATION FUNCTIONS
# ============================================================

def plot_confirmed(daily):

    plt.figure(figsize=(12, 6))

    sns.lineplot(
        x="date",
        y="confirmed",
        data=daily,
        color="blue"
    )

    plt.title("Daily Confirmed COVID-19 Cases")
    plt.xlabel("Date")
    plt.ylabel("Confirmed Cases")
    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.savefig(f"{OUTPUT_DIR}/01_confirmed_cases.png")

    plt.show()


def plot_deaths(daily):

    plt.figure(figsize=(12, 6))

    sns.lineplot(
        x="date",
        y="deaths",
        data=daily,
        color="red"
    )

    plt.title("Daily COVID-19 Deaths")
    plt.xlabel("Date")
    plt.ylabel("Deaths")
    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.savefig(f"{OUTPUT_DIR}/02_deaths.png")

    plt.show()


def plot_recovery(daily):

    plt.figure(figsize=(12, 6))

    sns.lineplot(
        x="date",
        y="recovered",
        data=daily,
        color="green"
    )

    plt.title("COVID-19 Recovery Trends")
    plt.xlabel("Date")
    plt.ylabel("Recovered Cases")
    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.savefig(f"{OUTPUT_DIR}/03_recovery.png")

    plt.show()


def plot_heatmap(daily):

    plt.figure(figsize=(8, 6))

    correlation = daily[
        ["confirmed", "deaths", "recovered", "active"]
    ].corr()

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm"
    )

    plt.title("COVID-19 Correlation Heatmap")

    plt.tight_layout()

    plt.savefig(f"{OUTPUT_DIR}/04_heatmap.png")

    plt.show()

# ============================================================
# 8. FINAL REPORT
# ============================================================

def print_conclusion():

    print("\n=======================================================")
    print("  FINAL CONCLUSION / REPORT")
    print("=======================================================")

    print("""
1. COVID-19 confirmed cases increased rapidly over time.

2. Death counts increased along with confirmed cases.

3. Recovery rates improved gradually during later stages.

4. Strong correlation exists between confirmed cases,
   deaths, and recoveries.

5. Visualizations helped identify trends clearly.

Charts saved inside:
./covid_charts/
""")

# ============================================================
# 9. MAIN FUNCTION
# ============================================================

def main():

    CSV_FILE = "covid_19_clean_complete.csv"

    # Step 1
    df = load_data(CSV_FILE)

    # Step 2
    df = clean_data(df)

    # Step 3
    daily = build_global_daily(df)

    # Step 4
    print_summary(df, daily)

    # Step 5
    print("\n[4/5] Creating visualizations ...")

    plot_confirmed(daily)
    plot_deaths(daily)
    plot_recovery(daily)
    plot_heatmap(daily)

    # Step 6
    print("\n[5/5] Generating final report ...")

    print_conclusion()

# ============================================================
# 10. RUN PROGRAM
# ============================================================

if __name__ == "__main__":
    main()