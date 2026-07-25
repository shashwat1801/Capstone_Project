import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# PATHS
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "roadsafetydata_final_ml_ready.csv"
PLOT_DIR = BASE_DIR / "outputs" / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR = BASE_DIR / "outputs" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# LOAD DATA
df = pd.read_csv(DATA_PATH)


# THEME
sns.set_theme(style="whitegrid", context="talk")
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.titleweight"] = "bold"
plt.rcParams["axes.titlesize"] = 16
plt.rcParams["axes.labelsize"] = 12


# Colors
BLUE = "#2563EB"
GREEN = "#16A34A"
YELLOW = "#F59E0B"
RED = "#DC2626"
severity_order = ["Slight Injury", "Serious Injury", "Fatal injury"]
severity_palette = {
    "Slight Injury": GREEN,
    "Serious Injury": YELLOW,
    "Fatal injury": RED,
}

print("=" * 60)
print("ROAD ACCIDENT HOTSPOT ANALYSIS")
print("=" * 60)


# PLOT GRAPHS


# 1. ACCIDENT SEVERITY DISTRIBUTION
plt.figure(figsize=(8, 5))
sns.countplot(
    data=df,
    x="Accident_severity",
    order=severity_order,
    hue="Accident_severity",
    palette=severity_palette,
    legend=False,
)
plt.title("Accident Severity Distribution")
plt.xlabel("Severity")
plt.ylabel("Accident Count")
plt.tight_layout()
plt.savefig(PLOT_DIR / "severity_distribution.png", dpi=300)
plt.close()


# 2. TOP 10 ACCIDENT CAUSES
top_causes = df["Cause_of_accident"].value_counts().head(10)
plt.figure(figsize=(12, 6))
sns.barplot(x=top_causes.values, y=top_causes.index, color=BLUE)
plt.title("Top 10 Causes of Road Accidents")
plt.xlabel("Number of Accidents")
plt.ylabel("Cause")
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(PLOT_DIR / "top_accident_causes.png", dpi=300)
plt.close()


# 3. WEATHER CONDITIONS
weather_order = df["Weather_conditions"].value_counts().index
plt.figure(figsize=(12, 5))
sns.countplot(
    data=df,
    x="Weather_conditions",
    order=weather_order,
    hue="Weather_conditions",
    palette="Blues",
    legend=False,
)
plt.xticks(rotation=35)
plt.title("Accidents by Weather Condition")
plt.tight_layout()
plt.savefig(PLOT_DIR / "weather_conditions.png", dpi=300)
plt.close()


# 4. TIME OF DAY
time_palette = {
    "Morning": "#FBBF24",
    "Afternoon": "#F59E0B",
    "Evening": "#FB923C",
    "Night": "#1E3A8A",
}
plt.figure(figsize=(8, 5))
sns.countplot(
    data=df,
    x="Time_of_Day",
    order=["Morning", "Afternoon", "Evening", "Night"],
    hue="Time_of_Day",
    palette=time_palette,
    legend=False,
)
plt.title("Accidents by Time of Day")
plt.tight_layout()
plt.savefig(PLOT_DIR / "time_of_day.png", dpi=300)
plt.close()


# 5. DRIVER AGE
age_order = df["Age_band_of_driver"].value_counts().index
plt.figure(figsize=(10, 5))
sns.countplot(
    data=df,
    x="Age_band_of_driver",
    order=age_order,
    hue="Age_band_of_driver",
    palette="Greens",
    legend=False,
)
plt.title("Accidents by Driver Age Group")
plt.tight_layout()
plt.savefig(PLOT_DIR / "driver_age.png", dpi=300)
plt.close()


# 6. ROAD SURFACE
surface_order = df["Road_surface_conditions"].value_counts().index
plt.figure(figsize=(11, 5))
sns.countplot(
    data=df,
    x="Road_surface_conditions",
    order=surface_order,
    hue="Road_surface_conditions",
    palette="crest",
    legend=False,
)
plt.xticks(rotation=30)
plt.title("Road Surface Conditions")
plt.tight_layout()
plt.savefig(PLOT_DIR / "road_surface.png", dpi=300)
plt.close()


# 7. SEVERITY VS WEATHER
plt.figure(figsize=(13, 6))
sns.countplot(
    data=df,
    x="Weather_conditions",
    hue="Accident_severity",
    order=weather_order,
    palette=severity_palette,
)
plt.xticks(rotation=35)
plt.title("Accident Severity by Weather Condition")
plt.xlabel("Weather Condition")
plt.ylabel("Accident Count")
plt.legend(title="Severity")
plt.tight_layout()
plt.savefig(PLOT_DIR / "severity_weather.png", dpi=300)
plt.close()


# 8. SEVERITY VS TIME OF DAY
plt.figure(figsize=(9, 5))
sns.countplot(
    data=df,
    x="Time_of_Day",
    hue="Accident_severity",
    order=["Morning", "Afternoon", "Evening", "Night"],
    palette=severity_palette,
)
plt.title("Accident Severity by Time of Day")
plt.xlabel("Time of Day")
plt.ylabel("Accident Count")

plt.tight_layout()
plt.savefig(PLOT_DIR / "severity_time.png", dpi=300)
plt.close()


# 9. ACCIDENT HOTSPOT HEATMAP
heatmap_data = pd.crosstab(df["Time_of_Day"], df["Weather_conditions"])
heatmap_data = heatmap_data.reindex(["Morning", "Afternoon", "Evening", "Night"])
plt.figure(figsize=(14, 6))

sns.heatmap(
    heatmap_data,
    annot=True,
    fmt="d",
    cmap="YlOrRd",
    linewidths=1,
    linecolor="white",
    annot_kws={"fontsize": 11, "fontweight": "bold"},
    cbar_kws={"label": "Number of Accidents"},
)

plt.title(
    "Road Accident Hotspots by Time of Day and Weather",
    fontsize=18,
    fontweight="bold",
    pad=15,
)
plt.xlabel("Weather Condition")
plt.ylabel("Time of Day")
plt.xticks(rotation=35, ha="right")
plt.yticks(rotation=0)

plt.tight_layout()
plt.savefig(PLOT_DIR / "hotspot_heatmap.png", dpi=300)
plt.close()


# 13. AREA RISK SCORE
risk = df.groupby("Area_accident_occurred").size().sort_values(ascending=False).head(10)
plt.figure(figsize=(11, 6))
sns.barplot(x=risk.values, y=risk.index, color="#DC2626")
plt.title("Top 10 High-Risk Accident Areas", fontsize=18, fontweight="bold")
plt.xlabel("Number of Accidents")
plt.ylabel("Area")


# Add labels
for i, value in enumerate(risk.values):
    plt.text(value + 5, i, str(value), va="center")
plt.grid(axis="x", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(PLOT_DIR / "high_risk_areas.png", dpi=300)
plt.close()


# 14. AREA VS TIME HOTSPOT
top_areas = df["Area_accident_occurred"].value_counts().head(10).index
time_area = pd.crosstab(
    df[df["Area_accident_occurred"].isin(top_areas)]["Area_accident_occurred"],
    df[df["Area_accident_occurred"].isin(top_areas)]["Time_of_Day"],
)
time_area = time_area.reindex(columns=["Morning", "Afternoon", "Evening", "Night"])
plt.figure(figsize=(12, 7))

sns.heatmap(
    time_area,
    annot=True,
    fmt="d",
    cmap="YlGnBu",
    linewidths=1,
    linecolor="white",
    annot_kws={"fontsize": 10, "fontweight": "bold"},
)
plt.title("Accident Hotspots by Area and Time of Day", fontsize=18, fontweight="bold")
plt.tight_layout()
plt.savefig(PLOT_DIR / "area_time_heatmap.png", dpi=300)
plt.close()


# 12. AREA HOTSPOT HEATMAP

# Select top 10 accident-prone areas
top_areas = df["Area_accident_occurred"].value_counts().head(10).index
area_heatmap = pd.crosstab(
    df[df["Area_accident_occurred"].isin(top_areas)]["Area_accident_occurred"],
    df[df["Area_accident_occurred"].isin(top_areas)]["Accident_severity"],
)


# Reorder severity columns
severity_order = ["Slight Injury", "Serious Injury", "Fatal injury"]
area_heatmap = area_heatmap.reindex(columns=severity_order)
plt.figure(figsize=(12, 7))

sns.heatmap(
    area_heatmap,
    annot=True,
    fmt="d",
    cmap="Reds",
    linewidths=1,
    linecolor="white",
    annot_kws={"fontsize": 10, "fontweight": "bold"},
    cbar_kws={"label": "Number of Accidents"},
)

plt.title("Accident Severity Hotspots by Area", fontsize=18, fontweight="bold", pad=15)
plt.xlabel("Accident Severity", fontweight="bold")
plt.ylabel("Area of Accident", fontweight="bold")
plt.tight_layout()
plt.savefig(PLOT_DIR / "area_hotspot_heatmap.png", dpi=300, bbox_inches="tight")
plt.close()


# 10. TOP ACCIDENT-PRONE AREAS
top_locations = df["Area_accident_occurred"].value_counts().head(10)
plt.figure(figsize=(12, 6))

sns.barplot(x=top_locations.values, y=top_locations.index, color="#EF4444")

plt.title("Top 10 Accident-Prone Areas")
plt.xlabel("Accident Count")
plt.ylabel("Area")

plt.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(PLOT_DIR / "top_accident_prone_areas.png", dpi=300)
plt.close()


# 11. TOP CAUSES BY SEVERITY
top10 = df["Cause_of_accident"].value_counts().head(10).index
plt.figure(figsize=(14, 7))

sns.countplot(
    data=df[df["Cause_of_accident"].isin(top10)],
    y="Cause_of_accident",
    hue="Accident_severity",
    order=top10,
    palette=severity_palette,
)

plt.title("Severity Distribution for Top Accident Causes")
plt.xlabel("Accident Count")
plt.ylabel("Cause of Accident")

plt.legend(title="Severity")
plt.tight_layout()
plt.savefig(PLOT_DIR / "severity_vs_top_causes.png", dpi=300)
plt.close()


# 12. SUMMARY TABLE
summary = pd.DataFrame(
    {
        "Metric": [
            "Total Accidents",
            "Unique Causes",
            "Unique Areas",
            "Unique Weather Conditions",
        ],
        "Value": [
            len(df),
            df["Cause_of_accident"].nunique(),
            df["Area_accident_occurred"].nunique(),
            df["Weather_conditions"].nunique(),
        ],
    }
)
summary.to_csv(REPORT_DIR / "hotspot_summary.csv", index=False)


# HOTSPOT ANALYSIS
print("HOTSPOT ANALYSIS COMPLETED")
print(f"\n Dataset Size : {len(df):,} accidents")
print("\n Generated Charts:\n")


for plot in sorted(PLOT_DIR.glob("*.png")):
    print(f"✓ {plot.name}")


print("\n Summary Report Saved : ")
print(" outputs/reports/hotspot_summary.csv")
print("\n Analysis Completed Successfully!")
