"""
Vehicle Classification Trends Analysis
=======================================
Analyzes vehicle_events.csv to identify:
- Vehicle type distribution (Cars, Trucks, Motorcycles, Buses)
- Authorization status by vehicle type
- Unauthorized vehicle composition
- Vehicle class trends over time

Usage:
    python insights_vehicle_classification.py
    python insights_vehicle_classification.py --input vehicle_data/vehicle_events.csv --output reports/
"""

import pandas as pd
from pathlib import Path
from datetime import datetime
import json
import argparse
from collections import defaultdict

parser = argparse.ArgumentParser(description="Generate vehicle classification insights")
parser.add_argument('--input', type=str, default='vehicle_data/vehicle_events.csv',
                    help='Path to vehicle_events.csv')
parser.add_argument('--output', type=str, default='vehicle_data',
                    help='Output directory for reports')
args = parser.parse_args()

output_dir = Path(args.output)
output_dir.mkdir(parents=True, exist_ok=True)

# ── Load Data ────────────────────────────────────────────────────────────────
try:
    df = pd.read_csv(args.input)
    if df.empty:
        print("[ERROR] No data in CSV")
        exit(1)
except Exception as e:
    print(f"[ERROR] Failed to load CSV: {e}")
    exit(1)

print(f"[INFO] Loaded {len(df)} vehicle events")

# ── Ensure required columns ──────────────────────────────────────────────────
required_cols = ['Vehicle_Class', 'Direction', 'License_Plate']
for col in required_cols:
    if col not in df.columns:
        print(f"[WARNING] Missing column: {col}")

# Handle 'Authorized' column if it exists (CSV vs XLSX may differ)
if 'Authorized' not in df.columns:
    # Create from License_Plate if plate is empty, default to 'Unknown'
    df['Authorized'] = df['License_Plate'].fillna('').apply(
        lambda x: 'Unknown' if pd.isna(x) or x == '' else 'Yes'
    )

# ─────────────────────────────────────────────────────────────────────────────
# 1. OVERALL VEHICLE TYPE DISTRIBUTION
# ─────────────────────────────────────────────────────────────────────────────
vehicle_counts = df['Vehicle_Class'].value_counts().to_dict()
vehicle_total = len(df)

vehicle_distribution = {
    cls: {
        "count": int(count),
        "percentage": round(count / vehicle_total * 100, 1)
    }
    for cls, count in vehicle_counts.items()
}

print(f"\n[VEHICLE TYPES]")
for cls in sorted(vehicle_distribution.keys(), 
                  key=lambda x: vehicle_distribution[x]['count'], 
                  reverse=True):
    data = vehicle_distribution[cls]
    print(f"  {cls:15} : {data['count']:5} vehicles ({data['percentage']:5.1f}%)")

# ─────────────────────────────────────────────────────────────────────────────
# 2. AUTHORIZATION STATUS BY VEHICLE TYPE
# ─────────────────────────────────────────────────────────────────────────────
auth_by_type = {}

for cls in vehicle_counts.keys():
    cls_data = df[df['Vehicle_Class'] == cls]
    
    # Count authorized vs unauthorized
    if 'Authorized' in cls_data.columns:
        authorized = (cls_data['Authorized'].str.upper() == 'YES').sum()
        unauthorized = (cls_data['Authorized'].str.upper() == 'NO').sum()
        unknown = cls_data['Authorized'].isna().sum() | (cls_data['Authorized'].str.upper() == 'UNKNOWN').sum()
    else:
        # Fallback: use License_Plate as indicator
        authorized = cls_data['License_Plate'].notna().sum()
        unauthorized = 0
        unknown = cls_data['License_Plate'].isna().sum()
    
    total = len(cls_data)
    
    auth_by_type[cls] = {
        "total": int(total),
        "authorized": {
            "count": int(authorized),
            "percentage": round(authorized / total * 100, 1) if total > 0 else 0
        },
        "unauthorized": {
            "count": int(unauthorized),
            "percentage": round(unauthorized / total * 100, 1) if total > 0 else 0
        },
        "unknown": {
            "count": int(unknown),
            "percentage": round(unknown / total * 100, 1) if total > 0 else 0
        }
    }

print(f"\n[AUTHORIZATION BY VEHICLE TYPE]")
for cls in sorted(auth_by_type.keys()):
    data = auth_by_type[cls]
    print(f"  {cls}:")
    print(f"    Total:        {data['total']}")
    print(f"    Authorized:   {data['authorized']['count']} ({data['authorized']['percentage']}%)")
    print(f"    Unauthorized: {data['unauthorized']['count']} ({data['unauthorized']['percentage']}%)")
    print(f"    Unknown:      {data['unknown']['count']} ({data['unknown']['percentage']}%)")

# ─────────────────────────────────────────────────────────────────────────────
# 3. UNAUTHORIZED VEHICLE COMPOSITION
# ─────────────────────────────────────────────────────────────────────────────
# Get only unauthorized vehicles
if 'Authorized' in df.columns:
    unauth_df = df[df['Authorized'].str.upper() == 'NO']
else:
    unauth_df = df[df['License_Plate'].isna() | (df['License_Plate'] == '')]

unauth_composition = unauth_df['Vehicle_Class'].value_counts().to_dict() if len(unauth_df) > 0 else {}
unauth_total = len(unauth_df)

unauth_breakdown = {
    cls: {
        "count": int(count),
        "percentage": round(count / unauth_total * 100, 1) if unauth_total > 0 else 0
    }
    for cls, count in unauth_composition.items()
}

print(f"\n[UNAUTHORIZED VEHICLE COMPOSITION]")
print(f"Total unauthorized: {unauth_total}")
if len(unauth_breakdown) > 0:
    for cls in sorted(unauth_breakdown.keys(), 
                      key=lambda x: unauth_breakdown[x]['count'], 
                      reverse=True):
        data = unauth_breakdown[cls]
        print(f"  {cls:15} : {data['count']:5} ({data['percentage']:5.1f}%)")
else:
    print("  (No unauthorized vehicles)")

# ─────────────────────────────────────────────────────────────────────────────
# 4. VEHICLE TYPE BY DIRECTION (IN vs OUT)
# ─────────────────────────────────────────────────────────────────────────────
direction_by_type = {}

for cls in vehicle_counts.keys():
    cls_data = df[df['Vehicle_Class'] == cls]
    in_count = (cls_data['Direction'] == 'IN').sum()
    out_count = (cls_data['Direction'] == 'OUT').sum()
    total = len(cls_data)
    
    direction_by_type[cls] = {
        "total": int(total),
        "in": {
            "count": int(in_count),
            "percentage": round(in_count / total * 100, 1) if total > 0 else 0
        },
        "out": {
            "count": int(out_count),
            "percentage": round(out_count / total * 100, 1) if total > 0 else 0
        }
    }

print(f"\n[VEHICLE TYPE BY DIRECTION]")
for cls in sorted(direction_by_type.keys()):
    data = direction_by_type[cls]
    print(f"  {cls}:")
    print(f"    IN:  {data['in']['count']:5} ({data['in']['percentage']:5.1f}%)")
    print(f"    OUT: {data['out']['count']:5} ({data['out']['percentage']:5.1f}%)")

# ─────────────────────────────────────────────────────────────────────────────
# 5. KEY INSIGHTS
# ─────────────────────────────────────────────────────────────────────────────
insights = []

# Most common vehicle type
if vehicle_counts:
    most_common = max(vehicle_counts, key=vehicle_counts.get)
    insights.append(f"Most common vehicle: {most_common} ({vehicle_counts[most_common]} vehicles, {round(vehicle_counts[most_common]/vehicle_total*100, 1)}%)")

# 100% authorized types
for cls, data in auth_by_type.items():
    if data['authorized']['percentage'] == 100:
        insights.append(f"All {cls}s are authorized ({data['total']} total)")

# Most problematic type (highest unauthorized %)
problem_types = {
    cls: data['unauthorized']['percentage'] 
    for cls, data in auth_by_type.items() 
    if data['unauthorized']['count'] > 0
}
if problem_types:
    most_problematic = max(problem_types, key=problem_types.get)
    pct = problem_types[most_problematic]
    insights.append(f"Highest unauthorized rate: {most_problematic}s ({pct}% unauthorized)")

# Composition insight
if unauth_total > 0:
    if unauth_breakdown:
        dominant_unauth = max(unauth_breakdown, key=lambda x: unauth_breakdown[x]['percentage'])
        pct = unauth_breakdown[dominant_unauth]['percentage']
        insights.append(f"Unauthorized vehicles primarily: {dominant_unauth}s ({pct}%)")

# ─────────────────────────────────────────────────────────────────────────────
# 6. BUILD REPORT
# ─────────────────────────────────────────────────────────────────────────────
report = {
    "generated_at": datetime.now().isoformat(),
    "summary": {
        "total_vehicles": int(vehicle_total),
        "total_unauthorized": int(unauth_total),
        "unauthorized_percentage": round(unauth_total / vehicle_total * 100, 1),
        "unique_vehicle_types": len(vehicle_counts),
    },
    "vehicle_type_distribution": vehicle_distribution,
    "authorization_by_type": auth_by_type,
    "unauthorized_composition": unauth_breakdown,
    "direction_by_type": direction_by_type,
    "key_insights": insights,
}

# ─────────────────────────────────────────────────────────────────────────────
# 7. SAVE REPORTS
# ─────────────────────────────────────────────────────────────────────────────
# JSON report
json_path = output_dir / "vehicle_classification_report.json"
with open(json_path, 'w') as f:
    json.dump(report, f, indent=2)
print(f"\n[SAVED] JSON report: {json_path}")

# Text summary
txt_path = output_dir / "vehicle_classification_summary.txt"
with open(txt_path, 'w') as f:
    f.write("=" * 70 + "\n")
    f.write("VEHICLE CLASSIFICATION TRENDS REPORT\n")
    f.write("=" * 70 + "\n\n")
    
    f.write("EXECUTIVE SUMMARY\n")
    f.write("-" * 70 + "\n")
    f.write(f"Total Vehicles:          {report['summary']['total_vehicles']}\n")
    f.write(f"Unauthorized Vehicles:   {report['summary']['total_unauthorized']} ({report['summary']['unauthorized_percentage']}%)\n")
    f.write(f"Vehicle Types Found:     {report['summary']['unique_vehicle_types']}\n\n")
    
    f.write("VEHICLE TYPE DISTRIBUTION\n")
    f.write("-" * 70 + "\n")
    for cls in sorted(vehicle_distribution.keys(), 
                      key=lambda x: vehicle_distribution[x]['count'], 
                      reverse=True):
        data = vehicle_distribution[cls]
        f.write(f"{cls:20} : {data['count']:6} vehicles ({data['percentage']:5.1f}%)\n")
    f.write("\n")
    
    f.write("AUTHORIZATION STATUS BY VEHICLE TYPE\n")
    f.write("-" * 70 + "\n")
    for cls in sorted(auth_by_type.keys()):
        data = auth_by_type[cls]
        f.write(f"{cls}:\n")
        f.write(f"  Total:         {data['total']:6}\n")
        f.write(f"  Authorized:    {data['authorized']['count']:6} ({data['authorized']['percentage']:5.1f}%)\n")
        f.write(f"  Unauthorized:  {data['unauthorized']['count']:6} ({data['unauthorized']['percentage']:5.1f}%)\n")
        f.write(f"  Unknown:       {data['unknown']['count']:6} ({data['unknown']['percentage']:5.1f}%)\n")
        f.write("\n")
    
    f.write("UNAUTHORIZED VEHICLE COMPOSITION\n")
    f.write("-" * 70 + "\n")
    f.write(f"Total Unauthorized: {unauth_total}\n")
    if len(unauth_breakdown) > 0:
        for cls in sorted(unauth_breakdown.keys(), 
                          key=lambda x: unauth_breakdown[x]['count'], 
                          reverse=True):
            data = unauth_breakdown[cls]
            f.write(f"{cls:20} : {data['count']:6} ({data['percentage']:5.1f}%)\n")
    else:
        f.write("No unauthorized vehicles found\n")
    f.write("\n")
    
    f.write("KEY INSIGHTS\n")
    f.write("-" * 70 + "\n")
    for i, insight in enumerate(insights, 1):
        f.write(f"{i}. {insight}\n")

print(f"[SAVED] Text summary: {txt_path}")

print(f"\n[SUCCESS] Vehicle classification analysis complete!")
