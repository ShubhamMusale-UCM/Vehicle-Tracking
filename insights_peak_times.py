"""
Peak Time Identification Report Generator
=========================================
Analyzes vehicle_events.csv to identify:
- Peak hours for IN/OUT traffic
- Peak days for traffic volume
- Traffic distribution by hour
- Trend analysis

Usage:
    python insights_peak_times.py
    python insights_peak_times.py --input vehicle_data/vehicle_events.csv --output reports/
"""

import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
import json
import argparse
from collections import defaultdict

parser = argparse.ArgumentParser(description="Generate peak time insights")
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
print(f"[INFO] Date range: {df['Date'].min()} to {df['Date'].max()}")

# ── Ensure required columns ──────────────────────────────────────────────────
required_cols = ['Date', 'Hour', 'Direction', 'Vehicle_Class']
for col in required_cols:
    if col not in df.columns:
        print(f"[WARNING] Missing column: {col}")

# ── Convert types ────────────────────────────────────────────────────────────
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
df['Hour'] = pd.to_numeric(df['Hour'], errors='coerce')
df = df.dropna(subset=['Date', 'Hour'])
df['Hour'] = df['Hour'].astype(int)
df['DayOfWeek'] = df['Date'].dt.day_name()
df['DayOfWeekNum'] = df['Date'].dt.dayofweek

# ─────────────────────────────────────────────────────────────────────────────
# 1. HOURLY TRAFFIC PATTERNS
# ─────────────────────────────────────────────────────────────────────────────
hourly_in = df[df['Direction'] == 'IN'].groupby('Hour').size()
hourly_out = df[df['Direction'] == 'OUT'].groupby('Hour').size()
hourly_total = df.groupby('Hour').size()

peak_in_hour = hourly_in.idxmax() if len(hourly_in) > 0 else -1
peak_out_hour = hourly_out.idxmax() if len(hourly_out) > 0 else -1
peak_total_hour = hourly_total.idxmax() if len(hourly_total) > 0 else -1

print(f"\n[PEAK TIMES]")
print(f"  Peak IN Hour:    {peak_in_hour:02d}:00 ({int(hourly_in.max() if len(hourly_in) > 0 else 0)} vehicles)" if peak_in_hour >= 0 else "  Peak IN Hour:    No data")
print(f"  Peak OUT Hour:   {peak_out_hour:02d}:00 ({int(hourly_out.max() if len(hourly_out) > 0 else 0)} vehicles)" if peak_out_hour >= 0 else "  Peak OUT Hour:   No data")
print(f"  Peak Total Hour: {peak_total_hour:02d}:00 ({int(hourly_total.max() if len(hourly_total) > 0 else 0)} vehicles)" if peak_total_hour >= 0 else "  Peak Total Hour: No data")

# ─────────────────────────────────────────────────────────────────────────────
# 2. DAILY PATTERNS
# ─────────────────────────────────────────────────────────────────────────────
daily_traffic = df.groupby('DayOfWeek').size()
# Order by day of week
day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
daily_traffic = daily_traffic.reindex([d for d in day_order if d in daily_traffic.index])

peak_day = daily_traffic.idxmax() if len(daily_traffic) > 0 else "Unknown"
print(f"\n[PEAK DAYS]")
print(f"  Highest traffic day: {peak_day} ({int(daily_traffic.max())} vehicles)")

# ─────────────────────────────────────────────────────────────────────────────
# 3. HOURLY BREAKDOWN WITH TIME RANGES
# ─────────────────────────────────────────────────────────────────────────────
hourly_breakdown = []
for hour in range(24):
    mask = df['Hour'] == hour
    total_count = mask.sum()
    in_count = df[mask & (df['Direction'] == 'IN')].shape[0]
    out_count = df[mask & (df['Direction'] == 'OUT')].shape[0]
    
    time_start = f"{hour:02d}:00"
    time_end = f"{(hour+1)%24:02d}:00"
    time_range = f"{time_start}-{time_end}"
    
    hourly_breakdown.append({
        "hour": hour,
        "time_range": time_range,
        "total": int(total_count),
        "in": int(in_count),
        "out": int(out_count),
        "in_percentage": round(in_count / total_count * 100, 1) if total_count > 0 else 0,
    })

# ─────────────────────────────────────────────────────────────────────────────
# 4. TRAFFIC DISTRIBUTION INSIGHTS
# ─────────────────────────────────────────────────────────────────────────────
total_in = (df['Direction'] == 'IN').sum()
total_out = (df['Direction'] == 'OUT').sum()
total_vehicles = len(df)

# Find peak hours (top 3)
top_hours = hourly_total.nlargest(3)
peak_hours_list = [
    f"{int(h):02d}:00-{(int(h)+1)%24:02d}:00 ({int(count)} vehicles)"
    for h, count in top_hours.items()
]

# Find low traffic hours (bottom 3)
low_hours = hourly_total.nsmallest(3)
low_hours_list = [
    f"{int(h):02d}:00-{(int(h)+1)%24:02d}:00 ({int(count)} vehicles)"
    for h, count in low_hours.items()
]

# ─────────────────────────────────────────────────────────────────────────────
# 5. TREND ANALYSIS (if multi-day data)
# ─────────────────────────────────────────────────────────────────────────────
unique_dates = df['Date'].dt.date.nunique()
date_traffic = df.groupby(df['Date'].dt.date).size()
date_trend = "Unknown"
if len(date_traffic) >= 2:
    recent_avg = date_traffic.tail(3).mean()
    earlier_avg = date_traffic.head(3).mean()
    if recent_avg > earlier_avg * 1.1:
        date_trend = "Increasing"
    elif recent_avg < earlier_avg * 0.9:
        date_trend = "Decreasing"
    else:
        date_trend = "Stable"

# ─────────────────────────────────────────────────────────────────────────────
# 6. BUILD REPORT
# ─────────────────────────────────────────────────────────────────────────────
report = {
    "generated_at": datetime.now().isoformat(),
    "data_summary": {
        "total_events": int(total_vehicles),
        "total_in": int(total_in),
        "total_out": int(total_out),
        "in_percentage": round(total_in / total_vehicles * 100, 1),
        "out_percentage": round(total_out / total_vehicles * 100, 1),
        "unique_dates": int(unique_dates),
        "date_range_start": str(df['Date'].min().date()),
        "date_range_end": str(df['Date'].max().date()),
    },
    "peak_times": {
        "peak_in_hour": int(peak_in_hour),
        "peak_in_hour_formatted": f"{int(peak_in_hour):02d}:00-{(int(peak_in_hour)+1)%24:02d}:00",
        "peak_in_count": int(hourly_in.max()) if len(hourly_in) > 0 else 0,
        "peak_out_hour": int(peak_out_hour),
        "peak_out_hour_formatted": f"{int(peak_out_hour):02d}:00-{(int(peak_out_hour)+1)%24:02d}:00",
        "peak_out_count": int(hourly_out.max()) if len(hourly_out) > 0 else 0,
        "peak_total_hour": int(peak_total_hour),
        "peak_total_hour_formatted": f"{int(peak_total_hour):02d}:00-{(int(peak_total_hour)+1)%24:02d}:00",
        "peak_total_count": int(hourly_total.max()) if len(hourly_total) > 0 else 0,
        "top_3_peak_hours": peak_hours_list,
        "lowest_3_hours": low_hours_list,
    },
    "daily_patterns": {
        "peak_day": str(peak_day),
        "peak_day_count": int(daily_traffic.max()) if len(daily_traffic) > 0 else 0,
        "daily_breakdown": {
            day: int(daily_traffic[day]) 
            for day in day_order 
            if day in daily_traffic.index
        }
    },
    "trend_analysis": {
        "trend": date_trend,
        "description": f"Traffic is {date_trend.lower()} over the reporting period"
    },
    "hourly_breakdown": hourly_breakdown,
}

# ─────────────────────────────────────────────────────────────────────────────
# 7. SAVE REPORTS
# ─────────────────────────────────────────────────────────────────────────────
# JSON report
json_path = output_dir / "peak_times_report.json"
with open(json_path, 'w') as f:
    json.dump(report, f, indent=2)
print(f"\n[SAVED] JSON report: {json_path}")

# CSV report (hourly breakdown)
csv_data = pd.DataFrame(hourly_breakdown)
csv_path = output_dir / "hourly_traffic_breakdown.csv"
csv_data.to_csv(csv_path, index=False)
print(f"[SAVED] CSV report: {csv_path}")

# Text summary
txt_path = output_dir / "peak_times_summary.txt"
with open(txt_path, 'w') as f:
    f.write("=" * 70 + "\n")
    f.write("VEHICLE TRAFFIC PEAK TIMES REPORT\n")
    f.write("=" * 70 + "\n\n")
    
    f.write("DATA SUMMARY\n")
    f.write("-" * 70 + "\n")
    f.write(f"Total Events:        {report['data_summary']['total_events']}\n")
    f.write(f"IN Count:            {report['data_summary']['total_in']} ({report['data_summary']['in_percentage']}%)\n")
    f.write(f"OUT Count:           {report['data_summary']['total_out']} ({report['data_summary']['out_percentage']}%)\n")
    f.write(f"Date Range:          {report['data_summary']['date_range_start']} to {report['data_summary']['date_range_end']}\n")
    f.write(f"Unique Dates:        {report['data_summary']['unique_dates']}\n\n")
    
    f.write("PEAK TIME FINDINGS\n")
    f.write("-" * 70 + "\n")
    f.write(f"Peak IN Hour:        {report['peak_times']['peak_in_hour_formatted']} ({report['peak_times']['peak_in_count']} vehicles)\n")
    f.write(f"Peak OUT Hour:       {report['peak_times']['peak_out_hour_formatted']} ({report['peak_times']['peak_out_count']} vehicles)\n")
    f.write(f"Peak Total Hour:     {report['peak_times']['peak_total_hour_formatted']} ({report['peak_times']['peak_total_count']} vehicles)\n\n")
    
    f.write("TOP 3 BUSIEST HOURS\n")
    f.write("-" * 70 + "\n")
    for i, hour_str in enumerate(report['peak_times']['top_3_peak_hours'], 1):
        f.write(f"  {i}. {hour_str}\n")
    f.write("\n")
    
    f.write("LOWEST 3 TRAFFIC HOURS\n")
    f.write("-" * 70 + "\n")
    for i, hour_str in enumerate(report['peak_times']['lowest_3_hours'], 1):
        f.write(f"  {i}. {hour_str}\n")
    f.write("\n")
    
    f.write("DAILY PATTERNS\n")
    f.write("-" * 70 + "\n")
    f.write(f"Peak Day:            {report['daily_patterns']['peak_day']} ({report['daily_patterns']['peak_day_count']} vehicles)\n")
    f.write(f"Daily Breakdown:\n")
    for day, count in report['daily_patterns']['daily_breakdown'].items():
        f.write(f"  {day:12} : {count:5} vehicles\n")
    f.write("\n")
    
    f.write("TREND ANALYSIS\n")
    f.write("-" * 70 + "\n")
    f.write(f"Overall Trend:       {report['trend_analysis']['trend']}\n")
    f.write(f"Description:         {report['trend_analysis']['description']}\n")

print(f"[SAVED] Text summary: {txt_path}")

print(f"\n[SUCCESS] Peak times analysis complete!")
