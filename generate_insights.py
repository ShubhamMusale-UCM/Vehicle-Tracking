"""
Integrated Insights Generator
=============================
Combines peak time analysis and vehicle classification trends into a unified report.
Can be run standalone or called from dashboard_server.py.

Usage:
    python generate_insights.py                      # Uses default paths
    python generate_insights.py --force              # Force regenerate even if recent
    
Outputs:
    vehicle_data/insights_combined_report.json       # Combined JSON report
    vehicle_data/insights_summary.html               # HTML dashboard for insights
    vehicle_data/peak_times_report.json              # Peak times detail
    vehicle_data/vehicle_classification_report.json  # Classification detail
"""

import subprocess
import json
from pathlib import Path
from datetime import datetime
import argparse
import sys

parser = argparse.ArgumentParser(description="Generate comprehensive vehicle tracking insights")
parser.add_argument('--force', action='store_true', help='Force regeneration')
parser.add_argument('--output', type=str, default='vehicle_data', help='Output directory')
args = parser.parse_args()

output_dir = Path(args.output)
output_dir.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# RUN BOTH ANALYSIS SCRIPTS
# ─────────────────────────────────────────────────────────────────────────────
print("[INFO] Running peak times analysis...")
try:
    result = subprocess.run(
        [sys.executable, "insights_peak_times.py", "--output", args.output],
        capture_output=True,
        text=True,
        timeout=30
    )
    if result.returncode != 0:
        print(f"[WARNING] Peak times analysis failed: {result.stderr}")
    else:
        print("[SUCCESS] Peak times analysis complete")
except Exception as e:
    print(f"[ERROR] Peak times analysis error: {e}")

print("\n[INFO] Running vehicle classification analysis...")
try:
    result = subprocess.run(
        [sys.executable, "insights_vehicle_classification.py", "--output", args.output],
        capture_output=True,
        text=True,
        timeout=30
    )
    if result.returncode != 0:
        print(f"[WARNING] Classification analysis failed: {result.stderr}")
    else:
        print("[SUCCESS] Vehicle classification analysis complete")
except Exception as e:
    print(f"[ERROR] Classification analysis error: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# LOAD AND COMBINE REPORTS
# ─────────────────────────────────────────────────────────────────────────────
peak_report = {}
class_report = {}

peak_path = output_dir / "peak_times_report.json"
if peak_path.exists():
    with open(peak_path) as f:
        peak_report = json.load(f)

class_path = output_dir / "vehicle_classification_report.json"
if class_path.exists():
    with open(class_path) as f:
        class_report = json.load(f)

# ─────────────────────────────────────────────────────────────────────────────
# CREATE COMBINED REPORT
# ─────────────────────────────────────────────────────────────────────────────
combined_report = {
    "generated_at": datetime.now().isoformat(),
    "report_version": "2.0",
    "peak_times": peak_report,
    "vehicle_classification": class_report,
    "executive_summary": {
        "total_events": class_report.get('summary', {}).get('total_events'),
        "date_range": {
            "start": peak_report.get('data_summary', {}).get('date_range_start'),
            "end": peak_report.get('data_summary', {}).get('date_range_end'),
        },
        "key_findings": [
            f"Peak traffic hour: {peak_report.get('peak_times', {}).get('peak_total_hour_formatted', 'N/A')}",
            f"Most common vehicle: {next(iter(class_report.get('vehicle_type_distribution', {})), 'N/A')}",
            f"Unauthorized vehicles: {class_report.get('summary', {}).get('total_unauthorized', 0)} ({class_report.get('summary', {}).get('unauthorized_percentage', 0)}%)",
        ]
    }
}

# Save combined report
combined_path = output_dir / "insights_combined_report.json"
with open(combined_path, 'w') as f:
    json.dump(combined_report, f, indent=2)
print(f"\n[SAVED] Combined report: {combined_path}")

# ─────────────────────────────────────────────────────────────────────────────
# CREATE HTML DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────
html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Vehicle Tracking - Insights Dashboard</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #0D1B2A 0%, #1a2f4a 100%);
            color: #e0e0e0;
            padding: 20px;
            min-height: 100vh;
        }}
        .container {{ max-width: 1400px; margin: 0 auto; }}
        .header {{
            text-align: center;
            margin-bottom: 30px;
            padding: 20px;
            border-bottom: 2px solid #06c9e4;
        }}
        .header h1 {{
            font-size: 2.5em;
            color: #06c9e4;
            margin-bottom: 10px;
        }}
        .header p {{
            color: #aaa;
            font-size: 0.9em;
        }}
        .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(350px, 1fr)); gap: 20px; margin-bottom: 30px; }}
        .card {{
            background: rgba(15, 35, 55, 0.8);
            border: 1px solid rgba(6, 201, 228, 0.3);
            border-radius: 8px;
            padding: 20px;
            backdrop-filter: blur(10px);
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        }}
        .card h3 {{
            color: #06c9e4;
            margin-bottom: 15px;
            font-size: 1.3em;
            border-bottom: 1px solid rgba(6, 201, 228, 0.2);
            padding-bottom: 10px;
        }}
        .stat {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin: 10px 0;
            padding: 8px 0;
            border-bottom: 1px solid rgba(255, 255, 255, 0.1);
        }}
        .stat-label {{ color: #aaa; font-size: 0.95em; }}
        .stat-value {{
            font-size: 1.5em;
            font-weight: bold;
            color: #06c9e4;
        }}
        .stat-percent {{
            background: rgba(6, 201, 228, 0.15);
            padding: 4px 8px;
            border-radius: 4px;
            color: #06c9e4;
            font-size: 0.85em;
        }}
        .alert {{ background: rgba(255, 100, 100, 0.1); border-left: 3px solid #ff6464; padding: 10px; margin: 10px 0; border-radius: 4px; }}
        .warning {{ background: rgba(255, 180, 0, 0.1); border-left: 3px solid #ffb400; padding: 10px; margin: 10px 0; border-radius: 4px; }}
        .success {{ background: rgba(100, 255, 100, 0.1); border-left: 3px solid #64ff64; padding: 10px; margin: 10px 0; border-radius: 4px; }}
        .chart-placeholder {{
            background: rgba(0, 0, 0, 0.3);
            border: 1px dashed rgba(6, 201, 228, 0.5);
            padding: 40px;
            text-align: center;
            color: #888;
            border-radius: 4px;
        }}
        .timeline {{
            display: flex;
            flex-wrap: wrap;
            gap: 5px;
        }}
        .timeline-hour {{
            flex: 1;
            min-width: 40px;
            background: rgba(6, 201, 228, 0.1);
            border: 1px solid rgba(6, 201, 228, 0.3);
            padding: 5px;
            text-align: center;
            font-size: 0.75em;
            border-radius: 3px;
            cursor: pointer;
            transition: all 0.3s ease;
        }}
        .timeline-hour:hover {{
            background: rgba(6, 201, 228, 0.3);
            transform: scale(1.05);
        }}
        .timeline-hour.peak {{
            background: rgba(255, 150, 0, 0.3);
            border-color: rgba(255, 150, 0, 0.8);
            color: #ffaa00;
            font-weight: bold;
        }}
        .insights-list {{
            list-style: none;
        }}
        .insights-list li {{
            background: rgba(0, 0, 0, 0.2);
            padding: 10px;
            margin: 8px 0;
            border-left: 3px solid #06c9e4;
            border-radius: 4px;
        }}
        .footer {{
            text-align: center;
            color: #666;
            font-size: 0.85em;
            margin-top: 40px;
            padding-top: 20px;
            border-top: 1px solid rgba(6, 201, 228, 0.2);
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🚗 Vehicle Tracking Analytics</h1>
            <p>Comprehensive Movement & Classification Insights</p>
            <p style="font-size: 0.8em; margin-top: 10px;">Updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        </div>

        <!-- DATA OVERVIEW -->
        <div class="grid">
            <div class="card">
                <h3>📊 Data Overview</h3>
                <div class="stat">
                    <span class="stat-label">Total Events</span>
                    <span class="stat-value">{combined_report.get('executive_summary', {}).get('total_events', 'N/A')}</span>
                </div>
                <div class="stat">
                    <span class="stat-label">Date Range</span>
                    <span class="stat-value" style="font-size: 0.9em;">{combined_report.get('executive_summary', {}).get('date_range', {}).get('start', 'N/A')} to {combined_report.get('executive_summary', {}).get('date_range', {}).get('end', 'N/A')}</span>
                </div>
                <div class="stat">
                    <span class="stat-label">Vehicle Types</span>
                    <span class="stat-value">{len(class_report.get('vehicle_type_distribution', {}))}</span>
                </div>
            </div>

            <div class="card">
                <h3>⏰ Peak Time Insights</h3>
                <div class="stat">
                    <span class="stat-label">Peak IN Hour</span>
                    <span class="stat-value" style="font-size: 1.1em;">{peak_report.get('peak_times', {}).get('peak_in_hour_formatted', 'N/A')}</span>
                </div>
                <div class="stat">
                    <span class="stat-label">Peak Total Hour</span>
                    <span class="stat-value" style="font-size: 1.1em;">{peak_report.get('peak_times', {}).get('peak_total_hour_formatted', 'N/A')}</span>
                </div>
                <div class="stat">
                    <span class="stat-label">Peak Day</span>
                    <span class="stat-value">{peak_report.get('daily_patterns', {}).get('peak_day', 'N/A')}</span>
                </div>
                <div class="stat">
                    <span class="stat-label">Traffic Trend</span>
                    <span class="stat-value">{peak_report.get('trend_analysis', {}).get('trend', 'N/A')}</span>
                </div>
            </div>

            <div class="card">
                <h3>🔒 Security Status</h3>
                <div class="stat">
                    <span class="stat-label">Unauthorized Vehicles</span>
                    <span class="stat-value">{class_report.get('summary', {}).get('total_unauthorized', 0)}</span>
                </div>
                <div class="stat">
                    <span class="stat-label">Unauthorized %</span>
                    <span class="stat-percent">{class_report.get('summary', {}).get('unauthorized_percentage', 0)}%</span>
                </div>
                <div class="stat">
                    <span class="stat-label">Authorized %</span>
                    <span class="stat-percent" style="background: rgba(100, 200, 100, 0.15); color: #64c864;">{100 - class_report.get('summary', {}).get('unauthorized_percentage', 0)}%</span>
                </div>
            </div>
        </div>

        <!-- VEHICLE CLASSIFICATION -->
        <div class="card" style="margin-bottom: 20px;">
            <h3>🚗 Vehicle Type Distribution</h3>
            <div class="grid" style="grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px;">
"""

# Add vehicle type stats
for cls, data in class_report.get('vehicle_type_distribution', {}).items():
    html_content += f"""
                <div style="background: rgba(0, 0, 0, 0.2); padding: 15px; border-radius: 4px; border-left: 3px solid #06c9e4;">
                    <div style="font-weight: bold; margin-bottom: 5px;">{cls}</div>
                    <div style="font-size: 1.8em; color: #06c9e4; margin-bottom: 5px;">{data['count']}</div>
                    <div style="color: #888; font-size: 0.85em;">{data['percentage']}% of total</div>
                </div>
"""

html_content += """
            </div>
        </div>

        <!-- AUTHORIZATION BY TYPE -->
        <div class="card" style="margin-bottom: 20px;">
            <h3>🔑 Authorization by Vehicle Type</h3>
"""

for cls, data in class_report.get('authorization_by_type', {}).items():
    auth_pct = data.get('authorized', {}).get('percentage', 0)
    unauth_pct = data.get('unauthorized', {}).get('percentage', 0)
    
    html_content += f"""
            <div style="background: rgba(0, 0, 0, 0.2); padding: 12px; margin: 10px 0; border-radius: 4px;">
                <div style="font-weight: bold; margin-bottom: 8px;">{cls}</div>
                <div style="display: flex; gap: 10px; font-size: 0.85em;">
                    <div style="flex: 1;">
                        <div style="background: rgba(100, 200, 100, 0.2); padding: 4px; border-radius: 3px;">
                            ✓ Authorized: <strong>{data['authorized']['count']}</strong> ({auth_pct}%)
                        </div>
                    </div>
                    <div style="flex: 1;">
                        <div style="background: rgba(255, 100, 100, 0.2); padding: 4px; border-radius: 3px;">
                            ✗ Unauthorized: <strong>{data['unauthorized']['count']}</strong> ({unauth_pct}%)
                        </div>
                    </div>
                </div>
            </div>
"""

# Add findings
if class_report.get('key_insights'):
    html_content += """
        </div>

        <!-- KEY INSIGHTS -->
        <div class="card" style="margin-bottom: 20px;">
            <h3>💡 Key Insights</h3>
            <ul class="insights-list">
"""
    for insight in class_report.get('key_insights', []):
        html_content += f"                <li>{insight}</li>\n"
    html_content += """
            </ul>
"""

html_content += """
        </div>

        <!-- PEAK HOURS TIMELINE -->
        <div class="card" style="margin-bottom: 20px;">
            <h3>📈 Hourly Traffic Pattern (24-Hour View)</h3>
            <div class="timeline">
"""

peak_hour = peak_report.get('peak_times', {}).get('peak_total_hour', -1)
for hour_data in peak_report.get('hourly_breakdown', []):
    is_peak = hour_data['hour'] == peak_hour
    peak_class = ' peak' if is_peak else ''
    html_content += f"""
                <div class="timeline-hour{peak_class}" title="{hour_data['time_range']}: {hour_data['total']} vehicles">
                    {hour_data['hour']:02d}
                </div>
"""

html_content += """
            </div>
            <p style="color: #888; font-size: 0.85em; margin-top: 10px;">Hours are color-coded. Peak hours shown in orange.</p>
        </div>

        <div class="footer">
            <p>This report was automatically generated by the Vehicle Tracking System.</p>
            <p>For detailed analysis, refer to JSON reports in vehicle_data/ directory.</p>
        </div>
    </div>
</body>
</html>
"""

html_path = output_dir / "insights_summary.html"
with open(html_path, 'w', encoding='utf-8') as f:
    f.write(html_content)
print(f"[SAVED] HTML dashboard: {html_path}")

print(f"\n[SUCCESS] All insights generated!")
print(f"\nGenerated files:")
print(f"  - {combined_path}")
print(f"  - {html_path}")
print(f"  - {peak_path}")
print(f"  - {class_path}")
