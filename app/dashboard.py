import pandas as pd
import numpy as np
import plotly.express as px

# Load cleaned data
df = pd.read_csv("data/cleaned_inference_latency.csv")
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df["Year_Month"] = df["Date"].dt.to_period("M").astype(str)

p50 = df["Inference Time"].median()
p95 = df["Inference Time"].quantile(0.95)
df["Spike Status"] = np.where(df["Inference Time"] > p95, "Spike (>p95)", "Normal")

# Static 1: Histogram
fig1 = px.histogram(
    df, x="Inference Time", nbins=20, color="Spike Status",
    color_discrete_map={"Normal": "#3b82f6", "Spike (>p95)": "#ef4444"},
    title="Static 1: Inference Latency Distribution & Tail Spikes (p95)",
    labels={"Inference Time": "Inference Time (ms)"}
)
fig1.add_vline(x=p50, line_dash="dash", line_color="green", annotation_text="Median (p50)")
fig1.add_vline(x=p95, line_dash="dot", line_color="red", annotation_text="p95 Threshold")

# Static 2: Boxplot
fig2 = px.box(
    df, x="Model Architecture", y="Inference Time", color="Task Type",
    points="all", title="Static 2: Inference Latency Spread by Model & Task",
    labels={"Inference Time": "Inference Time (ms)"}
)

# Static 3: Scatter Plot
fig3 = px.scatter(
    df, x="GPU Memory Usage", y="Inference Time", color="Task Type",
    symbol="Spike Status", hover_data=["Model Architecture", "Platform Name"],
    title="Static 3: GPU Memory Load (GB) vs. Inference Latency (ms)",
    labels={"GPU Memory Usage": "GPU Memory Usage (GB)", "Inference Time": "Inference Time (ms)"}
)
fig3.add_hline(y=p95, line_dash="dot", line_color="red", annotation_text="p95 Spike Cutoff")

# Animation 1: Latency Spikes Over Time
anim1 = px.scatter(
    df.sort_values("Date"), x="Run_ID", y="Inference Time",
    animation_frame="Year_Month", color="Spike Status", size="GPU Memory Usage",
    hover_data=["Model Architecture", "Task Type", "Platform Name"],
    color_discrete_map={"Normal": "#3b82f6", "Spike (>p95)": "#ef4444"},
    range_y=[0, df["Inference Time"].max() * 1.15],
    title="Playable Animation 1: Latency Spikes Over Benchmark Timeline",
    labels={"Run_ID": "Sequential Run ID", "Inference Time": "Inference Time (ms)"}
)

# Animation 2: Model Comparison Across Tasks
agg = df.groupby(["Task Type", "Model Architecture"], as_index=False).agg(
    P95_Latency=("Inference Time", lambda x: x.quantile(0.95))
)
anim2 = px.bar(
    agg, x="Model Architecture", y="P95_Latency", color="Model Architecture",
    animation_frame="Task Type", range_y=[0, agg["P95_Latency"].max() * 1.15],
    title="Playable Animation 2: p95 Tail Latency by Model Across Task Types",
    labels={"P95_Latency": "p95 Tail Latency (ms)"}
)

# Combine all 5 interactive charts into one standalone HTML file
html_parts = [
    "<html><head><title>AIP-01: Inference Latency Spikes Dashboard</title>",
    "<style>body{font-family:Arial,sans-serif;max-width:1100px;margin:auto;padding:20px;background:#f8fafc;}",
    ".card{background:white;padding:20px;margin-bottom:25px;border-radius:10px;box-shadow:0 2px 6px rgba(0,0,0,0.08);}</style></head><body>",
    "<h1>AIP-01: Inference Latency Spikes Interactive Dashboard</h1>",
    "<p><b>Student:</b> Culata (TUPM-26-1838) | <b>Kruskal-Wallis Test:</b> H = 10.3367, p = 0.0351</p>"
]

for fig in [fig1, fig2, fig3, anim1, anim2]:
    html_parts.append(f"<div class='card'>{fig.to_html(full_html=False, include_plotlyjs='cdn')}</div>")

html_parts.append("</body></html>")

with open("dashboard.html", "w", encoding="utf-8") as f:
    f.write("\n".join(html_parts))

print("Successfully built dashboard.html! Double-click dashboard.html to open it in your browser.")