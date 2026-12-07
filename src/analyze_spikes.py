import pandas as pd
import numpy as np
from scipy import stats

# 1. Load dataset
df = pd.read_excel("data/ai_platform_performance.xlsx")

# 2. Clean column names and parse dates
df.columns = [c.strip() for c in df.columns]
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df = df.dropna(subset=["Inference Time", "Model Architecture", "Task Type"]).copy()
df = df.sort_values("Date").reset_index(drop=True)
df["Run_ID"] = df.index + 1

# 3. Define Latency Spikes (above 95th percentile)
p50 = df["Inference Time"].median()
p95 = df["Inference Time"].quantile(0.95)
p99 = df["Inference Time"].quantile(0.99)
df["Is_Spike"] = df["Inference Time"] > p95

print(f"Total Valid Runs: {len(df)}")
print(f"Median Latency (p50): {p50:.2f} ms")
print(f"Spike Threshold (p95): {p95:.2f} ms")
print(f"Extreme Spike Threshold (p99): {p99:.2f} ms")
print(f"Total Spikes Detected (>p95): {df['Is_Spike'].sum()}")

# 4. Summary stats by Task Type
summary = df.groupby("Task Type")["Inference Time"].agg(
    count="count",
    mean="mean",
    median="median",
    std="std",
    p95=lambda x: x.quantile(0.95),
    p99=lambda x: x.quantile(0.99)
)
print("\n--- Latency Summary by Task Type ---")
print(summary.round(2))

# 5. Non-parametric statistical test (Kruskal-Wallis across Task Types)
groups = [g["Inference Time"].values for _, g in df.groupby("Task Type")]
stat, p_val = stats.kruskal(*groups)
print(f"\nKruskal-Wallis Test across Task Types: H = {stat:.4f}, p-value = {p_val:.4e}")

# 6. Save cleaned dataset for the dashboard
df.to_csv("data/cleaned_inference_latency.csv", index=False)
print("\nSaved cleaned file to data/cleaned_inference_latency.csv")