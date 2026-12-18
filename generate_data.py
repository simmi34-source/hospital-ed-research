import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.default_rng(42)
dates = pd.date_range("2024-01-01", "2025-12-31", freq="D")
n = len(dates)
dow = dates.dayofweek
trend = np.linspace(0, 9, n)
weekly = np.where(dow >= 5, -7, 0)
season = 10 * np.sin(2 * np.pi * np.arange(n) / 365.25)
noise = rng.normal(0, 8, n)
admissions = np.maximum(15, np.round(72 + trend + weekly + season + noise)).astype(int)
staff = np.maximum(5, np.ceil(admissions / 8)).astype(int)
df = pd.DataFrame({
    "date": dates,
    "admissions": admissions,
    "staff_required_estimate": staff,
    "day_of_week": dates.day_name(),
    "is_weekend": dow >= 5
})
Path("data").mkdir(exist_ok=True)
df.to_csv("data/hospital_ed_admissions.csv", index=False)
print(f"Created {len(df)} synthetic daily records.")
