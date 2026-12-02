"""Demo data generator: adds simulated sales rows for every missing day up to yesterday.

Use this when you have no Amazon seller account. It keeps data/sales.csv growing daily so the
board looks live. The numbers are simulated, NOT real Amazon figures.
"""
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

OUT, FLAG = Path("data/sales.csv"), Path("data/source.txt")
HISTORY_DAYS, KEEP_DAYS = 365, 730

PRODUCTS = [  # category, product, price, return rate, base rating, popularity
    ("Electronics", "Wireless Earbuds", 49, .09, 4.4, 9), ("Electronics", "Smart Speaker", 39, .07, 4.5, 8),
    ("Electronics", "USB-C Hub", 29, .11, 4.1, 7), ("Home & Kitchen", "Air Fryer", 89, .06, 4.6, 6),
    ("Home & Kitchen", "Coffee Grinder", 34, .05, 4.3, 5), ("Home & Kitchen", "Vacuum Sealer", 45, .08, 4.0, 4),
    ("Books", "Data Analysis Handbook", 32, .02, 4.7, 6), ("Books", "SQL Cookbook", 28, .02, 4.6, 5),
    ("Beauty", "Vitamin C Serum", 24, .04, 4.2, 7), ("Beauty", "Hair Dryer", 59, .10, 4.0, 4),
    ("Sports", "Yoga Mat", 27, .05, 4.5, 6), ("Sports", "Resistance Bands", 18, .06, 4.3, 5),
]
REGIONS = [("North America", .40), ("Europe", .27), ("Asia Pacific", .22), ("Latin America", .11)]


def day_rows(d: date) -> list[dict]:
    rng = np.random.default_rng(int(d.strftime("%Y%m%d")))   # same day always gives the same rows
    season = 1.3 if d.month == 12 else 1.15 if d.month == 11 else 1.0
    if d.month == 7 and d.day in (14, 15):
        season *= 2.2
    if d.month == 11 and d.day >= 27:
        season *= 1.8
    if d.weekday() >= 5:
        season *= 1.1
    growth = min(1.6, 1 + (d - date(2025, 12, 1)).days / 365 * .25)
    rows = []
    for cat, prod, price, rr, rat, pop in PRODUCTS:
        for reg, w in REGIONS:
            u = max(0, round(pop * w * 3 * season * growth * (.6 + rng.random() * .8)))
            rows.append({"date": d.isoformat(), "category": cat, "product": prod, "region": reg, "units": u,
                         "revenue": round(u * price * (.92 + rng.random() * .16), 2),
                         "returns": round(u * rr * (.6 + rng.random() * .8)),
                         "rating": round(min(5, max(3, rat + (rng.random() - .5) * .5)), 2)})
    return rows


yesterday = date.today() - timedelta(days=1)
old = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame()
start = pd.to_datetime(old["date"]).max().date() + timedelta(days=1) if len(old) else yesterday - timedelta(days=HISTORY_DAYS - 1)

new_rows = []
d = start
while d <= yesterday:
    new_rows += day_rows(d)
    d += timedelta(days=1)

if new_rows or not OUT.exists():
    df = pd.concat([old, pd.DataFrame(new_rows)], ignore_index=True)
    df = df[pd.to_datetime(df["date"]) >= pd.Timestamp(yesterday - timedelta(days=KEEP_DAYS))]
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)
FLAG.write_text("simulated\n")
print(f"Added {len(new_rows)} rows. Latest date: {yesterday}")
