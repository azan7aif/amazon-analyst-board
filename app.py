import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from statsmodels.tsa.holtwinters import ExponentialSmoothing

st.set_page_config(page_title="Amazon Sales Analyst Board", page_icon="📊", layout="wide")

REQUIRED = ["date", "category", "product", "region", "units", "revenue"]


@st.cache_data
def sample() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    products = [
        ("Electronics", "Wireless Earbuds", 49, .09, 4.4, 9),
        ("Electronics", "Smart Speaker", 39, .07, 4.5, 8),
        ("Electronics", "USB-C Hub", 29, .11, 4.1, 7),
        ("Home & Kitchen", "Air Fryer", 89, .06, 4.6, 6),
        ("Home & Kitchen", "Coffee Grinder", 34, .05, 4.3, 5),
        ("Home & Kitchen", "Vacuum Sealer", 45, .08, 4.0, 4),
        ("Books", "Data Analysis Handbook", 32, .02, 4.7, 6),
        ("Books", "SQL Cookbook", 28, .02, 4.6, 5),
        ("Beauty", "Vitamin C Serum", 24, .04, 4.2, 7),
        ("Beauty", "Hair Dryer", 59, .10, 4.0, 4),
        ("Sports", "Yoga Mat", 27, .05, 4.5, 6),
        ("Sports", "Resistance Bands", 18, .06, 4.3, 5),
    ]
    regions = [("North America", .40), ("Europe", .27), ("Asia Pacific", .22), ("Latin America", .11)]
    days = pd.date_range("2025-12-01", periods=365)
    rows = []
    for i, d in enumerate(days):
        s = 1.3 if d.month == 12 else 1.15 if d.month == 11 else 1.0
        if d.month == 7 and d.day in (14, 15):
            s *= 2.2
        if d.month == 11 and d.day >= 27:
            s *= 1.8
        if d.dayofweek >= 5:
            s *= 1.1
        g = 1 + i / 365 * .25
        for cat, prod, price, rr, rat, pop in products:
            for reg, w in regions:
                u = max(0, round(pop * w * 3 * s * g * (.6 + rng.random() * .8)))
                rows.append((d, cat, prod, reg, u, u * price * (.92 + rng.random() * .16),
                             round(u * rr * (.6 + rng.random() * .8)),
                             min(5, max(3, rat + (rng.random() - .5) * .5))))
    return pd.DataFrame(rows, columns=["date", "category", "product", "region", "units", "revenue", "returns", "rating"])


def read_upload(f) -> pd.DataFrame:
    df = pd.read_csv(f)
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}. Required: {', '.join(REQUIRED)}. Optional: returns, rating.")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    for c in ["units", "revenue"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    df["returns"] = pd.to_numeric(df["returns"], errors="coerce").fillna(0) if "returns" in df else 0
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce").fillna(0) if "rating" in df else 0
    if df.empty:
        raise ValueError("No valid rows found. Check the date format (YYYY-MM-DD).")
    return df


@st.cache_data(ttl=3600)
def load_live() -> pd.DataFrame:
    return read_upload("data/sales.csv")


def metrics(d: pd.DataFrame) -> dict:
    u = d["units"].sum()
    return {
        "rev": d["revenue"].sum(),
        "units": u,
        "aov": d["revenue"].sum() / u if u else 0,
        "ret": d["returns"].sum() / u * 100 if u else 0,
        "rat": (d["rating"] * d["units"]).sum() / u if u else 0,
    }


def money(n: float) -> str:
    return f"${n/1e6:.2f}M" if n >= 1e6 else f"${n/1e3:.1f}K" if n >= 1e3 else f"${n:.0f}"


# ---------- AI helpers: free Gemini key (or optional Anthropic key) ----------
import warnings

warnings.filterwarnings("ignore")
CLAUDE_MODEL = "claude-sonnet-5-5"

def llm_ready() -> bool:
    try:
        return "GEMINI_API_KEY" in st.secrets or "ANTHROPIC_API_KEY" in st.secrets
    except Exception:
        return False


def llm(system: str, user: str, max_tokens: int = 900, json_mode: bool = False) -> str:
    if "GEMINI_API_KEY" in st.secrets:
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
        cfg = types.GenerateContentConfig(system_instruction=system, max_output_tokens=2048,
                                          response_mime_type="application/json" if json_mode else "text/plain")
        r = client.models.generate_content(model=st.secrets.get("GEMINI_MODEL", "gemini-2.5-flash"), contents=user, config=cfg)
        return (r.text or "").strip()
    import anthropic
    r = anthropic.Anthropic(api_key=st.secrets["ANTHROPIC_API_KEY"]).messages.create(
        model=CLAUDE_MODEL, max_tokens=max_tokens, system=system, messages=[{"role": "user", "content": user}])
    return r.content[0].text.strip()


# ---------- analytics helpers (no AI key needed) ----------
def daily_series(d: pd.DataFrame) -> pd.Series:
    return d.groupby("date")["revenue"].sum().sort_index().asfreq("D").fillna(0)


def mape(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    m = y > 0
    return float(np.mean(np.abs((y[m] - p[m]) / y[m])) * 100) if m.any() else float("nan")


@st.cache_data(show_spinner=False)
def forecast_30(s: pd.Series, horizon: int = 30) -> dict:
    def fit(y):
        return ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="add", seasonal_periods=7).fit()
    train, test = s.iloc[:-horizon], s.iloc[-horizon:]
    bt = np.asarray(fit(train).forecast(horizon))                      # backtest: hide last 30 days
    naive = np.tile(train.iloc[-7:].to_numpy(), horizon // 7 + 1)[:horizon]   # baseline: repeat last week
    fc = fit(s).forecast(horizon).clip(lower=0)
    return {"fc": fc, "mape": mape(test, bt), "naive": mape(test, naive), "sigma": float(np.std(test.to_numpy() - bt))}


@st.cache_data(show_spinner=False)
def find_anomalies(s: pd.Series) -> pd.DataFrame:
    # expected = median of the same weekday over the previous 4 weeks; score = robust z-score of the log ratio
    expected = pd.concat([s.shift(7 * k) for k in range(1, 5)], axis=1).median(axis=1)
    out = pd.DataFrame({"revenue": s, "expected": expected}).iloc[28:]
    r = np.log(out["revenue"].clip(lower=1) / out["expected"].clip(lower=1))
    mad = float(np.median(np.abs(r - np.median(r)))) or 1.0
    out["z"] = 0.6745 * (r - np.median(r)) / mad
    out.index.name = "date"
    return out


def drivers(d: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    seg = d.groupby(["date", "product", "region"])["revenue"].sum().reset_index()
    actual = seg[seg["date"] == day].set_index(["product", "region"])["revenue"].rename("actual")
    hist = seg[(seg["date"] >= day - pd.Timedelta(days=28)) & (seg["date"] < day) & (seg["date"].dt.dayofweek == day.dayofweek)]
    expected = hist.groupby(["product", "region"])["revenue"].mean().rename("expected")
    out = pd.concat([actual, expected], axis=1).fillna(0)
    out["change"] = out["actual"] - out["expected"]
    return out.reset_index().sort_values("change", key=lambda x: x.abs(), ascending=False).head(5).round(1)


# ---------- data source ----------
st.sidebar.header("Data")
up = st.sidebar.file_uploader("Upload CSV", type="csv", help="Columns: date, category, product, region, units, revenue (optional: returns, rating)")
if Path("data/sales.csv").exists():
    sim = Path("data/source.txt").exists()
    df = load_live()
    label = "Demo data (simulated, grows daily; not real Amazon figures)" if sim else "Live Amazon data (synced daily)"
else:
    df, label = sample(), "Sample data (simulated, not real Amazon figures)"
if up is not None:
    try:
        df, label = read_upload(up), up.name
    except Exception as e:
        st.sidebar.error(str(e))

st.sidebar.header("Filters")
ranges = {"Last 30 days": 30, "Last 90 days": 90, "Last 180 days": 180, "Last 12 months": 365, "All dates": 0}
rname = st.sidebar.selectbox("Date range", list(ranges), index=1)
cat = st.sidebar.selectbox("Category", ["All"] + sorted(df["category"].unique()))
reg = st.sidebar.selectbox("Region", ["All"] + sorted(df["region"].unique()))
gran = st.sidebar.radio("Trend grouping", ["Day", "Week", "Month"], index=1, horizontal=True)

base = df.copy()
if cat != "All":
    base = base[base["category"] == cat]
if reg != "All":
    base = base[base["region"] == reg]

end, n = df["date"].max(), ranges[rname]
if n:
    start = end - pd.Timedelta(days=n - 1)
    cur = base[(base["date"] >= start) & (base["date"] <= end)]
    prev = base[(base["date"] >= start - pd.Timedelta(days=n)) & (base["date"] < start)]
else:
    cur, prev = base, None

# ---------- header ----------
st.title("Amazon Sales Analyst Board")
if cur.empty:
    st.warning("No sales match these filters. Widen the date range or clear a filter.")
    st.stop()

a = metrics(cur)
b = metrics(prev) if prev is not None and not prev.empty else None
top = cur.groupby("category")["revenue"].sum().sort_values(ascending=False)
chg = f", {'up' if a['rev'] >= b['rev'] else 'down'} {abs((a['rev'] - b['rev']) / b['rev'] * 100):.1f}% on the previous {n} days" if b and b["rev"] else ""
st.subheader(f"{money(a['rev'])} in sales{chg}. {top.index[0]} leads with {top.iloc[0] / a['rev'] * 100:.0f}% of revenue.")

# ---------- KPIs ----------
def delta(k):
    return f"{(a[k] - b[k]) / b[k] * 100:+.1f}%" if b and b[k] else None

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Revenue", money(a["rev"]), delta("rev"))
c2.metric("Units sold", f"{a['units']:,.0f}", delta("units"))
c3.metric("Revenue per unit", f"${a['aov']:.2f}", delta("aov"))
c4.metric("Return rate", f"{a['ret']:.1f}%", delta("ret"), delta_color="inverse")
c5.metric("Avg rating", f"{a['rat']:.2f}" if a["rat"] else "n/a", delta("rat"))

# ---------- analytics prep and daily brief ----------
s_all = daily_series(base)
enough = len(s_all) >= 90
if enough:
    fcr = forecast_30(s_all)
    an = find_anomalies(s_all)

st.subheader("Daily brief")
if not enough:
    st.info("Daily brief, forecast and anomaly detection need at least 90 days of data.")
else:
    latest = s_all.index[-1]
    exp = an.loc[latest, "expected"]
    pct = (s_all[latest] - exp) / exp * 100 if exp else 0
    flagged = abs(an.loc[latest, "z"]) > 3.5
    dr = drivers(base, latest)
    lines = [f"**{latest:%A, %d %b %Y}:** revenue was {money(s_all[latest])}, {pct:+.1f}% against a typical {latest:%A} ({money(exp)}, median of the last 4). "
             f"This day is {'unusual and worth checking' if flagged else 'within the normal range'}."]
    up, dn = dr[dr["change"] > 0], dr[dr["change"] < 0]
    if len(up):
        lines.append(f"Biggest gain: {up.iloc[0]['product']} in {up.iloc[0]['region']} ({money(up.iloc[0]['change'])} above normal).")
    if len(dn):
        lines.append(f"Biggest drop: {dn.iloc[0]['product']} in {dn.iloc[0]['region']} ({money(-dn.iloc[0]['change'])} below normal).")
    wk, last7 = fcr["fc"].iloc[:7].sum(), s_all.iloc[-7:].sum()
    lines.append(f"Forecast for the next 7 days: {money(wk)}" + (f" ({(wk - last7) / last7 * 100:+.1f}% vs the last 7 days)." if last7 else "."))
    st.markdown("\n\n".join(lines))
    if llm_ready() and st.button("Rewrite as AI executive summary"):
        with st.spinner("Writing..."):
            try:
                st.info(llm("You write short executive summaries for an e-commerce team. Use only the facts given. 3 sentences, plain text.", "\n".join(lines)))
            except Exception as e:
                st.warning(f"AI summary unavailable: {e}")

# ---------- charts ----------
freq = {"Day": "D", "Week": "W-MON", "Month": "MS"}[gran]
t = cur.groupby(pd.Grouper(key="date", freq=freq, label="left", closed="left" if gran == "Week" else "left"))[["revenue", "units"]].sum().reset_index()
fig = make_subplots(specs=[[{"secondary_y": True}]])
fig.add_trace(go.Scatter(x=t["date"], y=t["revenue"], name="Revenue", fill="tozeroy", line=dict(color="#d9730d")), secondary_y=False)
fig.add_trace(go.Scatter(x=t["date"], y=t["units"], name="Units", line=dict(color="#1b8a8f", width=1.5)), secondary_y=True)
fig.update_layout(title="Revenue and units", height=380, legend=dict(orientation="h", y=-.15), margin=dict(t=50, b=10))
fig.update_yaxes(tickprefix="$", secondary_y=False)

left, right = st.columns([2, 1])
left.plotly_chart(fig, width="stretch")
rg = cur.groupby("region")["revenue"].sum().reset_index()
right.plotly_chart(px.pie(rg, names="region", values="revenue", hole=.55, title="Revenue by region").update_layout(height=380, margin=dict(t=50, b=10)), width="stretch")

cc = cur.groupby("category")["revenue"].sum().sort_values().reset_index()
p = cur.assign(rs=cur["rating"] * cur["units"]).groupby("product").agg(
    category=("category", "first"), units=("units", "sum"), revenue=("revenue", "sum"), returns=("returns", "sum"), rs=("rs", "sum")).reset_index()
p["return_rate"] = np.where(p["units"] > 0, p["returns"] / p["units"] * 100, 0)
p["rating"] = np.where(p["units"] > 0, p["rs"] / p["units"], 0)
p["share"] = p["revenue"] / a["rev"] * 100

l2, r2 = st.columns(2)
l2.plotly_chart(px.bar(cc, x="revenue", y="category", orientation="h", title="Revenue by category", color_discrete_sequence=["#5b6bd6"]).update_layout(height=340, margin=dict(t=50, b=10)), width="stretch")
r2.plotly_chart(px.scatter(p, x="return_rate", y="rating", size="revenue", hover_name="product", title="Quality map: return rate vs rating (bubble = revenue)",
                           labels={"return_rate": "Return rate (%)", "rating": "Avg rating"}, color_discrete_sequence=["#b0488a"]).update_layout(height=340, margin=dict(t=50, b=10)), width="stretch")

# ---------- table ----------
st.subheader("Product performance")
q = st.text_input("Search products", placeholder="Type a product name")
tbl = p[p["product"].str.contains(q, case=False, na=False)] if q else p
st.dataframe(
    tbl[["product", "category", "units", "revenue", "share", "return_rate", "rating"]].sort_values("revenue", ascending=False),
    width="stretch", hide_index=True,
    column_config={
        "product": "Product", "category": "Category",
        "units": st.column_config.NumberColumn("Units", format="%d"),
        "revenue": st.column_config.NumberColumn("Revenue", format="$%.0f"),
        "share": st.column_config.ProgressColumn("Share", format="%.1f%%", min_value=0, max_value=100),
        "return_rate": st.column_config.NumberColumn("Return rate", format="%.1f%%"),
        "rating": st.column_config.NumberColumn("Rating", format="%.2f"),
    },
)
st.caption(f"Source: {label} · {len(df):,} rows · {df['date'].min():%Y-%m-%d} to {df['date'].max():%Y-%m-%d}")


# ---------- forecast ----------
st.divider()
st.header("Sales forecast")
if not enough:
    st.info("Need at least 90 days of data to forecast.")
else:
    fc, band = fcr["fc"], 1.96 * fcr["sigma"]
    last30 = s_all.iloc[-30:].sum()
    k1, k2, k3 = st.columns(3)
    k1.metric("Next 30 days (forecast)", money(fc.sum()), f"{(fc.sum() - last30) / last30 * 100:+.1f}% vs last 30 days" if last30 else None)
    k2.metric("Backtest error (MAPE)", f"{fcr['mape']:.1f}%", help="Last 30 days were hidden, forecast, then compared with what really happened. Lower is better.")
    k3.metric("Baseline error", f"{fcr['naive']:.1f}%", help="Error if we simply repeated last week. The model should beat this.")
    hist = s_all.iloc[-120:]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.index, y=hist.values, name="Actual", line=dict(color="#d9730d")))
    fig.add_trace(go.Scatter(x=fc.index, y=fc.values + band, line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fc.index, y=(fc - band).clip(lower=0).values, fill="tonexty", fillcolor="rgba(27,138,143,.2)", line=dict(width=0), name="95% range"))
    fig.add_trace(go.Scatter(x=fc.index, y=fc.values, name="Forecast", line=dict(color="#1b8a8f", dash="dash")))
    fig.update_layout(height=380, yaxis_tickprefix="$", legend=dict(orientation="h", y=-.15), margin=dict(t=20, b=10))
    st.plotly_chart(fig, width="stretch")
    st.caption("Holt-Winters exponential smoothing with weekly seasonality. Respects the category and region filters in the sidebar.")

# ---------- anomalies ----------
st.header("Anomaly detection")
if not enough:
    st.info("Need at least 90 days of data to detect anomalies.")
else:
    st.caption("Each day is compared with the same weekday in the previous 4 weeks. Days far outside the usual spread are flagged (robust z-score on the log ratio).")
    thr = st.slider("Sensitivity (lower finds more unusual days)", 3.0, 6.0, 3.5, 0.5)
    flags = an[an["z"].abs() > thr]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=an.index, y=an["revenue"], name="Revenue", line=dict(color="#d9730d")))
    fig.add_trace(go.Scatter(x=an.index, y=an["expected"], name="Expected", line=dict(color="#8a9aa8", dash="dot")))
    fig.add_trace(go.Scatter(x=flags.index, y=flags["revenue"], mode="markers", name="Unusual day", marker=dict(color="#c23b3b", size=9)))
    fig.update_layout(height=360, yaxis_tickprefix="$", legend=dict(orientation="h", y=-.15), margin=dict(t=20, b=10))
    st.plotly_chart(fig, width="stretch")
    if flags.empty:
        st.success("No unusual days at this sensitivity.")
    else:
        tbl = flags.assign(change_pct=(flags["revenue"] - flags["expected"]) / flags["expected"] * 100).reset_index().sort_values("date", ascending=False)
        st.dataframe(tbl[["date", "revenue", "expected", "change_pct", "z"]].round(1), hide_index=True, width="stretch")
        pick = st.selectbox("Explain this day", [d.strftime("%Y-%m-%d") for d in tbl["date"]])
        day = pd.Timestamp(pick)
        dr2 = drivers(base, day)
        row = flags.loc[day]
        st.dataframe(dr2, hide_index=True, width="stretch")
        text = f"On {day:%d %b %Y} revenue was {money(row['revenue'])}, {(row['revenue'] - row['expected']) / row['expected'] * 100:+.0f}% vs the expected {money(row['expected'])}."
        if len(dr2):
            t0 = dr2.iloc[0]
            text += f" Largest driver: {t0['product']} in {t0['region']}, {'up' if t0['change'] > 0 else 'down'} {money(abs(t0['change']))} against a normal {day:%A}."
        st.write(text)
        if llm_ready() and st.button("Explain with AI"):
            with st.spinner("Thinking..."):
                try:
                    st.info(llm("You are an e-commerce analyst. Explain in 3 sentences what likely happened and what to check next. Use only the facts given and say when you are guessing.",
                                text + "\n\nTop segment changes:\n" + dr2.to_csv(index=False)))
                except Exception as e:
                    st.warning(f"AI explanation unavailable: {e}")

# ---------- AI analyst ----------
st.divider()
st.header("Ask the AI analyst")
st.caption("Examples: show monthly revenue by category as a line chart · which products have the highest return rate · compare regions in the last 90 days")

GROUP_COLS = ["date", "week", "month", "category", "product", "region"]
METRICS = ["revenue", "units", "returns", "return_rate", "avg_rating", "rev_per_unit"]
MAX_QUESTIONS = 20

PLAN_PROMPT = f"""You turn a request about Amazon sales data into a JSON query plan. Reply with JSON only: no prose, no code fences.
Data columns: date, category, product, region, units, revenue, returns, rating.
Categories: {sorted(df['category'].unique().tolist())}
Regions: {sorted(df['region'].unique().tolist())}
Products: {sorted(df['product'].unique().tolist())[:60]}
Dates run from {df['date'].min():%Y-%m-%d} to {df['date'].max():%Y-%m-%d}.
The latest date in the data is {df['date'].max():%Y-%m-%d}. Treat "today", "yesterday" and "latest" as that date, and resolve "last week" or "last month" relative to it.
For a request to analyse one day, set date_from and date_to to that day, group_by ["product"] or ["region"], and chart "bar".
The user may write in English, Hindi or Hinglish. Understand all of them and never refuse because of the language.
Schema: {{"group_by": [any of {GROUP_COLS}], "metrics": [any of {METRICS}], "filters": {{"category": [], "product": [], "region": []}}, "date_from": "YYYY-MM-DD or null", "date_to": "YYYY-MM-DD or null", "sort_by": "column or null", "ascending": false, "top_n": 20, "chart": "line|bar|pie|scatter|none", "x": "column", "y": "column", "color": "column or null"}}
Use group_by "month" or "week" for trends over time. Use only values listed above. If the request cannot be answered from this data, reply {{"error": "short reason"}}."""

ANALYST_PROMPT = ("You are a concise e-commerce data analyst. Using only the table provided, answer the request in 3 to 5 sentences "
                  "with specific numbers and one practical suggestion. Plain text, no headings. Reply in the same language the user wrote in (English, Hindi or Hinglish).")


def run_plan(data: pd.DataFrame, plan: dict) -> pd.DataFrame:
    """Runs a validated plan with pandas. The model never executes code."""
    d = data.copy()
    d["week"] = (d["date"] - pd.to_timedelta(d["date"].dt.dayofweek, unit="D")).dt.normalize()
    d["month"] = d["date"].dt.to_period("M").dt.to_timestamp()
    for col, vals in (plan.get("filters") or {}).items():
        if col in ("category", "product", "region") and vals:
            d = d[d[col].isin(vals)]
    for key, op in (("date_from", "ge"), ("date_to", "le")):
        try:
            t = pd.to_datetime(plan.get(key))
            if pd.notna(t):
                d = d[d["date"] >= t] if op == "ge" else d[d["date"] <= t]
        except Exception:
            pass
    d["rs"] = d["rating"] * d["units"]
    group = [g for g in (plan.get("group_by") or []) if g in GROUP_COLS]
    sums = ["revenue", "units", "returns", "rs"]
    g = d.groupby(group, as_index=False)[sums].sum() if group else d[sums].sum().to_frame().T
    g["return_rate"] = np.where(g["units"] > 0, g["returns"] / g["units"] * 100, 0)
    g["avg_rating"] = np.where(g["units"] > 0, g["rs"] / g["units"], 0)
    g["rev_per_unit"] = np.where(g["units"] > 0, g["revenue"] / g["units"], 0)
    cols = group + [m for m in (plan.get("metrics") or ["revenue"]) if m in METRICS]
    res = g[cols]
    if plan.get("sort_by") in cols:
        res = res.sort_values(plan["sort_by"], ascending=bool(plan.get("ascending", False)))
    elif "date" in cols or "month" in cols or "week" in cols:
        res = res.sort_values([c for c in ("date", "week", "month") if c in cols][0])
    top = plan.get("top_n")
    return res.head(int(min(top, 200))) if top else res.head(200)


def make_chart(res: pd.DataFrame, plan: dict):
    kind, x, y = plan.get("chart", "none"), plan.get("x"), plan.get("y")
    color = plan.get("color") if plan.get("color") in res.columns else None
    if kind == "none" or x not in res.columns or y not in res.columns:
        return None
    if kind == "line":
        return px.line(res, x=x, y=y, color=color, markers=True)
    if kind == "bar":
        return px.bar(res, x=x, y=y, color=color)
    if kind == "pie":
        return px.pie(res, names=x, values=y)
    if kind == "scatter":
        return px.scatter(res, x=x, y=y, color=color)
    return None


has_key = llm_ready()

if "chat" not in st.session_state:
    st.session_state.chat = []
    st.session_state.asked = 0

for i, m in enumerate(st.session_state.chat):
    with st.chat_message(m["role"]):
        st.markdown(m["text"])
        if m.get("fig") is not None:
            st.plotly_chart(m["fig"], width="stretch", key=f"chat_fig_{i}")
        if m.get("table") is not None:
            st.dataframe(m["table"], hide_index=True, width="stretch")

if not has_key:
    st.info("The chat is off. Add a free GEMINI_API_KEY in the app Secrets to turn it on. Forecast, anomalies and the daily brief work without any key.")
elif cmd := st.chat_input("Ask for a chart or an analysis of your Amazon data"):
    st.session_state.chat.append({"role": "user", "text": cmd})
    if st.session_state.asked >= MAX_QUESTIONS:
        st.session_state.chat.append({"role": "assistant", "text": f"Session limit of {MAX_QUESTIONS} questions reached. Refresh the page to start again."})
    else:
        st.session_state.asked += 1
        reply, fig, table = "", None, None
        with st.spinner("Analysing..."):
            try:
                raw = llm(PLAN_PROMPT, cmd, json_mode=True)
                plan = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
                if "error" in plan:
                    reply = f"I cannot answer that from this data: {plan['error']}"
                else:
                    res = run_plan(df, plan)
                    if res.empty:
                        reply = "No data matches that request. Try a wider date range or fewer filters."
                    else:
                        fig, table = make_chart(res, plan), res
                        reply = llm(ANALYST_PROMPT, f"Request: {cmd}\n\nTable:\n{res.head(60).round(2).to_csv(index=False)}")
            except Exception as e:
                reply = f"Could not complete that request: {e}"
        st.session_state.chat.append({"role": "assistant", "text": reply, "fig": fig, "table": table})
    st.rerun()
