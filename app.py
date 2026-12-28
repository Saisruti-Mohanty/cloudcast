"""CloudCast: AI-Powered Retail Sales Intelligence.

The dashboard only reads saved data and saved model outputs.
It never trains a model or invents a prediction.
"""
import html as htmllib
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
SEARCH_DIRS = [ROOT, ROOT / "artifacts", ROOT / "data"]

# Change to "$" if your Sales column is in dollars. No conversion is performed.
CURRENCY = "₹"

MODELS = ["ARIMA", "SARIMA", "Linear Regression", "Random Forest", "XGBoost", "LSTM"]
COLORS = ["#1f4fd8", "#5aa9e6", "#14305f", "#8ec5f4", "#6c7fd8", "#3b82a6", "#a9bfdc"]

st.set_page_config(page_title="CloudCast | Retail Sales Intelligence", page_icon="☁️", layout="wide")


# ---------------------------------------------------------------- helpers
def html(markup):
    """Render HTML. Indentation is removed so Markdown never shows it as code."""
    st.markdown("".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)


def esc(value):
    return htmllib.escape(str(value))


def load_css():
    path = ROOT / "style.css"
    if path.exists():
        st.markdown(f"<style>{path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
    else:
        st.warning("style.css was not found next to app.py.")


def key(text):
    """'MAPE (%)' -> 'mape', 'Order Date' -> 'orderdate'."""
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def find_file(*names):
    for name in names:
        for folder in SEARCH_DIRS:
            path = folder / name
            if path.is_file():
                return path
    return None


@st.cache_data(show_spinner=False)
def _read(path, modified):
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    return None


def read_csv(path):
    if path is None:
        return None
    try:
        df = _read(str(path), path.stat().st_mtime)
    except Exception as exc:
        st.warning(f"Could not read {path.name}: {exc}")
        return None
    if df is None or df.empty:
        return None
    return df.copy()


def column(df, *choices):
    lookup = {key(c): c for c in df.columns}
    for choice in choices:
        if key(choice) in lookup:
            return lookup[key(choice)]
    return None


def parse_dates(series):
    """Pick day-first or month-first, whichever reads more of the column."""
    text = series.astype(str).str.strip()
    if text.str.match(r"^\d{4}-\d{1,2}-\d{1,2}").mean() > 0.9:
        return pd.to_datetime(text, errors="coerce", format="mixed")
    day_first = pd.to_datetime(text, errors="coerce", format="mixed", dayfirst=True)
    month_first = pd.to_datetime(text, errors="coerce", format="mixed", dayfirst=False)
    return day_first if day_first.notna().sum() >= month_first.notna().sum() else month_first


def to_number(series):
    cleaned = series.astype(str).str.replace(r"[,%₹$\s]", "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce")


def money(value):
    if value is None or pd.isna(value):
        return "—"
    return f"{CURRENCY}{value:,.0f}"


def model_name(text):
    """Map a column or row label to one of the six models."""
    k = key(text)
    for word in ("predictions", "prediction", "predicted", "forecasted", "forecast", "preds", "pred", "sales", "model"):
        k = k.replace(word, "")
    aliases = {
        "arima": "ARIMA", "sarima": "SARIMA", "sarimax": "SARIMA",
        "linearregression": "Linear Regression", "linear": "Linear Regression", "lr": "Linear Regression",
        "randomforest": "Random Forest", "randomforestregressor": "Random Forest", "rf": "Random Forest",
        "xgboost": "XGBoost", "xgb": "XGBoost", "xgbregressor": "XGBoost",
        "lstm": "LSTM",
    }
    return aliases.get(k)


# ---------------------------------------------------------------- data loading
def load_transactions():
    path = find_file("train.csv", "superstore.csv", "sales.csv")
    df = read_csv(path)
    if df is None:
        return None, path
    date_col = column(df, "Order Date", "Date", "ds")
    sales_col = column(df, "Sales", "Revenue", "y")
    if date_col is None or sales_col is None:
        st.warning(f"{path.name} needs 'Order Date' and 'Sales' columns.")
        return None, path
    df["Date"] = parse_dates(df[date_col]).dt.normalize()
    df["Sales"] = to_number(df[sales_col])
    df = df.dropna(subset=["Date", "Sales"])
    if date_col != "Date":
        df = df.drop(columns=[date_col])
    return (df.sort_values("Date") if not df.empty else None), path


def load_daily_file():
    path = find_file("daily_sales.csv")
    df = read_csv(path)
    if df is None:
        return None, path
    date_col = column(df, "Order Date", "Date", "ds", "Unnamed: 0")
    sales_col = column(df, "Sales", "Daily Sales", "Total Sales", "Revenue", "y")
    if date_col is None or sales_col is None:
        return None, path
    out = pd.DataFrame({"Date": parse_dates(df[date_col]).dt.normalize(), "Sales": to_number(df[sales_col])})
    out = out.dropna().groupby("Date", as_index=False)["Sales"].sum()
    return (out if not out.empty else None), path


def aggregate_daily(df):
    return df.groupby("Date", as_index=False)["Sales"].sum().sort_values("Date")


def prediction_table(path):
    """Return (table with Date, optional Actual, one column per model)."""
    df = read_csv(path)
    if df is None:
        return None
    date_col = column(df, "Date", "Order Date", "ds", "Forecast Date", "Unnamed: 0")
    if date_col is None:
        return None
    actual_col = column(df, "Actual", "Actual Sales", "Actuals", "y_true", "y_test", "True")
    model_col = column(df, "Model", "Model Name", "Algorithm")
    value_names = ("Forecast", "Predicted", "Predicted Sales", "Prediction", "Forecasted Sales",
                   "Predicted_Sales", "yhat", "y_pred", "Sales")
    value_col = column(df, *value_names)
    df["Date"] = parse_dates(df[date_col])

    if model_col and value_col:  # long format: one row per date per model
        df["_model"] = df[model_col].map(lambda x: model_name(x) or str(x))
        df[value_col] = to_number(df[value_col])
        out = df.pivot_table(index="Date", columns="_model", values=value_col, aggfunc="mean").reset_index()
        out.columns.name = None
        if actual_col:
            actual = df.assign(Actual=to_number(df[actual_col])).groupby("Date")["Actual"].first()
            out["Actual"] = out["Date"].map(actual)
    else:  # wide format: one column per model
        out = pd.DataFrame({"Date": df["Date"]})
        if actual_col:
            out["Actual"] = to_number(df[actual_col])
        for col in df.columns:
            if col in (date_col, actual_col, "Date"):
                continue
            name = model_name(col)
            if name:
                out[name] = to_number(df[col])
        if len([c for c in out.columns if c not in ("Date", "Actual")]) == 0 and value_col:
            out["Saved forecast"] = to_number(df[value_col])

    out = out.dropna(subset=["Date"]).sort_values("Date")
    has_model = any(c not in ("Date", "Actual") for c in out.columns)
    return out if has_model and not out.empty else None


def load_metrics():
    path = find_file("model_comparison.csv", "model_metrics.csv")
    df = read_csv(path)
    if df is None:
        return None
    name_col = column(df, "Model", "Model Name", "Algorithm", "Name", "Unnamed: 0") or df.columns[0]
    out = pd.DataFrame({"Model": df[name_col].map(lambda x: model_name(x) or str(x))})
    for metric in ("MAE", "RMSE", "MAPE", "WAPE"):
        for col in df.columns:
            if key(col).replace("test", "").replace("percent", "").replace("pct", "") == metric.lower():
                out[metric] = to_number(df[col])
                break
    return out if len(out.columns) > 1 else None


# ---------------------------------------------------------------- business logic
def business_weather(daily):
    """Classify the latest 30 days against the previous 30 days and all history."""
    series = daily.set_index("Date")["Sales"].asfreq("D", fill_value=0)
    if len(series) < 60:
        return {"icon": "🌫️", "name": "Not enough history", "text": "At least 60 days of data are needed.",
                "change": None, "recent": series.tail(30).sum(), "typical": None, "vol": None, "vol_limit": None}
    totals = series.rolling(30).sum().dropna()
    spread = (series.rolling(30).std() / series.rolling(30).mean().replace(0, np.nan)).dropna()
    recent = totals.iloc[-1]
    previous = series.iloc[-60:-30].sum()
    typical = totals.mean()
    change = (recent - previous) / previous * 100 if previous else None
    vol = spread.iloc[-1] if len(spread) else 0
    vol_limit = spread.quantile(0.85) if len(spread) else 0
    if vol > vol_limit:
        icon, name, text = "⛈️", "Stormy", "Daily sales are swinging more than usual for this business."
    elif change is not None and change <= -10:
        icon, name, text = "🌧️", "Rainy", "Sales fell at least 10% from the previous 30 days."
    elif recent < typical * 0.9:
        icon, name, text = "☁️", "Cloudy", "The last 30 days are at least 10% below the historical average."
    elif recent >= typical * 1.1 and (change is None or change >= 0):
        icon, name, text = "☀️", "Sunny", "Sales are well above the historical average and not falling."
    else:
        icon, name, text = "🌤️", "Partly Cloudy", "Performance is stable, with no strong warning sign."
    return {"icon": icon, "name": name, "text": text, "change": change, "recent": recent,
            "typical": typical, "vol": vol, "vol_limit": vol_limit}


def best_model(metrics, metric):
    valid = metrics.dropna(subset=[metric])
    return None if valid.empty else valid.loc[valid[metric].idxmin(), "Model"]


def default_metric(metrics):
    for metric in ("WAPE", "RMSE", "MAE", "MAPE"):
        if metric in metrics and metrics[metric].notna().any():
            return metric
    return None


# ---------------------------------------------------------------- UI pieces
def section(title, subtitle=""):
    html(f"""<div class="section-head"><h2 class="section-title">{esc(title)}</h2>
             <p class="section-subtitle">{esc(subtitle)}</p></div>""")


def page_header(title, subtitle):
    html(f"""<div class="page-header"><div class="eyebrow">CLOUDCAST INTELLIGENCE</div>
             <h1 class="page-title">{esc(title)}</h1><p class="page-subtitle">{esc(subtitle)}</p></div>""")


def kpi_cards(cards):
    body = "".join(
        f"""<div class="kpi-card"><div class="kpi-icon">{icon}</div><div class="kpi-label">{esc(label)}</div>
        <div class="kpi-value">{esc(value)}</div><div class="kpi-caption">{esc(caption)}</div></div>"""
        for icon, label, value, caption in cards)
    html(f'<div class="kpi-grid">{body}</div>')


def notice(title, message):
    html(f'<div class="notice"><h3>{esc(title)}</h3><p>{esc(message)}</p></div>')


def plot(fig, height=380, money_axis=True):
    fig.update_layout(
        height=height, margin=dict(l=12, r=12, t=48, b=12), template="plotly_white",
        paper_bgcolor="rgba(255,255,255,0.88)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, sans-serif", color="#263b5e", size=13),
        title_font=dict(family="Manrope, sans-serif", size=16, color="#0b1b3a"),
        legend=dict(orientation="h", y=-0.18, x=0, title_text=""),
        hoverlabel=dict(bgcolor="#0b1b3a", font_color="#ffffff"),
    )
    fig.update_xaxes(showgrid=False, title_text="")
    fig.update_yaxes(gridcolor="#e6eef8", title_text="")
    if money_axis:
        fig.update_yaxes(tickprefix=CURRENCY, tickformat="~s")
    st.plotly_chart(fig, width="stretch", theme=None)


def area_chart(data, title, height=380):
    fig = go.Figure(go.Scatter(
        x=data["Date"], y=data["Sales"], mode="lines", name="Sales",
        line=dict(color="#1f4fd8", width=2), fill="tozeroy", fillcolor="rgba(90,169,230,0.18)",
        hovertemplate="%{x|%d %b %Y}<br>" + CURRENCY + "%{y:,.0f}<extra></extra>"))
    fig.update_layout(title=title)
    plot(fig, height)


def bar_chart(data, group, title, horizontal=False, top=None):
    if group not in data.columns:
        notice(title, f"train.csv has no '{group}' column.")
        return
    totals = data.groupby(group, as_index=False)["Sales"].sum().sort_values("Sales", ascending=False)
    if top:
        totals = totals.head(top)
    if horizontal:
        totals = totals.sort_values("Sales")
        totals["Label"] = totals[group].astype(str).map(lambda s: s if len(s) <= 34 else s[:33] + "…")
        fig = px.bar(totals, x="Sales", y=group, orientation="h", title=title, hover_name=group)
        fig.update_yaxes(type="category", tickmode="array", tickvals=totals[group], ticktext=totals["Label"])
        fig.update_traces(marker_color="#1f4fd8", hovertemplate="<b>%{hovertext}</b><br>" + CURRENCY + "%{x:,.0f}<extra></extra>")
        plot(fig, 430, money_axis=False)
    else:
        fig = px.bar(totals, x=group, y="Sales", title=title, color=group, color_discrete_sequence=COLORS)
        fig.update_traces(hovertemplate="<b>%{x}</b><br>" + CURRENCY + "%{y:,.0f}<extra></extra>")
        fig.update_layout(showlegend=False)
        plot(fig, 340)


def download(label, frame, filename):
    st.download_button(label, frame.to_csv(index=False).encode("utf-8-sig"), filename, "text/csv")


# ---------------------------------------------------------------- load everything
load_css()

transactions, train_path = load_transactions()
daily_file, daily_path = load_daily_file()
forecast = prediction_table(find_file("sales_forecast_next_30_days.csv", "forecast_30_days.csv"))
tests = prediction_table(find_file("test_predictions_all_models.csv"))
metrics = load_metrics()

# ---------------------------------------------------------------- sidebar
PAGES = {
    "Overview": "◧  Overview",
    "Sales Analytics": "▥  Sales Analytics",
    "Forecast Studio": "◎  Forecast Studio",
    "Model Performance": "◈  Model Performance",
    "Data Explorer": "▤  Data Explorer",
}

filtered = transactions
filters_active = False

with st.sidebar:
    html("""<div class="brand"><div class="brand-logo">☁️</div><div>
            <div class="brand-name">CLOUDCAST</div>
            <div class="brand-subtitle">AI SALES INTELLIGENCE</div></div></div>""")
    page = st.radio("Navigation", list(PAGES), format_func=PAGES.get, label_visibility="collapsed")

    if transactions is not None:
        with st.expander("Filters", expanded=page in ("Sales Analytics", "Data Explorer")):
            first, last = transactions["Date"].min().date(), transactions["Date"].max().date()
            picked = st.date_input("Order date range", (first, last), min_value=first, max_value=last)
            if isinstance(picked, (tuple, list)) and len(picked) == 2 and tuple(picked) != (first, last):
                filtered = filtered[filtered["Date"].between(pd.Timestamp(picked[0]), pd.Timestamp(picked[1]))]
                filters_active = True
            for name in ("Category", "Region", "Segment"):
                col = column(transactions, name)
                if col:
                    options = sorted(transactions[col].dropna().astype(str).unique())
                    chosen = st.multiselect(name, options, placeholder=f"All ({len(options)})")
                    if chosen:
                        filtered = filtered[filtered[col].astype(str).isin(chosen)]
                        filters_active = True

    connected = transactions is not None or daily_file is not None
    outputs = sum(x is not None for x in (forecast, tests, metrics))
    html(f"""<div class="status-card">
             <div class="status-row"><span class="status-dot {'status-on' if connected else 'status-off'}"></span>
             {'Dataset connected' if connected else 'Dataset not found'}</div>
             <div class="status-text">{outputs} of 3 model output files loaded</div>
             <div class="status-text">Retail sales forecasting project</div></div>""")

# Daily series: daily_sales.csv when unfiltered, otherwise built from train.csv.
daily, daily_source = None, None
if daily_file is not None and not filters_active:
    daily, daily_source = daily_file, daily_path.name
elif filtered is not None and not filtered.empty:
    daily, daily_source = aggregate_daily(filtered), f"aggregated from {train_path.name}"

if filters_active and filtered.empty:
    notice("No matching records", "Change the filters in the sidebar.")
    st.stop()


def need_data():
    if daily is None:
        folders = ", ".join(str(d) for d in SEARCH_DIRS)
        notice("Sales data not found", f"Add daily_sales.csv or train.csv to one of: {folders}")
        st.stop()


# ---------------------------------------------------------------- pages
if page == "Overview":
    weather = business_weather(daily) if daily is not None else None
    card = ""
    if weather:
        card = f"""<div class="hero-outlook"><div class="hero-outlook-label">SALES OUTLOOK</div>
                   <div class="hero-outlook-icon">{weather['icon']}</div>
                   <div class="hero-outlook-name">{weather['name']}</div>
                   <div class="hero-outlook-value">{money(weather['recent'])} · last 30 days</div></div>"""
    html(f"""<div class="hero">
             <div class="hero-cloud cloud-one"></div><div class="hero-cloud cloud-two"></div>
             <div class="hero-cloud cloud-three"></div>
             <div class="hero-copy"><div class="eyebrow">RETAIL FORECASTING · AI INTELLIGENCE</div>
             <h1 class="hero-title">See the future in a different light.</h1>
             <p class="hero-text">Your sales, decoded. Discover patterns, understand performance and forecast what comes next.</p>
             <span class="hero-pill">CLOUDCAST INTELLIGENCE</span></div>
             <div class="hero-visual"><div class="hero-sun"></div>{card}</div></div>""")
    need_data()

    section("Your business, at a glance", f"Daily figures: {daily_source}")
    total = filtered["Sales"].sum() if filtered is not None else daily["Sales"].sum()
    best = daily.loc[daily["Sales"].idxmax()]
    next_value, next_caption = "—", "Forecast file not found"
    if forecast is not None:
        names = [c for c in forecast.columns if c not in ("Date", "Actual")]
        chosen = names[0]
        if metrics is not None and default_metric(metrics):
            winner = best_model(metrics, default_metric(metrics))
            chosen = winner if winner in names else chosen
        horizon = forecast.dropna(subset=[chosen]).head(30)
        next_value = money(horizon[chosen].sum())
        next_caption = f"{len(horizon)} days · {chosen} · all data"
    kpi_cards([
        ("💠", "Total Revenue", money(total), "Across the selected records"),
        ("📅", "Average Daily Sales", money(daily["Sales"].mean()), f"Across {len(daily):,} recorded days"),
        ("🏆", "Best Sales Day", money(best["Sales"]), best["Date"].strftime("%d %b %Y")),
        ("🔭", "Forecasted Revenue", next_value, next_caption),
    ])

    section("What's the weather in your business?", "Latest 30 days compared with the previous 30 and all history")
    change = "—" if weather["change"] is None else f"{weather['change']:+.1f}%"
    typical = money(weather["typical"])
    html(f"""<div class="weather-card"><div class="weather-icon">{weather['icon']}</div>
             <div class="weather-body"><div class="weather-name">{weather['name']}</div>
             <p class="weather-text">{weather['text']}</p></div>
             <div class="weather-stats">
             <div class="weather-stat"><span>Last 30 days</span><strong>{money(weather['recent'])}</strong></div>
             <div class="weather-stat"><span>vs previous 30</span><strong>{change}</strong></div>
             <div class="weather-stat"><span>Typical 30 days</span><strong>{typical}</strong></div></div></div>""")
    with st.expander("How is the weather decided?"):
        st.markdown(
            "Rules are checked in this order:\n\n"
            "1. **Stormy:** day-to-day variation is in the highest 15% of all 30-day periods.\n"
            "2. **Rainy:** sales fell 10% or more from the previous 30 days.\n"
            "3. **Cloudy:** sales are 10% or more below the average 30-day total.\n"
            "4. **Sunny:** sales are 10% or more above that average and not falling.\n"
            "5. **Partly Cloudy:** everything else.")

    section("Sales trend and business summary")
    monthly = daily.set_index("Date")["Sales"].resample("MS").sum().reset_index()
    area_chart(monthly, "Monthly revenue", 340)
    top_month = monthly.loc[monthly["Sales"].idxmax()]
    facts = [("Strongest month", top_month["Date"].strftime("%B %Y"))]
    if filtered is not None:
        for name, label in (("Category", "Top category"), ("Region", "Top region"), ("Segment", "Top segment")):
            col = column(filtered, name)
            if col and filtered[col].notna().any():
                facts.append((label, filtered.groupby(col)["Sales"].sum().idxmax()))
    html('<div class="summary-grid">' + "".join(
        f'<div class="summary-item"><span>{esc(a)}</span><strong>{esc(b)}</strong></div>' for a, b in facts) + "</div>")

elif page == "Sales Analytics":
    page_header("Sales Analytics", "Trends and revenue mix for the selected records")
    need_data()
    d_tab, w_tab, m_tab = st.tabs(["Daily", "Weekly", "Monthly"])
    indexed = daily.set_index("Date")["Sales"]
    weekly = indexed.resample("W").sum().reset_index()
    monthly = indexed.resample("MS").sum().reset_index()
    with d_tab:
        area_chart(daily, "Daily sales trend")
    with w_tab:
        area_chart(weekly, "Weekly sales trend (week ending Sunday)")
    with m_tab:
        area_chart(monthly, "Monthly revenue trend")
    report = monthly.rename(columns={"Date": "Month"})
    download("Download monthly report (CSV)", report, "cloudcast_monthly_sales.csv")
    if filtered is None:
        notice("Breakdowns unavailable", "Add train.csv to see category, region, segment and product charts.")
    else:
        section("Revenue mix")
        left, mid, right = st.columns(3)
        with left:
            bar_chart(filtered, column(filtered, "Category") or "Category", "Category revenue")
        with mid:
            bar_chart(filtered, column(filtered, "Region") or "Region", "Region sales")
        with right:
            bar_chart(filtered, column(filtered, "Segment") or "Segment", "Segment sales")
        product = column(filtered, "Product Name", "Product", "Sub-Category") or "Product Name"
        bar_chart(filtered, product, "Top 10 products", horizontal=True, top=10)

elif page == "Forecast Studio":
    page_header("Forecast Studio", "Saved model results from your notebook")
    if filters_active:
        st.caption("Forecasts were produced on the full dataset, so sidebar filters do not change them.")
    available = []
    for table in (forecast, tests):
        if table is not None:
            available += [c for c in table.columns if c not in ("Date", "Actual") and c not in available]
    if not available:
        notice("No saved predictions found",
               "Add sales_forecast_next_30_days.csv or test_predictions_all_models.csv (with a Date column).")
        st.stop()
    available.sort(key=lambda m: MODELS.index(m) if m in MODELS else len(MODELS))
    winner = best_model(metrics, default_metric(metrics)) if metrics is not None and default_metric(metrics) else None
    left, right = st.columns(2)
    with left:
        model = st.selectbox("Model", available, index=available.index(winner) if winner in available else 0)
    with right:
        horizon = st.select_slider("Forecast horizon (days)", options=[7, 14, 21, 30], value=30)

    section("Actual vs predicted", "Held-out test period")
    if tests is not None and model in tests and "Actual" in tests:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=tests["Date"], y=tests["Actual"], name="Actual", line=dict(color="#14305f", width=2)))
        fig.add_trace(go.Scatter(x=tests["Date"], y=tests[model], name=f"{model} predicted",
                                 line=dict(color="#5aa9e6", width=2, dash="dash")))
        fig.update_layout(title=f"{model} on test data", hovermode="x unified")
        plot(fig)
    else:
        notice("Test comparison unavailable", f"test_predictions_all_models.csv has no Actual and {model} pair.")

    section(f"Next {horizon} days")
    if forecast is None or model not in forecast:
        have = [] if forecast is None else [c for c in forecast.columns if c not in ("Date", "Actual")]
        extra = f" The saved forecast contains: {', '.join(have)}." if have else ""
        notice("No saved future forecast for this model", "Pick another model to see the future forecast." + extra)
        if "Saved forecast" in have:
            model = "Saved forecast"
    if forecast is not None and model in forecast:
        if model == "Saved forecast":
            st.caption("The forecast file does not name the model that produced it.")
        future = forecast.dropna(subset=[model]).head(horizon)[["Date", model]].rename(columns={model: "Forecast"})
        if future.empty:
            notice("Empty forecast", "The saved forecast column has no numeric values.")
        else:
            peak = future.loc[future["Forecast"].idxmax()]
            kpi_cards([
                ("🔭", "Forecast Total", money(future["Forecast"].sum()), f"{len(future)} days available"),
                ("📊", "Daily Average", money(future["Forecast"].mean()), "Mean predicted sales"),
                ("⬆️", "Peak Day", money(peak["Forecast"]), peak["Date"].strftime("%d %b %Y")),
                ("🧠", "Model", model, "Saved notebook output"),
            ])
            fig = go.Figure()
            if daily_file is not None or transactions is not None:
                history = daily_file if daily_file is not None else aggregate_daily(transactions)
                history = history.tail(90)
                fig.add_trace(go.Scatter(x=history["Date"], y=history["Sales"], name="Recent actual sales",
                                         line=dict(color="#14305f", width=1.6)))
            fig.add_trace(go.Scatter(x=future["Date"], y=future["Forecast"], name="Forecast",
                                     line=dict(color="#1f4fd8", width=3, dash="dash")))
            fig.update_layout(title="Forecast after recent history", hovermode="x unified")
            plot(fig)
            table = future.assign(Date=future["Date"].dt.strftime("%Y-%m-%d"), Model=model)
            st.dataframe(table, width="stretch", hide_index=True)
            download("Download forecast (CSV)", table, f"cloudcast_forecast_{key(model)}_{horizon}d.csv")

elif page == "Model Performance":
    page_header("Model Performance", "Lower error is better for every metric")
    if metrics is None:
        notice("Metrics not found", "Add model_comparison.csv with a Model column and MAE, RMSE, MAPE or WAPE.")
    else:
        choices = [m for m in ("MAE", "RMSE", "MAPE", "WAPE") if m in metrics and metrics[m].notna().any()]
        if not choices:
            notice("No numeric metrics", "model_comparison.csv has metric columns but no readable numbers.")
        else:
            metric = st.selectbox("Rank models by", choices, index=choices.index(default_metric(metrics)))
            ranked = metrics.sort_values(metric, na_position="last")
            winner = best_model(metrics, metric)
            score = ranked.iloc[0][metric]
            html(f"""<div class="winner-card"><div class="winner-badge">🏆</div><div>
                     <div class="winner-label">BEST MODEL BY {metric}</div>
                     <div class="winner-name">{esc(winner)}</div>
                     <div class="winner-score">{metric}: {score:,.2f}</div></div></div>""")
            chart = ranked.dropna(subset=[metric]).copy()
            chart["Result"] = np.where(chart["Model"] == winner, "Best", "Other")
            fig = px.bar(chart, x="Model", y=metric, color="Result", title=f"{metric} by model",
                         color_discrete_map={"Best": "#1f4fd8", "Other": "#a9cdf0"})
            fig.update_xaxes(categoryorder="array", categoryarray=list(chart["Model"]))
            plot(fig, money_axis=False)
            st.dataframe(ranked, width="stretch", hide_index=True)
            download("Download comparison (CSV)", ranked, "cloudcast_model_comparison.csv")
            missing = [m for m in MODELS if m not in set(metrics["Model"])]
            if missing:
                st.caption("Not found in model_comparison.csv: " + ", ".join(missing))
    section("Saved model artifacts", "Files in the artifacts folder")
    folder = ROOT / "artifacts"
    files = sorted(p for p in folder.rglob("*") if p.is_file()) if folder.is_dir() else []
    if files:
        st.dataframe(pd.DataFrame({"File": [str(p.relative_to(folder)) for p in files],
                                   "Size (KB)": [round(p.stat().st_size / 1024, 1) for p in files]}),
                     width="stretch", hide_index=True)
    else:
        notice("No artifacts found", "Put your saved models in the artifacts folder next to app.py.")

else:
    page_header("Data Explorer", "Search, filter and export the original sales data")
    if filtered is None:
        notice("train.csv not found", "Put train.csv next to app.py or inside artifacts.")
        st.stop()
    query = st.text_input("Search all columns", placeholder="Product, city, order ID...")
    view = filtered
    if query:
        hits = view.astype(str).apply(lambda s: s.str.contains(query, case=False, regex=False, na=False))
        view = view[hits.any(axis=1)]
    dates = "—" if view.empty else f"{view['Date'].min():%d %b %Y} to {view['Date'].max():%d %b %Y}"
    kpi_cards([
        ("▤", "Rows", f"{len(view):,}", "Matching records"),
        ("▥", "Columns", f"{view.shape[1]}", "Fields in the data"),
        ("📅", "Date Range", "—" if view.empty else f"{view['Date'].dt.year.min()}–{view['Date'].dt.year.max()}", dates),
        ("💠", "Revenue", money(view["Sales"].sum()), "For matching records"),
    ])
    shown = view.assign(Date=view["Date"].dt.strftime("%Y-%m-%d"))
    shown = shown[["Date"] + [c for c in shown.columns if c != "Date"]]
    if len(shown) > 1000:
        st.caption("Previewing the first 1,000 rows. The download includes all matching rows.")
    st.dataframe(shown.head(1000), width="stretch", hide_index=True)
    download("Download filtered data (CSV)", shown, "cloudcast_filtered_sales.csv")

html('<div class="footer">CLOUDCAST · AI-Powered Retail Sales Intelligence</div>')