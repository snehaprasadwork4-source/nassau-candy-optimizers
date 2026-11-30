"""Helper functions for the dashboard (no Streamlit code in here)."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM_COLS = ["Distance", "Dest Lat", "Dest Lon", "Units", "Sales"]
CAT_COLS = ["Ship Mode", "Region", "Division", "Product Name"]   # no Factory: see method notes in the app


def train_model(df):
    """Train the simulation model (same recipe and split as Steps 4 and 8)."""
    X, y = df[NUM_COLS + CAT_COLS], df["Lead Time"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=df["Ship Mode"])
    pipe = Pipeline([
        ("prep", ColumnTransformer([
            ("num", StandardScaler(), NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS)])),
        ("model", LinearRegression()),
    ])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    resid = pd.Series(y_test.values - pred, index=X_test.index)
    meta = {
        "num": NUM_COLS, "cat": CAT_COLS,
        "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
        "mae": float(mean_absolute_error(y_test, pred)),
        "r2": float(r2_score(y_test, pred)),
        "resid_std_by_mode": resid.groupby(X_test["Ship Mode"]).std().to_dict(),
    }
    return pipe, meta


def factory_table(res, product):
    """All five factories for one product: the current one plus the four simulated alternates."""
    g = res[res["Product"] == product]
    if g.empty:
        return pd.DataFrame()
    c = g.iloc[0]
    rows = [{
        "Factory": c["Current Factory"], "Role": "Current",
        "Avg Distance (mi)": c["Avg Distance Current"],
        "Predicted Lead Time (days)": c["Pred Lead Time Current"], "Lead Time Change (days)": 0.0,
        "Late Risk (%)": c["Late Risk Current (%)"],
        "Net Profit ($)": c["Net Profit Current"], "Profit Change ($)": 0.0,
        "Confidence": c["Confidence Score"], "Status": "Current",
    }]
    for _, r in g.iterrows():
        rows.append({
            "Factory": r["Alternate Factory"], "Role": "Alternate",
            "Avg Distance (mi)": r["Avg Distance Alt"],
            "Predicted Lead Time (days)": r["Pred Lead Time Alt"],
            "Lead Time Change (days)": r["Lead Time Change (days)"],
            "Late Risk (%)": r["Late Risk Alt (%)"],
            "Net Profit ($)": r["Net Profit Alt"], "Profit Change ($)": r["Profit Change ($)"],
            "Confidence": r["Confidence Score"], "Status": r["Risk Flag"],
        })
    return pd.DataFrame(rows).round({
        "Avg Distance (mi)": 0, "Predicted Lead Time (days)": 3, "Lead Time Change (days)": 3,
        "Late Risk (%)": 2, "Net Profit ($)": 2, "Profit Change ($)": 2, "Confidence": 0})


def flagged_scenarios(res):
    """Scenarios flagged 'High risk', with a plain-English reason."""
    hi = res[res["Risk Flag"] == "High risk"].copy()
    if hi.empty:
        hi["Reason"] = pd.Series(dtype=str)
        return hi

    def why(r):
        out = []
        if r["Lead Time Change (days)"] > 0.02:
            out.append(f"lead time rises {r['Lead Time Change (days)']:.2f} days")
        if r["Profit Change (%)"] < -2:
            out.append(f"profit falls {abs(r['Profit Change (%)']):.1f}%")
        return "; ".join(out) or "flagged by risk rule"

    hi["Reason"] = hi.apply(why, axis=1)
    return hi.sort_values("Profit Change ($)")


def short_name(product):
    """Shorter product label for charts."""
    return product.replace("Wonka Bar - ", "Bar: ")
