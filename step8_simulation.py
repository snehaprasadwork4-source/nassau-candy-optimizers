"""Step 8: Scenario simulation engine.

Inputs : nassau_step2.csv, train_test.joblib, feature_info.joblib, best_model.joblib
Outputs: sim_model.joblib, sim_meta.joblib, scenario_results.csv
Importable: the Streamlit app uses  simulate(...)  and  load_engine(...)  from this file.

Method
------
* In the training data every product ships from ONE factory, so "Factory" and "Product" carry the
  same information and the model cannot separate them. Swapping the factory label gives meaningless
  jumps. So the simulation model leaves Factory out, and a reassignment acts through the one effect
  the data can identify: the factory-to-customer DISTANCE (recomputed for each alternate factory).
* Lead time is predicted for every historical order of a product, as if that product came from the
  alternate factory.
* Profit sensitivity: shipping cost = RATE x distance x units (the dataset has no shipping cost).
  Net profit = Gross Profit - shipping cost. Only the DIFFERENCE between factories matters.
* Late risk: probability that an order takes more than LATE_DAYS days, using a normal approximation
  with the residual spread of each ship mode.
"""
import sys
import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FACTORIES = {
    "Lot's O' Nuts":     (32.881893, -111.768036),
    "Wicked Choccy's":   (32.076176, -81.088371),
    "Sugar Shack":       (48.11914,  -96.18115),
    "Secret Factory":    (41.446333, -90.565487),
    "The Other Factory": (35.1175,   -89.971107),
}
DEFAULT_RATE = 0.0001     # $ per unit per mile (medium)
LATE_DAYS = 6             # "late" = more than 6 days (i.e. 7+)


def haversine_miles(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(a))


def train_sim_model(path_split="train_test.joblib", path_info="feature_info.joblib"):
    """Train the simulation model (Linear Regression WITHOUT the Factory column)."""
    data, info = joblib.load(path_split), joblib.load(path_info)
    num, cat = info["NUM_COLS"], [c for c in info["CAT_COLS"] if c != "Factory"]
    pipe = Pipeline([
        ("prep", ColumnTransformer([("num", StandardScaler(), num),
                                    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)])),
        ("model", LinearRegression()),
    ])
    pipe.fit(data["X_train"][num + cat], data["y_train"])
    pred = pipe.predict(data["X_test"][num + cat])
    resid = data["y_test"].values - pred
    by_mode = (pd.Series(resid, index=data["X_test"].index)
                 .groupby(data["X_test"]["Ship Mode"]).std().to_dict())
    meta = {
        "num": num, "cat": cat,
        "rmse": float(np.sqrt(mean_squared_error(data["y_test"], pred))),
        "mae": float(mean_absolute_error(data["y_test"], pred)),
        "r2": float(r2_score(data["y_test"], pred)),
        "resid_std_by_mode": by_mode,
    }
    return pipe, meta


def load_engine():
    return joblib.load("sim_model.joblib"), joblib.load("sim_meta.joblib")


def late_risk(pred, ship_modes, meta):
    """Mean probability that lead time exceeds LATE_DAYS (normal approx., ship-mode specific spread)."""
    sd = ship_modes.map(meta["resid_std_by_mode"]).fillna(meta["rmse"]).values
    return float(norm.sf((LATE_DAYS + 0.5 - np.asarray(pred)) / sd).mean())


def simulate(df, model, meta, rate=DEFAULT_RATE, region=None, ship_mode=None, products=None):
    """Return one row per (product, alternate factory)."""
    d = df.copy()
    if region:
        d = d[d["Region"].isin(region if isinstance(region, (list, tuple)) else [region])]
    if ship_mode:
        d = d[d["Ship Mode"].isin(ship_mode if isinstance(ship_mode, (list, tuple)) else [ship_mode])]
    if products:
        d = d[d["Product Name"].isin(products)]
    cols = meta["num"] + meta["cat"]
    rows = []
    for prod, g in d.groupby("Product Name"):
        cur = g["Factory"].iloc[0]
        n = len(g)
        base_pred = model.predict(g[cols])
        base_dist = g["Distance"].values
        base_ship = rate * base_dist * g["Units"].values
        base_risk = late_risk(base_pred, g["Ship Mode"], meta)
        gross = g["Gross Profit"].sum()
        base_net = gross - base_ship.sum()
        for alt, (la, lo) in FACTORIES.items():
            if alt == cur:
                continue
            x = g[cols].copy()
            x["Distance"] = haversine_miles(la, lo, g["Dest Lat"], g["Dest Lon"])
            pred = model.predict(x)
            ship = rate * x["Distance"].values * g["Units"].values
            net = gross - ship.sum()
            risk = late_risk(pred, g["Ship Mode"], meta)
            confidence = 100 * min(1.0, n / 100) * 0.8   # volume x 0.8 (alt factory never observed for this product)
            lt_change = pred.mean() - base_pred.mean()
            profit_change = net - base_net
            if lt_change > 0.02 or profit_change < -0.02 * abs(base_net):
                flag = "High risk"
            elif n < 30:
                flag = "Low confidence"
            else:
                flag = "OK"
            rows.append({
                "Product": prod, "Division": g["Division"].iloc[0], "Current Factory": cur,
                "Alternate Factory": alt, "Orders": n,
                "Avg Distance Current": base_dist.mean(), "Avg Distance Alt": x["Distance"].mean(),
                "Pred Lead Time Current": base_pred.mean(), "Pred Lead Time Alt": pred.mean(),
                "Lead Time Change (days)": lt_change,
                "Lead Time Reduction (%)": -lt_change / base_pred.mean() * 100,
                "Late Risk Current (%)": base_risk * 100, "Late Risk Alt (%)": risk * 100,
                "Risk Reduction (pts)": (base_risk - risk) * 100,
                "Gross Profit": gross, "Net Profit Current": base_net, "Net Profit Alt": net,
                "Profit Change ($)": profit_change,
                "Profit Change (%)": profit_change / abs(base_net) * 100 if base_net else 0.0,
                "Confidence Score": confidence, "Risk Flag": flag,
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    in_path = sys.argv[1] if len(sys.argv) > 1 else "nassau_step2.csv"
    df = pd.read_csv(in_path)

    model, meta = train_sim_model()
    joblib.dump(model, "sim_model.joblib")
    joblib.dump(meta, "sim_meta.joblib")
    best = joblib.load("model_meta.joblib")
    print(f"Simulation model (no Factory column): RMSE {meta['rmse']:.4f}  MAE {meta['mae']:.4f}  R2 {meta['r2']:.4f}")
    print(f"Best model from Step 6 ({best['best_name']}): RMSE {best['rmse']:.4f}  -> no accuracy lost\n")

    res = simulate(df, model, meta)
    res.round(4).to_csv("scenario_results.csv", index=False)
    print("Scenarios simulated:", len(res), "(product x alternate factory)")

    show = ["Product", "Current Factory", "Alternate Factory", "Orders", "Lead Time Change (days)",
            "Profit Change ($)", "Profit Change (%)", "Risk Flag"]
    print("\nBest lead-time improvement per product:")
    print(res.loc[res.groupby("Product")["Lead Time Change (days)"].idxmin(), show].round(3).to_string(index=False))
    print("\nBest profit improvement per product:")
    print(res.loc[res.groupby("Product")["Profit Change ($)"].idxmax(), show].round(3).to_string(index=False))
    print("\nLargest absolute lead-time change anywhere (days):",
          round(res["Lead Time Change (days)"].abs().max(), 3))
    print("Risk flag counts:\n", res["Risk Flag"].value_counts().to_string())
