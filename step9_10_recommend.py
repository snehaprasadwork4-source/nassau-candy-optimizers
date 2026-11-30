"""Steps 9-10: Optimization / recommendations and KPIs.

Input : scenario_results.csv  (from Step 8)
Output: recommendations.csv, kpis.csv, slider_sensitivity.csv, recommended_profit_change.png
Importable: the Streamlit app uses recommend(...) and compute_kpis(...).

Scoring
-------
Each simulated scenario (product x alternate factory) gets three 0-1 scores (min-max across all scenarios):
    Speed Score  = lead-time reduction (%)
    Risk Score   = reduction in late-shipment risk (points)
    Profit Score = profit change (%)
    Score = w * (0.5*Speed + 0.5*Risk) + (1 - w) * Profit          w = speed weight (slider: 0 = profit, 1 = speed)
    Priority Score = Score x Confidence/100    (used only to order products against each other)
Eligible scenarios: not flagged "High risk" and they improve lead time OR profit.
Per product, eligible alternates are ranked by Score; the top N are the recommendations.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _norm(s):
    rng = s.max() - s.min()
    return (s - s.min()) / rng if rng > 1e-12 else pd.Series(0.5, index=s.index)


def score_scenarios(res, speed_weight=0.5):
    d = res.copy()
    d["Speed Score"] = _norm(d["Lead Time Reduction (%)"])
    d["Risk Score"] = _norm(d["Risk Reduction (pts)"])
    d["Profit Score"] = _norm(d["Profit Change (%)"])
    d["Score"] = (speed_weight * (0.5 * d["Speed Score"] + 0.5 * d["Risk Score"])
                  + (1 - speed_weight) * d["Profit Score"])
    d["Priority Score"] = d["Score"] * d["Confidence Score"] / 100
    d["Eligible"] = (d["Risk Flag"] != "High risk") & (
        (d["Lead Time Change (days)"] < 0) | (d["Profit Change ($)"] > 0))
    return d


def recommend(res, speed_weight=0.5, top_n=3):
    """Top-N alternate factories per product (eligible scenarios only)."""
    d = score_scenarios(res, speed_weight)
    el = d[d["Eligible"]].copy()
    el["Rank"] = el.groupby("Product")["Score"].rank(ascending=False, method="first").astype(int)
    rec = el[el["Rank"] <= top_n].sort_values(["Priority Score"], ascending=False)
    return rec.reset_index(drop=True)


def compute_kpis(rec, res):
    """The four KPIs from the brief, computed on the rank-1 recommendation of each product."""
    n_products = res["Product"].nunique()
    top = rec[rec["Rank"] == 1]
    if top.empty:
        return {"Lead Time Reduction (%)": 0.0, "Profit Impact Stability (%)": 0.0,
                "Worst Profit Change (%)": 0.0, "Scenario Confidence Score": 0.0,
                "Recommendation Coverage (%)": 0.0, "Reliable Coverage (%)": 0.0,
                "Total Profit Change ($)": 0.0}
    w = top["Orders"]
    lt_red = ((top["Pred Lead Time Current"] - top["Pred Lead Time Alt"]) * w).sum() \
        / (top["Pred Lead Time Current"] * w).sum() * 100
    return {
        "Lead Time Reduction (%)": lt_red,                                         # operational gain
        "Profit Impact Stability (%)": (top["Profit Change ($)"] >= 0).mean() * 100,  # share not losing money
        "Worst Profit Change (%)": top["Profit Change (%)"].min(),
        "Scenario Confidence Score": (top["Confidence Score"] * w).sum() / w.sum(),  # order-weighted
        "Recommendation Coverage (%)": top["Product"].nunique() / n_products * 100,
        "Reliable Coverage (%)": (top["Confidence Score"] >= 50).sum() / n_products * 100,
        "Total Profit Change ($)": top["Profit Change ($)"].sum(),
    }


if __name__ == "__main__":
    res = pd.read_csv("scenario_results.csv")

    # ---- default recommendations: balanced slider, top 3 per product ----
    rec = recommend(res, speed_weight=0.5, top_n=3)
    keep = ["Product", "Current Factory", "Alternate Factory", "Rank", "Orders",
            "Lead Time Change (days)", "Lead Time Reduction (%)", "Risk Reduction (pts)",
            "Profit Change ($)", "Profit Change (%)", "Confidence Score", "Risk Flag", "Score", "Priority Score"]
    rec[keep].round(4).to_csv("recommendations.csv", index=False)
    print("Recommendations (balanced, rank 1 per product):")
    print(rec[rec["Rank"] == 1][keep].round(3).to_string(index=False))

    # ---- KPIs ----
    kpis = compute_kpis(rec, res)
    pd.Series(kpis, name="Value").round(3).to_csv("kpis.csv", header=True)
    print("\nKPIs (rank-1 recommendation per product):")
    for k, v in kpis.items():
        print(f"  {k}: {v:.3f}")

    # ---- slider sensitivity: how rank-1 changes as the slider moves ----
    rows = []
    for w in [0.0, 0.25, 0.5, 0.75, 1.0]:
        r = recommend(res, speed_weight=w, top_n=1)
        for _, x in r.iterrows():
            rows.append({"Speed Weight": w, "Product": x["Product"], "Recommended Factory": x["Alternate Factory"],
                         "Lead Time Change (days)": x["Lead Time Change (days)"],
                         "Profit Change ($)": x["Profit Change ($)"]})
    sens = pd.DataFrame(rows)
    sens.round(4).to_csv("slider_sensitivity.csv", index=False)
    chg = (sens.pivot(index="Product", columns="Speed Weight", values="Recommended Factory"))
    print("\nRank-1 factory at different slider settings (0 = profit only, 1 = speed only):")
    print(chg.to_string())

    # ---- chart: profit change of rank-1 recommendations (products with >= 30 orders) ----
    top = rec[(rec["Rank"] == 1) & (rec["Orders"] >= 30)].sort_values("Profit Change ($)")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    labels = top["Product"] + "  →  " + top["Alternate Factory"]
    ax.barh(labels, top["Profit Change ($)"], color="#257de0", height=0.6)
    for i, v in enumerate(top["Profit Change ($)"]):
        ax.text(v, i, f" ${v:,.0f}", va="center", fontsize=9, color="#191919")
    ax.set_title("Estimated profit gain from top recommendation (products with 30+ orders)",
                 loc="left", fontsize=11, fontweight="bold")
    ax.set_xlabel("Shipping-cost saving over the data period ($, at the default shipping rate)")
    ax.grid(axis="y", visible=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlim(0, top["Profit Change ($)"].max() * 1.2)
    fig.tight_layout(); fig.savefig("recommended_profit_change.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    print("\nSaved: recommendations.csv, kpis.csv, slider_sensitivity.csv, recommended_profit_change.png")
