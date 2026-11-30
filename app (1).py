"""Nassau Candy - Factory Reallocation & Shipping Optimization dashboard.

Run with:  streamlit run app.py
"""
import os

import altair as alt
import pandas as pd
import streamlit as st

from helpers import factory_table, flagged_scenarios, short_name, train_model
from step8_simulation import DEFAULT_RATE, simulate
from step9_10_recommend import compute_kpis, recommend

BASE = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, GRAY, RED = "#257de0", "#f47230", "#8a8a8a", "#ec4647"
ALL = "All products"
SHIP_ORDER = ["Same Day", "First Class", "Second Class", "Standard Class"]

st.set_page_config(page_title="Nassau Candy | Factory Optimization", layout="wide")


# ------------------------------------------------------------------ data + model
@st.cache_data
def load_data():
    return pd.read_csv(os.path.join(BASE, "nassau_step2.csv"))


@st.cache_resource
def get_model(_df):
    return train_model(_df)


@st.cache_data
def run_sim(rate, regions, modes):
    df = load_data()
    model, meta = get_model(df)
    return simulate(df, model, meta, rate=rate, region=list(regions), ship_mode=list(modes))


df = load_data()
model, meta = get_model(df)


# ------------------------------------------------------------------ chart helpers
def status_bars(data, x, y, title, ytitle):
    """Bar chart coloured by scenario status (OK / Low confidence / High risk)."""
    return (alt.Chart(data).mark_bar().encode(
        x=alt.X(f"{x}:N", title=None, sort=None, axis=alt.Axis(labelAngle=0, labelLimit=160)),
        y=alt.Y(f"{y}:Q", title=ytitle),
        color=alt.Color("Status:N", title="Status", scale=alt.Scale(
            domain=["OK", "Low confidence", "High risk"], range=[BLUE, GRAY, RED])),
        tooltip=[x, "Status", alt.Tooltip(f"{y}:Q", format=",.3f")],
    ).properties(title=title, height=280, width="container"))


def grouped_bars(data, x, y, series, title, ytitle):
    """Current vs Recommended side-by-side bars."""
    return (alt.Chart(data).mark_bar().encode(
        x=alt.X(f"{x}:N", title=None, sort=None, axis=alt.Axis(labelAngle=-25, labelLimit=170)),
        xOffset=f"{series}:N",
        y=alt.Y(f"{y}:Q", title=ytitle),
        color=alt.Color(f"{series}:N", title=None, scale=alt.Scale(
            domain=["Current", "Recommended"], range=[BLUE, ORANGE]), legend=alt.Legend(orient="top")),
        tooltip=[x, series, alt.Tooltip(f"{y}:Q", format=",.3f")],
    ).properties(title=title, height=300, width="container"))


def simple_bars(data, x, y, title, ytitle, color=BLUE):
    return (alt.Chart(data).mark_bar(color=color).encode(
        x=alt.X(f"{x}:N", title=None, sort=None, axis=alt.Axis(labelAngle=-25, labelLimit=170)),
        y=alt.Y(f"{y}:Q", title=ytitle),
        tooltip=[x, alt.Tooltip(f"{y}:Q", format=",.3f")],
    ).properties(title=title, height=300, width="container"))


# ------------------------------------------------------------------ sidebar controls
st.sidebar.title("Controls")
products = sorted(df["Product Name"].unique())
options = [ALL] + products
default_index = options.index("Wonka Bar - Milk Chocolate")
product = st.sidebar.selectbox("Product", options, index=default_index)

all_regions = sorted(df["Region"].unique())
regions = st.sidebar.multiselect("Destination region", all_regions, default=all_regions)
all_modes = [m for m in SHIP_ORDER if m in set(df["Ship Mode"])]
modes = st.sidebar.multiselect("Ship mode", all_modes, default=all_modes)

priority = st.sidebar.slider("Optimization priority", 0, 100, 50)
st.sidebar.caption("0 = maximize profit  |  100 = maximize speed")

rate = st.sidebar.select_slider(
    "Shipping cost ($ per unit per mile)",
    options=[0.00002, 0.00005, 0.0001, 0.0002, 0.0003, 0.0005],
    value=DEFAULT_RATE, format_func=lambda v: f"${v:.5f}")
st.sidebar.caption("The data has no shipping cost, so this is an assumption. Try different values.")
top_n = st.sidebar.slider("Recommendations per product", 1, 4, 3)

# ------------------------------------------------------------------ run simulation
st.title("Nassau Candy: Factory Reallocation & Shipping Optimization")
st.caption("Predicts shipping lead time, simulates moving each product to another factory, "
           "and recommends the best reassignments.")

if not regions or not modes:
    st.warning("Pick at least one region and one ship mode in the sidebar.")
    st.stop()

res = run_sim(rate, tuple(regions), tuple(modes))
if res.empty:
    st.warning("No orders match the current filters.")
    st.stop()

rec = recommend(res, priority / 100, top_n)
kpis = compute_kpis(rec, res)

if product == ALL:
    res_view, rec_view = res, rec
else:
    res_view, rec_view = res[res["Product"] == product], rec[rec["Product"] == product]

tab1, tab2, tab3, tab4 = st.tabs([
    "Factory Optimization Simulator", "What-If Scenario Analysis",
    "Recommendation Dashboard", "Risk & Impact Panel"])

# ------------------------------------------------------------------ tab 1: simulator
with tab1:
    if product == ALL:
        sim_product = res.groupby("Product")["Orders"].first().idxmax()
        st.info(f"Showing the highest-volume product ({sim_product}). "
                "Choose a product in the sidebar to see another.")
    else:
        sim_product = product

    ft = factory_table(res, sim_product)
    if ft.empty:
        st.info("No orders for this product under the current filters.")
    else:
        current = ft.iloc[0]["Factory"]
        n_orders = int(res[res["Product"] == sim_product]["Orders"].iloc[0])
        st.subheader(sim_product)
        st.caption(f"Currently made at **{current}**. Predictions use {n_orders:,} historical orders "
                   "that match your filters, re-routed from each alternate factory.")
        st.dataframe(ft, hide_index=True)

        alt_rows = ft[ft["Role"] == "Alternate"]
        c1, c2 = st.columns(2)
        with c1:
            st.altair_chart(status_bars(alt_rows, "Factory", "Lead Time Change (days)",
                                        "Predicted lead time change vs current (negative = faster)",
                                        "Days"))
        with c2:
            st.altair_chart(status_bars(alt_rows, "Factory", "Profit Change ($)",
                                        "Profit change vs current (positive = better)", "$"))
        st.caption("Lead-time differences are tiny because, in this data, distance barely affects "
                   "lead time. Ship mode matters far more.")

# ------------------------------------------------------------------ tab 2: what-if
with tab2:
    top1 = rec_view[rec_view["Rank"] == 1]
    if top1.empty:
        st.info("No recommended reassignment for the current selection: keep the current factory.")
    else:
        top1 = top1.sort_values("Priority Score", ascending=False)
        label = top1["Product"].map(short_name)
        comp = pd.DataFrame({
            "Label": label.values,
            "Product": top1["Product"].values,
            "Current Factory": top1["Current Factory"].values,
            "Recommended Factory": top1["Alternate Factory"].values,
            "Lead Time Current (days)": top1["Pred Lead Time Current"].values,
            "Lead Time Recommended (days)": top1["Pred Lead Time Alt"].values,
            "Lead Time Change (days)": top1["Lead Time Change (days)"].values,
            "Distance Current (mi)": top1["Avg Distance Current"].values,
            "Distance Recommended (mi)": top1["Avg Distance Alt"].values,
            "Profit Change ($)": top1["Profit Change ($)"].values,
        })

        def long(cur_col, rec_col):
            return pd.concat([
                pd.DataFrame({"Label": comp["Label"], "Series": "Current", "Value": comp[cur_col]}),
                pd.DataFrame({"Label": comp["Label"], "Series": "Recommended", "Value": comp[rec_col]}),
            ])

        c1, c2 = st.columns(2)
        with c1:
            st.altair_chart(grouped_bars(long("Lead Time Current (days)", "Lead Time Recommended (days)"),
                                         "Label", "Value", "Series",
                                         "Predicted lead time: current vs recommended", "Days"))
        with c2:
            st.altair_chart(simple_bars(comp, "Label", "Lead Time Change (days)",
                                        "Lead-time improvement (negative = faster)", "Days"))
        c3, c4 = st.columns(2)
        with c3:
            st.altair_chart(grouped_bars(long("Distance Current (mi)", "Distance Recommended (mi)"),
                                         "Label", "Value", "Series",
                                         "Average shipping distance: current vs recommended", "Miles"))
        with c4:
            st.altair_chart(simple_bars(comp, "Label", "Profit Change ($)",
                                        "Profit change from the recommended move", "$", color=ORANGE))
        st.dataframe(comp.drop(columns=["Label"]).round(3), hide_index=True)

# ------------------------------------------------------------------ tab 3: recommendations
with tab3:
    st.subheader("Key performance indicators")
    st.caption("Calculated on the best recommendation for every product that matches your region "
               "and ship-mode filters.")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Lead Time Reduction", f"{kpis['Lead Time Reduction (%)']:.2f}%",
              help="Order-weighted predicted lead-time reduction.")
    k2.metric("Profit Impact Stability", f"{kpis['Profit Impact Stability (%)']:.0f}%",
              help="Share of recommendations that do not reduce profit.")
    k3.metric("Scenario Confidence Score", f"{kpis['Scenario Confidence Score']:.0f} / 80",
              help="Based on how many orders support each scenario (maximum 80).")
    k4.metric("Recommendation Coverage", f"{kpis['Recommendation Coverage (%)']:.0f}%",
              help="Share of products with at least one eligible recommendation.")
    st.caption(f"Estimated total profit change if all rank-1 moves are made: "
               f"**${kpis['Total Profit Change ($)']:,.0f}** (at the shipping rate you chose). "
               f"Coverage counting only well-supported products: {kpis['Reliable Coverage (%)']:.0f}%.")

    st.subheader("Ranked reassignment suggestions")
    if rec_view.empty:
        st.info("No eligible recommendation here: keep the current factory.")
    else:
        show = rec_view[["Product", "Current Factory", "Alternate Factory", "Rank", "Orders",
                         "Lead Time Change (days)", "Lead Time Reduction (%)", "Profit Change ($)",
                         "Profit Change (%)", "Confidence Score", "Risk Flag", "Score"]].round(3)
        st.dataframe(show, hide_index=True)
        st.download_button("Download recommendations (CSV)", show.to_csv(index=False),
                           file_name="recommendations.csv", mime="text/csv")

    kept = sorted(set(res_view["Product"]) - set(rec_view["Product"]))
    if kept:
        st.caption("Keep current factory (no eligible alternative): " + ", ".join(kept))

# ------------------------------------------------------------------ tab 4: risk
with tab4:
    high = flagged_scenarios(res_view)
    low_conf = rec_view[rec_view["Risk Flag"] == "Low confidence"]
    losing = rec_view[rec_view["Profit Change ($)"] < 0]

    m1, m2, m3 = st.columns(3)
    m1.metric("High-risk reassignments", len(high))
    m2.metric("Low-confidence recommendations", len(low_conf))
    m3.metric("Recommendations that lose profit", len(losing))

    st.subheader("Profit impact alerts")
    if rec_view.empty:
        st.info("No recommendations to check for this selection.")
    elif losing.empty:
        st.success("None of the recommendations reduce profit at the current settings.")
    for _, r in losing.iterrows():
        st.error(f"{r['Product']} -> {r['Alternate Factory']}: profit falls "
                 f"${abs(r['Profit Change ($)']):,.2f} ({r['Profit Change (%)']:.2f}%).")

    st.subheader("Low-confidence warnings")
    if rec_view.empty:
        st.info("No recommendations to check for this selection.")
    elif low_conf.empty:
        st.success("Every recommendation here is backed by 30+ orders.")
    else:
        st.warning(f"{len(low_conf)} recommendation(s) rest on fewer than 30 orders. "
                   "Treat them as exploratory, not as firm advice.")
        st.dataframe(low_conf[["Product", "Alternate Factory", "Orders", "Confidence Score",
                               "Profit Change ($)"]].round(2), hide_index=True)

    st.subheader("High-risk reassignments (avoid)")
    if high.empty:
        st.success("No high-risk reassignments for this selection.")
    else:
        st.dataframe(high[["Product", "Current Factory", "Alternate Factory", "Orders",
                           "Lead Time Change (days)", "Profit Change ($)", "Profit Change (%)",
                           "Reason"]].round(3), hide_index=True)

# ------------------------------------------------------------------ method notes
with st.expander("Method and assumptions"):
    st.markdown(
        f"""
- **Lead time** = ship date minus order date, corrected for a constant date shift per order-year found in the raw data.
- **Model:** linear regression (RMSE {meta['rmse']:.2f} days, R2 {meta['r2']:.2f}). Ship mode explains almost all of the variation.
- **Reassignment effect:** each product ships from one factory in the data, so factory and product cannot be separated. A reassignment therefore acts through the **factory-to-customer distance** (customer locations are state centroids).
- **Profit:** shipping cost = rate x distance x units, with the rate you pick in the sidebar. Net profit = gross profit minus shipping cost.
- **Confidence** grows with the number of orders behind a product and is capped at 80, because no product has ever shipped from the alternate factory.
- **Late risk** = estimated chance an order takes more than 6 days.
        """)
