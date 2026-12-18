"""FraudGraphX dashboard: model results, laundering rings and explanations.

Reads only the small bundle in app/data/ (built by `python -m app.export`).
Set FRAUDGRAPHX_APP_DATA to read a bundle from somewhere else.

Run from the repo root: streamlit run app/streamlit_app.py
"""

import json
import os
import re
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA_DIR = Path(os.environ.get("FRAUDGRAPHX_APP_DATA", Path(__file__).resolve().parent / "data"))
REPO = "https://github.com/Sakina152/fraudgraphx"

BLUE = "#257de0"
BLUE_SCALE = ["#eef4fc", "#b9d3f5", "#6fa6eb", "#257de0", "#174f8f"]
GREY = "#b8c0cc"
INK = "#1d2733"
MUTED = "#5b6675"
GRID = "#e3e7ee"

# Short names for charts; the bundle's names are used in tables.
SHORT_NAMES = {
    "logistic_regression": "Logistic regression",
    "xgboost": "XGBoost",
    "xgboost_graph": "XGBoost + graph features",
    "sage": "GraphSAGE",
    "gine": "GINe",
    "gine_hybrid": "GINe + graph features",
    "ensemble": "Blend (XGBoost + GINe)",
}
MODEL_NOTES = {
    "logistic_regression": "Linear model, single-transaction features",
    "xgboost": "Gradient boosting, single-transaction features",
    "xgboost_graph": "Adds recent activity of both accounts",
    "sage": "GNN that sees who is connected",
    "gine": "GNN that also sees past transaction details",
    "gine_hybrid": "GINe plus the hand-made graph features",
    "ensemble": "Blend of XGBoost + graph features and GINe",
}
METRICS = {"pr_auc": "PR-AUC", "f1": "F1", "precision": "Precision", "recall": "Recall"}


# ---------- loading ----------

@st.cache_data
def load_meta() -> dict:
    return json.loads((DATA_DIR / "meta.json").read_text())


@st.cache_data
def load_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / name)


@st.cache_data
def load_parquet(name: str) -> pd.DataFrame | None:
    path = DATA_DIR / name
    return pd.read_parquet(path) if path.exists() else None


# ---------- formatting ----------

def short_name(model: str) -> str:
    return SHORT_NAMES.get(model, model)


def mean_std(values: pd.Series) -> str:
    if len(values) == 1:
        return f"{values.iloc[0]:.3f}"
    return f"{values.mean():.3f} ± {values.std():.3f}"


def money(amount: float, currency: str) -> str:
    return f"{amount:,.2f} {currency}"


def account_labels(tx: pd.DataFrame) -> dict:
    labels = {}
    for side, bank, account in (("src", "from_bank", "from_account"),
                                ("dst", "to_bank", "to_account")):
        for key, b, a in tx[[side, bank, account]].itertuples(index=False):
            labels[key] = f"{a} (bank {b})"
    return labels


def window_text(window: str) -> str:
    return f"last {window[:-1]} hours"


def describe_feature(name: str, value: str) -> tuple[str, str]:
    """Plain-English name and value for a model feature."""
    def number() -> float | None:
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    x = number()
    fixed = {
        "payment_format": ("Payment format", value),
        "payment_currency": ("Currency paid", value),
        "receiving_currency": ("Currency received", value),
        "hour": ("Hour of day", f"{x:.0f}:00" if x is not None else value),
        "same_bank": ("Both accounts at the same bank", "yes" if x == 1 else "no"),
        "self_transfer": ("Transfer to own account", "yes" if x == 1 else "no"),
        "currency_exchange": ("Currency exchanged", "yes" if x == 1 else "no"),
        "log_amount_usd": ("Amount", f"${np.expm1(x):,.0f}" if x is not None else value),
        "pair_count": ("Earlier payments from sender to receiver (72 h)",
                       f"{x:.0f}" if x is not None else value),
        "reverse_pair_count": ("Earlier payments from receiver to sender (72 h)",
                               f"{x:.0f}" if x is not None else value),
    }
    if name in fixed:
        return fixed[name]

    match = re.fullmatch(r"(src|dst)_(out|in)_(count|log_usd|new_partners)_(\d+h)", name)
    if match:
        side, direction, kind, window = match.groups()
        who = "Sender" if side == "src" else "Receiver"
        verb = "sent" if direction == "out" else "received"
        if kind == "count":
            text = f"{who}: payments {verb}, {window_text(window)}"
            shown = f"{x:.0f}" if x is not None else value
        elif kind == "log_usd":
            text = f"{who}: amount {verb}, {window_text(window)}"
            shown = f"${np.expm1(x):,.0f}" if x is not None else value
        else:
            partners = "new recipients" if direction == "out" else "new payers"
            text = f"{who}: {partners}, {window_text(window)}"
            shown = f"{x:.0f}" if x is not None else value
        return text, shown

    match = re.fullmatch(r"(src|dst)_minutes_since_(out|in)", name)
    if match:
        side, direction = match.groups()
        who = "Sender" if side == "src" else "Receiver"
        verb = "sent" if direction == "out" else "received"
        if x is None:
            shown = "never" if value == "missing" else value
        elif x >= 120:
            shown = f"{x / 60:.0f} hours"
        else:
            shown = f"{x:.0f} minutes"
        return f"{who}: time since last payment {verb}", shown

    return name, value


# ---------- charts ----------

def style(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=24, t=8, b=8),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=INK, size=13),
        showlegend=False,
        hoverlabel=dict(bgcolor="white", font_color=INK, bordercolor=GRID),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, tickfont=dict(color=MUTED),
                     title_font=dict(color=MUTED, size=12))
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, tickfont=dict(color=INK))
    return fig


def model_chart(summary: pd.DataFrame, best: str, random_pr_auc: float) -> go.Figure:
    """PR-AUC per model, best model highlighted, value written at each bar."""
    labels = [short_name(m) for m in summary.index]
    colors = [BLUE if m == best else GREY for m in summary.index]
    fig = go.Figure(go.Bar(
        x=summary["mean"], y=labels, orientation="h", width=0.55,
        marker=dict(color=colors, cornerradius=4),
        text=[f"{v:.3f}" for v in summary["mean"]], textposition="outside",
        textfont=dict(color=INK), cliponaxis=False,
        customdata=np.column_stack([[MODEL_NOTES.get(m, "") for m in summary.index],
                                    summary["std"]]),
        hovertemplate="<b>%{y}</b><br>%{customdata[0]}<br>PR-AUC %{x:.3f} "
                      "± %{customdata[1]:.3f}<extra></extra>",
    ))
    fig.add_vline(x=random_pr_auc, line=dict(color=MUTED, dash="dot", width=1))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(title="Test PR-AUC, mean over 3 seeds",
                     range=[0, summary["mean"].max() * 1.18])
    return style(fig, 60 + 46 * len(labels))


def recall_heatmap(table: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Heatmap(
        z=table.values, x=list(table.columns), y=list(table.index),
        colorscale=[[i / (len(BLUE_SCALE) - 1), c] for i, c in enumerate(BLUE_SCALE)],
        zmin=0, zmax=1, xgap=3, ygap=3, showscale=False,
        hovertemplate="<b>%{y}</b><br>%{x}: %{z:.0%} caught<extra></extra>",
    ))
    # Dark text on light cells, white text on dark cells.
    for i, row in enumerate(table.values):
        for j, v in enumerate(row):
            fig.add_annotation(x=table.columns[j], y=table.index[i], text=f"{v:.2f}",
                               showarrow=False,
                               font=dict(color="white" if v >= 0.6 else INK, size=12))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(side="top", showgrid=False, tickfont=dict(color=INK))
    return style(fig, 70 + 40 * len(table))


def contribution_chart(rows: pd.DataFrame) -> go.Figure:
    """SHAP contributions: blue pushes towards laundering, grey away from it."""
    labels = [f"{name}: <b>{value}</b>" for name, value in zip(rows["name"], rows["shown"])]
    fig = go.Figure(go.Bar(
        x=rows["contribution"], y=labels, orientation="h", width=0.55,
        marker=dict(color=[BLUE if v >= 0 else GREY for v in rows["contribution"]],
                    cornerradius=4),
        text=[f"{v:+.2f}" for v in rows["contribution"]], textposition="outside",
        cliponaxis=False, textfont=dict(color=INK),
        hovertemplate="%{y}<br>%{x:+.3f} log-odds<extra></extra>",
    ))
    fig.add_vline(x=0, line=dict(color=MUTED, width=1))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    # Room beyond each bar end for its value label.
    pad = rows["contribution"].abs().max() * 0.3
    low, high = min(0, rows["contribution"].min()), max(0, rows["contribution"].max())
    fig.update_xaxes(title="Push towards laundering (log-odds)",
                     range=[low - (pad if low < 0 else 0.05), high + pad])
    return style(fig, 60 + 48 * len(rows))


def ring_figure(tx: pd.DataFrame) -> go.Figure:
    """Accounts as circles sized by activity, flagged transactions as arrows."""
    labels = account_labels(tx)
    graph = nx.MultiDiGraph()
    graph.add_edges_from(zip(tx["src"], tx["dst"]))
    layout_graph = nx.Graph(graph)
    pos = nx.kamada_kawai_layout(layout_graph) if len(layout_graph) > 2 else \
        nx.spring_layout(layout_graph, seed=0)

    fig = go.Figure()
    tx = tx.assign(pair=[tuple(sorted(p)) for p in zip(tx["src"], tx["dst"])])
    tx["slot"] = tx.groupby("pair").cumcount()
    tx["slots"] = tx.groupby("pair")["slot"].transform("size")
    hx, hy, htext = [], [], []
    for t in tx.itertuples():
        (x0, y0), (x1, y1) = pos[t.src], pos[t.dst]
        fig.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x",
                           ayref="y", showarrow=True, arrowhead=2, arrowsize=1.1,
                           arrowwidth=1.6, arrowcolor="#8fa0b5", standoff=14,
                           startstandoff=14)
        f = 0.5 if t.slots == 1 else 0.35 + 0.3 * t.slot / (t.slots - 1)
        hx.append(x0 + f * (x1 - x0))
        hy.append(y0 + f * (y1 - y0))
        htext.append(
            f"<b>{money(t.amount_paid, t.payment_currency)}</b> · {t.payment_format}"
            f"<br>{t.timestamp:%d %b %H:%M}<br>{labels[t.src]} → {labels[t.dst]}"
        )
    fig.add_trace(go.Scatter(
        x=hx, y=hy, mode="markers", hovertext=htext, hoverinfo="text",
        marker=dict(size=10, color=BLUE, line=dict(color="white", width=2)),
    ))

    degree = pd.concat([tx["src"], tx["dst"]]).value_counts()
    sent, received = tx.groupby("src").size(), tx.groupby("dst").size()
    nodes = list(graph.nodes)
    show_text = len(nodes) <= 14
    fig.add_trace(go.Scatter(
        x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes],
        mode="markers+text" if show_text else "markers",
        text=[labels[n].split(" ")[0][-5:] for n in nodes] if show_text else None,
        textposition="bottom center", textfont=dict(color=MUTED, size=11),
        marker=dict(size=[14 + 4 * min(degree[n], 6) for n in nodes], color="white",
                    line=dict(color=INK, width=2)),
        hoverinfo="text",
        hovertext=[f"<b>{labels[n]}</b><br>sent {sent.get(n, 0)}, received "
                   f"{received.get(n, 0)} flagged payments" for n in nodes],
    ))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x")
    return style(fig, 480)


# ---------- page parts ----------

def kpi(column, label: str, value: str, note: str) -> None:
    with column.container(border=True):
        st.markdown(f"<div class='kpi-label'>{label}</div>"
                    f"<div class='kpi-value'>{value}</div>"
                    f"<div class='kpi-note'>{note}</div>", unsafe_allow_html=True)


def model_table(runs: pd.DataFrame, names: dict) -> pd.DataFrame:
    order = [m for m in names if m in set(runs["model"])]
    rows = []
    for model in order:
        group = runs[runs["model"] == model]
        row = {"Model": names[model], "Seeds": len(group)}
        row.update({label: mean_std(group[f"test_{m}"]) for m, label in METRICS.items()})
        rows.append(row)
    return pd.DataFrame(rows)


def recall_table(runs: pd.DataFrame, names: dict) -> pd.DataFrame:
    columns = [c for c in runs if c.startswith("recall_")]
    patterns = sorted(c for c in columns if c != "recall_NONE")
    patterns += ["recall_NONE"] if "recall_NONE" in columns else []
    table = runs.groupby("model")[patterns].mean()
    table = table.loc[[m for m in names if m in table.index]]
    table.index = [short_name(m) for m in table.index]
    table.columns = [c.removeprefix("recall_").title().replace("None", "No pattern")
                     for c in patterns]
    return table.round(2)


def page_header(title: str, subtitle: str) -> None:
    st.markdown(f"<h1 class='page-title'>{title}</h1>"
                f"<p class='page-subtitle'>{subtitle}</p>", unsafe_allow_html=True)


# ---------- pages ----------

def overview() -> None:
    meta = load_meta()
    names = meta["names"]
    runs = load_csv("runs.csv")
    ring_results = load_csv("ring_results.csv")
    best = meta["best_model"]
    random_pr_auc = meta["test_laundering"] / meta["test_transactions"]

    st.markdown(
        "<div class='hero'><div class='eyebrow'>Graph machine learning · Anti-money laundering"
        "</div><h1>Finding money-laundering rings in 5 million bank transactions</h1>"
        "<p>Launderers split money across many accounts, so each payment can look normal "
        "on its own. FraudGraphX scores every transaction using the network around it, "
        "then groups the alerts into <b>rings</b>: connected groups of accounts an "
        "investigator can review as one case.</p></div>",
        unsafe_allow_html=True,
    )
    left, right, _ = st.columns([1.3, 1.3, 4], vertical_alignment="center")
    left.link_button("Code on GitHub", REPO, icon=":material/code:", width="stretch")
    pages = st.session_state.get("pages")
    if pages:
        right.page_link(pages["rings"], label="Explore the rings", icon=":material/hub:")

    best_runs = runs[runs["model"] == best]
    plain = runs.loc[runs["model"] == "xgboost", "test_pr_auc"].mean()
    graph = runs.loc[runs["model"] == "xgboost_graph", "test_pr_auc"].mean()
    rings = ring_results[ring_results["model"] == best]
    c = st.columns(4)
    kpi(c[0], "Best model, test PR-AUC", f"{best_runs['test_pr_auc'].mean():.2f}",
        f"Random guessing scores {random_pr_auc:.3f}")
    kpi(c[1], "Gain from graph features", f"{graph / plain:.0f}×",
        f"XGBoost PR-AUC {plain:.2f} → {graph:.2f}")
    kpi(c[2], "Alerts in rings that are laundering",
        f"{rings['ring_transaction_precision'].mean():.0%}",
        f"vs {rings['outside_ring_precision'].mean():.0%} for alerts outside rings")
    kpi(c[3], "Top 20 rings that are real", f"{rings['top_20_rings_mostly_laundering'].mean():.0%}",
        "Mostly laundering, in every seed")

    st.markdown("### Which model finds laundering best?")
    st.caption("Test days (8 to 10 September). PR-AUC rewards ranking the rare laundering "
               "transactions above the rest; the dotted line is random guessing.")
    summary = runs.groupby("model")["test_pr_auc"].agg(["mean", "std"]).fillna(0)
    summary = summary.loc[[m for m in names if m in summary.index]]
    chart, notes = st.columns([3, 2], gap="large")
    chart.plotly_chart(model_chart(summary, best, random_pr_auc), width="stretch",
                       config={"displayModeBar": False})
    with notes:
        st.markdown(
            "**What the comparison shows**\n\n"
            "- **The network is the signal.** Adding each account's recent activity makes "
            f"XGBoost {graph / plain:.0f}× better.\n"
            "- **GINe learns it from raw transactions**, with no hand-made features, and "
            "has the best precision of the single models.\n"
            "- **The two make different mistakes**, so blending them gives the best model."
        )
    with st.expander("All metrics (mean ± standard deviation over seeds)"):
        st.dataframe(model_table(runs, names), hide_index=True, width="stretch")

    st.markdown("### Which laundering patterns are caught?")
    st.caption("Share of each pattern's laundering transactions that are flagged. "
               "'No pattern' is laundering outside any labelled pattern.")
    st.plotly_chart(recall_heatmap(recall_table(runs, names)), width="stretch",
                    config={"displayModeBar": False})

    with st.expander("Ring detection by model"):
        table = ring_results.groupby("model").agg(
            rings=("rings", "mean"),
            in_rings=("ring_transaction_precision", "mean"),
            outside=("outside_ring_precision", "mean"),
            top20=("top_20_rings_mostly_laundering", "mean"),
            covered=("attempts_half_covered", "mean"),
        )
        table = table.loc[[m for m in names if m in table.index]]
        table.index = [short_name(m) for m in table.index]
        st.dataframe(table, width="stretch", column_config={
            "rings": st.column_config.NumberColumn("Rings found", format="%.0f"),
            "in_rings": st.column_config.NumberColumn("Laundering share in rings",
                                                      format="percent"),
            "outside": st.column_config.NumberColumn("Laundering share outside rings",
                                                     format="percent"),
            "top20": st.column_config.NumberColumn("Top 20 rings mostly laundering",
                                                   format="percent"),
            "covered": st.column_config.NumberColumn("Attempts at least half in rings",
                                                     format="percent"),
        })
        st.caption("Test days, mean over seeds.")


def rings_page() -> None:
    meta = load_meta()
    rings = load_csv("rings.csv")
    tx = load_parquet("ring_transactions.parquet")
    page_header(
        "Laundering rings",
        f"{len(rings)} rings found by the {short_name(meta['best_model'])} in the two test "
        "days, ranked by total score. Pick one to see how its money moves.",
    )
    rings["start"] = pd.to_datetime(rings["start"])
    rings["end"] = pd.to_datetime(rings["end"])

    with st.container(border=True):
        c = st.columns([2, 2, 3])
        lo, hi = int(rings["accounts"].min()), int(rings["accounts"].max())
        accounts = c[0].slider("Accounts in ring", lo, max(hi, lo + 1), (lo, max(hi, lo + 1)))
        formats = sorted(tx["payment_format"].unique())
        chosen = c[1].multiselect("Uses payment format", formats, placeholder="Any")
        search = c[2].text_input("Find an account or bank", placeholder="e.g. 8000E1590")

    keep = rings["accounts"].between(*accounts)
    if chosen:
        keep &= rings["ring"].isin(tx.loc[tx["payment_format"].isin(chosen), "ring"])
    if search:
        text = (tx["from_bank"] + " " + tx["from_account"] + " " + tx["to_bank"] + " "
                + tx["to_account"])
        keep &= rings["ring"].isin(
            tx.loc[text.str.contains(search, case=False, regex=False), "ring"])
    shown = rings[keep].reset_index(drop=True)
    if shown.empty:
        st.info("No ring matches these filters.")
        return

    left, right = st.columns([2, 3], gap="large")
    with left:
        st.markdown(f"**{len(shown)} of {len(rings)} rings** · click a row")
        listing = pd.DataFrame({
            "Rank": shown["ring"] + 1,
            "Accounts": shown["accounts"],
            "Payments": shown["transactions"],
            "First payment": shown["start"],
            "Hours": ((shown["end"] - shown["start"]).dt.total_seconds() / 3600).round(),
        })
        event = st.dataframe(
            listing, hide_index=True, width="stretch", height=520, on_select="rerun",
            selection_mode="single-row", key="ring_table",
            column_config={
                "First payment": st.column_config.DatetimeColumn(format="DD MMM HH:mm"),
                "Hours": st.column_config.NumberColumn(format="%d"),
            },
        )
    selected = event.selection.rows if event is not None else []
    info = shown.iloc[selected[0] if selected else 0]
    ring_id = int(info["ring"])
    members = tx[tx["ring"] == ring_id].sort_values("timestamp")

    with right:
        st.markdown(f"#### Ring #{ring_id + 1}")
        c = st.columns(3)
        c[0].metric("Accounts", int(info["accounts"]))
        c[1].metric("Flagged payments", int(info["transactions"]))
        hours = (info["end"] - info["start"]).total_seconds() / 3600
        c[2].metric("Active for", f"{hours:.0f} h")
        st.plotly_chart(ring_figure(members), width="stretch",
                        config={"displayModeBar": False})
        st.caption("Circles are accounts (bigger = more flagged payments), arrows are "
                   "flagged payments. Hover the blue dots for details.")

    st.markdown("#### Payments in this ring")
    labels = account_labels(members)
    st.dataframe(pd.DataFrame({
        "Time": members["timestamp"],
        "From": members["src"].map(labels),
        "To": members["dst"].map(labels),
        "Amount": members["amount_paid"],
        "Currency": members["payment_currency"],
        "Format": members["payment_format"],
    }), hide_index=True, width="stretch", column_config={
        "Time": st.column_config.DatetimeColumn(format="DD MMM HH:mm"),
        "Amount": st.column_config.NumberColumn(format="%.2f"),
    })

    with st.expander("Evaluation: was it really laundering?"):
        st.caption("Labels from the simulator. A real investigator would not have them; "
                   "they are shown only to check the model.")
        patterns = members["pattern"].dropna().value_counts() if "pattern" in members \
            else pd.Series(dtype=int)
        c = st.columns(3)
        c[0].metric("Payments that are laundering", f"{members['is_laundering'].mean():.0%}")
        c[1].metric("Labelled laundering attempts",
                    int(members.loc[members["attempt_id"] >= 0, "attempt_id"].nunique()))
        c[2].metric("Patterns", ", ".join(p.title() for p in patterns.index) or "none")


def explain_page() -> None:
    page_header("Why was it flagged?",
                "For each payment in a ring: the features that pushed XGBoost's score up, "
                "and the earlier payments GINe relied on most.")
    features = load_parquet("explain_features.parquet")
    neighbours = load_parquet("explain_neighbours.parquet")
    if features is None and neighbours is None:
        st.info("Explanations are not generated yet.")
        return
    tx = load_parquet("ring_transactions.parquet")
    rows = set()
    for df in (features, neighbours):
        if df is not None:
            rows |= set(df["row"])
    options = tx[tx["row"].isin(rows)].sort_values(["ring", "timestamp"])
    if options.empty:
        st.info("No ring payment has an explanation in this bundle.")
        return

    with st.container(border=True):
        c = st.columns([1, 3])
        ring_ids = sorted(options["ring"].unique())
        ring_id = c[0].selectbox("Ring", ring_ids, format_func=lambda r: f"Ring #{r + 1}")
        in_ring = options[options["ring"] == ring_id]
        labels = account_labels(in_ring)
        choices = {
            t.row: f"{t.timestamp:%d %b %H:%M} · {money(t.amount_paid, t.payment_currency)}"
                   f" · {t.payment_format} · {labels[t.src].split(' ')[0]} → "
                   f"{labels[t.dst].split(' ')[0]}"
            for t in in_ring.itertuples()
        }
        row = c[1].selectbox("Payment", list(choices), format_func=choices.get)
    t = options.set_index("row").loc[row]

    st.markdown(
        f"<div class='tx-card'><b>{money(t['amount_paid'], t['payment_currency'])}</b> "
        f"by {t['payment_format']} on {t['timestamp']:%d %b %Y at %H:%M}<br>"
        f"<span class='muted'>{labels[t['src']]} → {labels[t['dst']]}</span></div>",
        unsafe_allow_html=True,
    )

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("#### What pushed the score up (XGBoost)")
        f = features[features["row"] == row].sort_values("rank") if features is not None \
            else pd.DataFrame()
        if f.empty:
            st.write("No feature explanation for this payment.")
        else:
            described = [describe_feature(n, v) for n, v in zip(f["feature"], f["value"])]
            f = f.assign(name=[d[0] for d in described], shown=[d[1] for d in described])
            st.plotly_chart(contribution_chart(f), width="stretch",
                            config={"displayModeBar": False})
            st.caption("SHAP contributions of the five most important features. Blue pushes "
                       "towards laundering, grey away from it.")
    with right:
        st.markdown("#### Earlier payments that mattered (GINe)")
        n = neighbours[neighbours["row"] == row].sort_values("rank") \
            if neighbours is not None else pd.DataFrame()
        if n.empty:
            st.write("No neighbour explanation for this payment.")
        else:
            st.dataframe(pd.DataFrame({
                "Impact": n["importance"],
                "When": n["timestamp"],
                "Amount": [money(a, c) for a, c in zip(n["amount_paid"], n["payment_currency"])],
                "Format": n["payment_format"],
            }), hide_index=True, width="stretch", column_config={
                "Impact": st.column_config.ProgressColumn(
                    format="%.2f", min_value=0.0,
                    max_value=float(max(n["importance"].max(), 1e-6))),
                "When": st.column_config.DatetimeColumn(format="DD MMM HH:mm"),
            })
            st.caption("Each earlier payment was removed in turn; impact is how much GINe's "
                       "score dropped without it.")

    with st.expander("Evaluation: was it really laundering?"):
        st.caption("Simulator labels, not available to an investigator.")
        c = st.columns(2)
        c[0].metric("This payment", "Laundering" if t["is_laundering"] else "Not laundering")
        if not n.empty:
            c[1].metric("Earlier payments above that are laundering",
                        f"{int(n['is_laundering'].sum())} of {len(n)}")


def method_page() -> None:
    meta = load_meta()
    page_header("How it works", "The pipeline, and the choices that keep the results honest.")
    weight = meta.get("ensemble_weight")
    steps = [
        ("Split by time",
         "Train on 1 to 6 September, tune on 6 to 8, test on 8 to 10. The simulator's last "
         "days are almost all laundering (59%, against 0.1% before), so they are removed: "
         "they would make the test far too easy."),
        ("Past-only graph features",
         "For each payment, what both accounts did in the previous 24 and 72 hours: payments, "
         "amounts, new partners. Only earlier payments are used, so nothing leaks from the "
         "future."),
        ("Graph neural networks",
         "GraphSAGE and GINe look at each payment's recent neighbourhood, two hops deep. A "
         "custom sampler on the GPU only ever sees payments made before the one being scored."),
        ("Blend",
         "XGBoost + graph features and GINe make different mistakes, so their scores are "
         "combined" + (f" ({weight:.0%} XGBoost, chosen on validation data)." if weight
                       else ", with a weight chosen on validation data.")),
        ("Rings",
         "Flagged payments that connect 3 or more accounts form a ring: one case for an "
         "investigator, ranked by total score."),
        ("Explanations",
         "SHAP values show which features drove XGBoost; removing earlier payments one at a "
         "time shows which ones GINe relied on."),
    ]
    for i, (title, text) in enumerate(steps, 1):
        with st.container(border=True):
            st.markdown(f"<div class='step'><span class='step-n'>{i}</span>"
                        f"<div><b>{title}</b><br>{text}</div></div>", unsafe_allow_html=True)

    st.markdown("### Limits")
    st.markdown(
        "- **The data is synthetic** (IBM's AML simulator), because real bank data is private.\n"
        "- **The model leans on a shortcut:** 85% of laundering uses ACH payments, and payment "
        "format is the top reason for almost every flagged ring payment.\n"
        "- **Only 10 days of data**, so nothing is known about long-term behaviour.\n"
        "- **Laundering outside any pattern is almost never caught**: with no network around "
        "it, there is little to find."
    )
    st.link_button("Full write-up on GitHub", REPO, icon=":material/code:")


CSS = """
<style>
.block-container {padding-top: 3.6rem; max-width: 1200px;}
.hero h1 {font-size: 2.2rem; line-height: 1.2; margin: 0.2rem 0 0.6rem; font-weight: 700;}
.hero p {font-size: 1.08rem; color: #3b4757; max-width: 760px;}
.eyebrow {color: #257de0; font-weight: 600; font-size: 0.85rem; letter-spacing: 0.04em;
          text-transform: uppercase;}
.page-title {font-size: 1.9rem; margin-bottom: 0.1rem;}
.page-subtitle {color: #5b6675; font-size: 1.02rem; margin-bottom: 1.2rem;}
.kpi-label {color: #5b6675; font-size: 0.86rem; min-height: 2.4em;}
.kpi-value {font-size: 2.1rem; font-weight: 700; color: #1d2733; line-height: 1.2;}
.kpi-note {color: #5b6675; font-size: 0.82rem;}
.tx-card {background: #f4f6f9; border-radius: 0.6rem; padding: 0.9rem 1.1rem;
          margin: 0.6rem 0 1rem; font-size: 1.02rem;}
.muted {color: #5b6675; font-size: 0.92rem;}
.step {display: flex; gap: 0.9rem; align-items: flex-start;}
.step-n {background: #257de0; color: white; border-radius: 50%; min-width: 1.8rem;
         height: 1.8rem; display: inline-flex; align-items: center; justify-content: center;
         font-weight: 700;}
.footer {color: #5b6675; font-size: 0.82rem; margin-top: 2.5rem; border-top: 1px solid #e3e7ee;
         padding-top: 0.8rem;}
</style>
"""


def main() -> None:
    st.set_page_config(page_title="FraudGraphX", page_icon=":material/hub:", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    pages = {
        "overview": st.Page(overview, title="Overview", icon=":material/insights:",
                            default=True),
        "rings": st.Page(rings_page, title="Rings", icon=":material/hub:", url_path="rings"),
        "explain": st.Page(explain_page, title="Explain", icon=":material/manage_search:",
                           url_path="explain"),
        "method": st.Page(method_page, title="How it works", icon=":material/schema:",
                          url_path="method"),
    }
    st.session_state["pages"] = pages
    current = st.navigation(list(pages.values()), position="top")
    current.run()
    st.markdown(
        "<div class='footer'>FraudGraphX · synthetic data from IBM's AML transaction "
        f"simulator (HI-Small) · <a href='{REPO}'>source code</a></div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
