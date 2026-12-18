"""FraudGraphX dashboard: model results, laundering rings and explanations.

Reads only the small bundle in app/data/ (built by `python -m app.export`).
Set FRAUDGRAPHX_APP_DATA to read a bundle from somewhere else.

Run from the repo root: streamlit run app/streamlit_app.py
"""

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA_DIR = Path(os.environ.get("FRAUDGRAPHX_APP_DATA", Path(__file__).resolve().parent / "data"))
REPO = "https://github.com/Sakina152/fraudgraphx"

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


@dataclass(frozen=True)
class Palette:
    """Chart colours for one theme. Series hues are the first three validated slots."""

    ink: str
    muted: str
    grid: str
    surface: str
    neutral: str  # bars that are not highlighted
    blue: str
    orange: str
    aqua: str
    scale: tuple[str, ...]  # sequential, low to high
    strong_text: str  # text on the darkest heatmap cells
    strong_from: float  # heatmap value from which strong_text is used


LIGHT = Palette(
    ink="#1d2733", muted="#5b6675", grid="#e3e7ee", surface="#ffffff", neutral="#c3cad5",
    blue="#257de0", orange="#f47230", aqua="#00b894",
    scale=("#eef4fc", "#b9d3f5", "#6fa6eb", "#257de0", "#174f8f"),
    strong_text="#ffffff", strong_from=0.6,
)
DARK = Palette(
    ink="#e8ebf0", muted="#9aa5b4", grid="#323946", surface="#171a21", neutral="#4a5363",
    blue="#338ced", orange="#e76624", aqua="#00a888",
    scale=("#1e2633", "#1f3d66", "#245d9e", "#338ced", "#8cc0f7"),
    strong_text="#0b1220", strong_from=0.85,
)


def palette() -> Palette:
    """Colours of the theme the visitor is using (light if unknown)."""
    try:
        return DARK if st.context.theme.type == "dark" else LIGHT
    except AttributeError:
        return LIGHT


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
    try:
        x = float(value)
    except (TypeError, ValueError):
        x = None

    def count() -> str:
        return f"{x:.0f}" if x is not None else value

    def dollars() -> str:
        return f"${np.expm1(x):,.0f}" if x is not None else value

    fixed = {
        "payment_format": ("Payment format", value),
        "payment_currency": ("Currency paid", value),
        "receiving_currency": ("Currency received", value),
        "hour": ("Hour of day", f"{x:.0f}:00" if x is not None else value),
        "same_bank": ("Both accounts at the same bank", "yes" if x == 1 else "no"),
        "self_transfer": ("Transfer to own account", "yes" if x == 1 else "no"),
        "currency_exchange": ("Currency exchanged", "yes" if x == 1 else "no"),
        "log_amount_usd": ("Amount", dollars()),
        "pair_count": ("Earlier payments from sender to receiver (72 h)", count()),
        "reverse_pair_count": ("Earlier payments from receiver to sender (72 h)", count()),
    }
    if name in fixed:
        return fixed[name]

    match = re.fullmatch(r"(src|dst)_(out|in)_(count|log_usd|new_partners)_(\d+h)", name)
    if match:
        side, direction, kind, window = match.groups()
        who = "Sender" if side == "src" else "Receiver"
        verb = "sent" if direction == "out" else "received"
        if kind == "count":
            return f"{who}: payments {verb}, {window_text(window)}", count()
        if kind == "log_usd":
            return f"{who}: amount {verb}, {window_text(window)}", dollars()
        partners = "new recipients" if direction == "out" else "new payers"
        return f"{who}: {partners}, {window_text(window)}", count()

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

PLOT_CONFIG = {"displayModeBar": False}


def style(fig: go.Figure, height: int, legend: bool = False) -> go.Figure:
    p = palette()
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=28, t=8, b=8),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=p.ink, size=13,
                  family='"Source Sans 3", "Source Sans Pro", "Segoe UI", sans-serif'),
        showlegend=legend,
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, font=dict(color=p.ink)),
        hoverlabel=dict(bgcolor=p.surface, font_color=p.ink, bordercolor=p.grid),
    )
    # automargin makes room for long axis labels.
    fig.update_xaxes(gridcolor=p.grid, zerolinecolor=p.grid, tickfont=dict(color=p.muted),
                     title_font=dict(color=p.muted, size=12), automargin=True)
    fig.update_yaxes(gridcolor=p.grid, zerolinecolor=p.grid, tickfont=dict(color=p.ink),
                     automargin=True)
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", theme=None, config=PLOT_CONFIG)


def model_chart(summary: pd.DataFrame, best: str, random_pr_auc: float) -> go.Figure:
    """PR-AUC per model, best model highlighted, value written at each bar."""
    p = palette()
    fig = go.Figure(go.Bar(
        x=summary["mean"], y=[short_name(m) for m in summary.index], orientation="h",
        width=0.55, marker=dict(color=[p.blue if m == best else p.neutral
                                       for m in summary.index], cornerradius=4),
        text=[f"{v:.3f}" for v in summary["mean"]], textposition="outside",
        textfont=dict(color=p.ink), cliponaxis=False,
        customdata=np.column_stack([[MODEL_NOTES.get(m, "") for m in summary.index],
                                    summary["std"]]),
        hovertemplate="<b>%{y}</b><br>%{customdata[0]}<br>PR-AUC %{x:.3f} "
                      "± %{customdata[1]:.3f}<extra></extra>",
    ))
    fig.add_vline(x=random_pr_auc, line=dict(color=p.muted, dash="dot", width=1))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(title="Test PR-AUC, mean over 3 seeds",
                     range=[0, summary["mean"].max() * 1.18])
    return style(fig, 60 + 46 * len(summary))


def recall_heatmap(table: pd.DataFrame) -> go.Figure:
    p = palette()
    n = len(p.scale) - 1
    fig = go.Figure(go.Heatmap(
        z=table.values, x=list(table.columns), y=list(table.index),
        colorscale=[[i / n, c] for i, c in enumerate(p.scale)],
        zmin=0, zmax=1, xgap=3, ygap=3, showscale=False,
        hovertemplate="<b>%{y}</b><br>%{x}: %{z:.0%} caught<extra></extra>",
    ))
    for i, row in enumerate(table.values):
        for j, v in enumerate(row):
            color = p.strong_text if v >= p.strong_from else p.ink
            fig.add_annotation(x=table.columns[j], y=table.index[i], text=f"{v:.2f}",
                               showarrow=False, font=dict(color=color, size=12))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(side="top", showgrid=False, tickfont=dict(color=p.ink))
    return style(fig, 70 + 40 * len(table))


def contribution_chart(rows: pd.DataFrame) -> go.Figure:
    """SHAP contributions: blue pushes towards laundering, grey away from it."""
    p = palette()
    labels = [f"{name}: <b>{value}</b>" for name, value in zip(rows["name"], rows["shown"])]
    fig = go.Figure(go.Bar(
        x=rows["contribution"], y=labels, orientation="h", width=0.55,
        marker=dict(color=[p.blue if v >= 0 else p.neutral for v in rows["contribution"]],
                    cornerradius=4),
        text=[f"{v:+.2f}" for v in rows["contribution"]], textposition="outside",
        cliponaxis=False, textfont=dict(color=p.ink),
        hovertemplate="%{y}<br>%{x:+.3f} log-odds<extra></extra>",
    ))
    fig.add_vline(x=0, line=dict(color=p.muted, width=1))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    # Room beyond each bar end for its value label.
    pad = rows["contribution"].abs().max() * 0.3
    low, high = min(0, rows["contribution"].min()), max(0, rows["contribution"].max())
    fig.update_xaxes(title="Push towards laundering (log-odds)",
                     range=[low - (pad if low < 0 else 0.05), high + pad])
    return style(fig, 60 + 50 * len(rows))


def account_roles(tx: pd.DataFrame) -> dict:
    """'sends' only, 'receives' only, or 'both' (a middleman), per account."""
    senders, receivers = set(tx["src"]), set(tx["dst"])
    return {a: "both" if a in senders and a in receivers else
            "sends" if a in senders else "receives"
            for a in senders | receivers}


def ring_layout(graph: nx.Graph) -> dict:
    """Node positions that keep paths readable. Kamada-Kawai needs scipy."""
    if len(graph) <= 2:
        return nx.spring_layout(graph, seed=7)
    return nx.kamada_kawai_layout(graph)


def ring_figure(tx: pd.DataFrame) -> go.Figure:
    """Accounts coloured by role, flagged payments as arrows."""
    p = palette()
    labels = account_labels(tx)
    graph = nx.Graph()
    graph.add_edges_from(zip(tx["src"], tx["dst"]))
    pos = ring_layout(graph)

    fig = go.Figure()
    tx = tx.assign(pair=[tuple(sorted(pair)) for pair in zip(tx["src"], tx["dst"])])
    tx["slot"] = tx.groupby("pair").cumcount()
    tx["slots"] = tx.groupby("pair")["slot"].transform("size")
    hx, hy, htext = [], [], []
    for t in tx.itertuples():
        (x0, y0), (x1, y1) = pos[t.src], pos[t.dst]
        fig.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x",
                           ayref="y", showarrow=True, arrowhead=2, arrowsize=1.1,
                           arrowwidth=1.6, arrowcolor=p.muted, opacity=0.8,
                           standoff=15, startstandoff=15)
        f = 0.5 if t.slots == 1 else 0.35 + 0.3 * t.slot / (t.slots - 1)
        hx.append(x0 + f * (x1 - x0))
        hy.append(y0 + f * (y1 - y0))
        htext.append(f"<b>{money(t.amount_paid, t.payment_currency)}</b> · {t.payment_format}"
                     f"<br>{t.timestamp:%d %b %H:%M}<br>{labels[t.src]} → {labels[t.dst]}")
    fig.add_trace(go.Scatter(
        x=hx, y=hy, mode="markers", hovertext=htext, hoverinfo="text", showlegend=False,
        marker=dict(size=7, color=p.muted, line=dict(color=p.surface, width=1)),
    ))

    roles = account_roles(tx)
    sent, received = tx.groupby("src").size(), tx.groupby("dst").size()
    show_text = len(graph) <= 16
    for role, name, color in (("sends", "Sends only", p.blue),
                              ("receives", "Receives only", p.orange),
                              ("both", "Sends and receives", p.aqua)):
        nodes = [n for n in graph.nodes if roles[n] == role]
        if not nodes:
            continue
        fig.add_trace(go.Scatter(
            x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], name=name,
            mode="markers+text" if show_text else "markers",
            text=[labels[n].split(" ")[0][-5:] for n in nodes] if show_text else None,
            textposition="top center", textfont=dict(color=p.muted, size=11),
            marker=dict(size=[16 + 3 * min(sent.get(n, 0) + received.get(n, 0), 6)
                              for n in nodes],
                        color=color, line=dict(color=p.surface, width=2)),
            hoverinfo="text",
            hovertext=[f"<b>{labels[n]}</b><br>sent {sent.get(n, 0)}, received "
                       f"{received.get(n, 0)} flagged payments" for n in nodes],
        ))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x")
    return style(fig, 470, legend=True)


# ---------- page parts ----------

def model_table(runs: pd.DataFrame, names: dict) -> pd.DataFrame:
    rows = []
    for model in [m for m in names if m in set(runs["model"])]:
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


def stat(column, label: str, value: str, note: str, help_text: str | None = None) -> None:
    with column.container(border=True):
        st.metric(label, value, help=help_text)
        st.caption(note)


def go_to(page: str, label: str, icon: str) -> None:
    pages = st.session_state.get("pages")
    if pages and st.button(label, icon=icon, type="primary"):
        st.switch_page(pages[page])


# ---------- pages ----------

def overview() -> None:
    meta = load_meta()
    names = meta["names"]
    runs = load_csv("runs.csv")
    ring_results = load_csv("ring_results.csv")
    best = meta["best_model"]
    random_pr_auc = meta["test_laundering"] / meta["test_transactions"]

    st.markdown(":blue-badge[:material/hub: Graph machine learning] "
                ":gray-badge[PyTorch Geometric] :gray-badge[XGBoost] "
                ":gray-badge[Synthetic IBM AML data]")
    st.title("Finding money-laundering rings in 5 million bank transactions")
    st.markdown(
        "Launderers split money across many accounts, so each payment can look normal on its "
        "own. FraudGraphX scores every transaction using the network around it, then groups "
        "the alerts into **rings**: connected groups of accounts an investigator can review "
        "as one case."
    )
    buttons = st.columns([1.2, 1.2, 5], vertical_alignment="center")
    with buttons[0]:
        go_to("rings", "Explore the rings", ":material/hub:")
    buttons[1].link_button("Source code", REPO, icon=":material/code:")

    best_runs = runs[runs["model"] == best]
    plain = runs.loc[runs["model"] == "xgboost", "test_pr_auc"].mean()
    graph = runs.loc[runs["model"] == "xgboost_graph", "test_pr_auc"].mean()
    rings = ring_results[ring_results["model"] == best]
    c = st.columns(4)
    stat(c[0], "Best test PR-AUC", f"{best_runs['test_pr_auc'].mean():.2f}",
         f"Random guessing: {random_pr_auc:.3f}",
         "Area under the precision-recall curve on the test days, mean over 3 seeds.")
    stat(c[1], "Gain from graph features", f"{graph / plain:.0f}×",
         f"XGBoost PR-AUC {plain:.2f} → {graph:.2f}")
    stat(c[2], "Laundering among ring alerts",
         f"{rings['ring_transaction_precision'].mean():.0%}",
         f"{rings['outside_ring_precision'].mean():.0%} for alerts outside rings")
    stat(c[3], "Top 20 rings that are real",
         f"{rings['top_20_rings_mostly_laundering'].mean():.0%}",
         "Mostly laundering, in every seed")

    st.subheader("Which model finds laundering best?")
    with st.container(border=True):
        st.caption("Test days (8 to 10 September). PR-AUC rewards ranking the rare laundering "
                   "payments above the rest; the dotted line is random guessing.")
        summary = runs.groupby("model")["test_pr_auc"].agg(["mean", "std"]).fillna(0)
        summary = summary.loc[[m for m in names if m in summary.index]]
        chart, notes = st.columns([3, 2], gap="large")
        with chart:
            show(model_chart(summary, best, random_pr_auc))
        with notes:
            st.markdown(
                f"**The network is the signal.** Adding each account's recent activity makes "
                f"XGBoost {graph / plain:.0f}× better.\n\n"
                "**GINe learns it from raw transactions**, with no hand-made features, and "
                "has the best precision of the single models.\n\n"
                "**The two make different mistakes**, so blending them gives the best model."
            )
        with st.expander("All metrics (mean ± standard deviation over seeds)"):
            st.dataframe(model_table(runs, names), hide_index=True, width="stretch")

    st.subheader("Which laundering patterns are caught?")
    with st.container(border=True):
        st.caption("Share of each pattern's laundering payments that are flagged. "
                   "'No pattern' is laundering outside any labelled pattern.")
        show(recall_heatmap(recall_table(runs, names)))

    with st.expander("Ring detection, all models", icon=":material/group_work:"):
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
            "in_rings": st.column_config.NumberColumn("Laundering in rings", format="percent"),
            "outside": st.column_config.NumberColumn("Laundering outside rings",
                                                     format="percent"),
            "top20": st.column_config.NumberColumn("Top 20 mostly laundering",
                                                   format="percent"),
            "covered": st.column_config.NumberColumn("Attempts half in rings",
                                                     format="percent"),
        })
        st.caption("Test days, mean over 3 seeds.")


def rings_page() -> None:
    meta = load_meta()
    rings = load_csv("rings.csv")
    tx = load_parquet("ring_transactions.parquet")
    rings["start"] = pd.to_datetime(rings["start"])
    rings["end"] = pd.to_datetime(rings["end"])

    st.title("Laundering rings")
    st.markdown(f"{len(rings)} rings found by the **{short_name(meta['best_model'])}** in the "
                "two test days, ranked by total score. Select one to see how its money moves.")

    left, right = st.columns([1, 2], gap="medium")
    with left, st.container(border=True):
        lo, hi = int(rings["accounts"].min()), int(rings["accounts"].max())
        accounts = st.slider("Accounts in ring", lo, max(hi, lo + 1), (lo, max(hi, lo + 1)))
        formats = sorted(tx["payment_format"].unique())
        chosen = st.multiselect("Uses payment format", formats, placeholder="Any format")
        search = st.text_input("Find an account or bank", placeholder="e.g. 8000E1590",
                               icon=":material/search:")

        keep = rings["accounts"].between(*accounts)
        if chosen:
            keep &= rings["ring"].isin(tx.loc[tx["payment_format"].isin(chosen), "ring"])
        if search:
            text = (tx["from_bank"] + " " + tx["from_account"] + " " + tx["to_bank"] + " "
                    + tx["to_account"])
            keep &= rings["ring"].isin(
                tx.loc[text.str.contains(search, case=False, regex=False), "ring"])
        shown = rings[keep].reset_index(drop=True)
        st.caption(f"{len(shown)} of {len(rings)} rings · select a row")
        event = st.dataframe(
            pd.DataFrame({
                "Rank": shown["ring"] + 1,
                "Accounts": shown["accounts"],
                "Payments": shown["transactions"],
                "Hours": ((shown["end"] - shown["start"]).dt.total_seconds() / 3600).round(),
            }),
            hide_index=True, width="stretch", height=430, on_select="rerun",
            selection_mode="single-row", key="ring_table",
            column_config={"Hours": st.column_config.NumberColumn("Active (h)", format="%d")},
        )

    if shown.empty:
        right.info("No ring matches these filters.", icon=":material/filter_alt_off:")
        return
    selected = [r for r in (event.selection.rows if event is not None else [])
                if r < len(shown)]
    info = shown.iloc[selected[0] if selected else 0]
    ring_id = int(info["ring"])
    members = tx[tx["ring"] == ring_id].sort_values("timestamp")

    with right, st.container(border=True):
        st.subheader(f"Ring #{ring_id + 1}")
        c = st.columns(4)
        c[0].metric("Accounts", int(info["accounts"]))
        c[1].metric("Flagged payments", int(info["transactions"]))
        hours = (info["end"] - info["start"]).total_seconds() / 3600
        c[2].metric("Active for", f"{hours:.0f} h")
        c[3].metric("Formats", ", ".join(sorted(members["payment_format"].unique())))
        network, payments, truth = st.tabs([":material/hub: Network",
                                            ":material/receipt_long: Payments",
                                            ":material/fact_check: Evaluation"])
        with network:
            show(ring_figure(members))
            st.caption("Each circle is an account (bigger means more flagged payments); "
                       "arrows are flagged payments. Hover for details.")
        with payments:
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
        with truth:
            st.caption("Labels from the simulator. A real investigator would not have them; "
                       "they are shown only to check the model.")
            patterns = members["pattern"].dropna().value_counts() if "pattern" in members \
                else pd.Series(dtype=int)
            c = st.columns(3)
            c[0].metric("Payments that are laundering",
                        f"{members['is_laundering'].mean():.0%}")
            c[1].metric("Labelled attempts",
                        int(members.loc[members["attempt_id"] >= 0, "attempt_id"].nunique()))
            c[2].metric("Patterns", ", ".join(p.title() for p in patterns.index) or "None")


def explain_page() -> None:
    st.title("Why was it flagged?")
    st.markdown("For each payment in a ring: the features that pushed XGBoost's score up, and "
                "the earlier payments GINe relied on most.")
    features = load_parquet("explain_features.parquet")
    neighbours = load_parquet("explain_neighbours.parquet")
    if features is None and neighbours is None:
        st.info("Explanations are not generated yet.", icon=":material/info:")
        return
    tx = load_parquet("ring_transactions.parquet")
    rows = set()
    for df in (features, neighbours):
        if df is not None:
            rows |= set(df["row"])
    options = tx[tx["row"].isin(rows)].sort_values(["ring", "timestamp"])
    if options.empty:
        st.info("No ring payment has an explanation in this bundle.", icon=":material/info:")
        return

    with st.container(border=True):
        c = st.columns([1, 3])
        ring_id = c[0].selectbox("Ring", sorted(options["ring"].unique()),
                                 format_func=lambda r: f"Ring #{r + 1}")
        in_ring = options[options["ring"] == ring_id]
        labels = account_labels(in_ring)
        choices = {
            t.row: f"{t.timestamp:%d %b %H:%M} · {money(t.amount_paid, t.payment_currency)}"
                   f" · {labels[t.src].split(' ')[0]} → {labels[t.dst].split(' ')[0]}"
            for t in in_ring.itertuples()
        }
        row = c[1].selectbox("Payment", list(choices), format_func=choices.get)
    t = options.set_index("row").loc[row]

    c = st.columns(4)
    stat(c[0], "Amount", f"{t['amount_paid']:,.0f}", t["payment_currency"])
    stat(c[1], "Format", t["payment_format"], f"{t['timestamp']:%d %b %Y, %H:%M}")
    for column, side, title in ((c[2], "src", "From"), (c[3], "dst", "To")):
        account, bank = labels[t[side]].split(" ", 1)
        stat(column, title, account, bank.strip("()").capitalize())

    with st.container(border=True):
        st.subheader("What pushed the score up")
        st.caption("XGBoost · SHAP contributions of the five most important features. "
                   "Blue pushes towards laundering, grey away from it.")
        f = features[features["row"] == row].sort_values("rank") if features is not None \
            else pd.DataFrame()
        if f.empty:
            st.write("No feature explanation for this payment.")
        else:
            described = [describe_feature(n, v) for n, v in zip(f["feature"], f["value"])]
            show(contribution_chart(f.assign(name=[d[0] for d in described],
                                             shown=[d[1] for d in described])))
    with st.container(border=True):
        st.subheader("Earlier payments that mattered")
        st.caption("GINe · each earlier payment was removed in turn; impact is how much the "
                   "score dropped without it.")
        n = neighbours[neighbours["row"] == row].sort_values("rank") \
            if neighbours is not None else pd.DataFrame()
        if n.empty:
            st.write("No neighbour explanation for this payment.")
        else:
            st.dataframe(pd.DataFrame({
                "Impact": n["importance"],
                "When": n["timestamp"],
                "Amount": [money(a, cur) for a, cur in zip(n["amount_paid"],
                                                            n["payment_currency"])],
                "Format": n["payment_format"],
            }), hide_index=True, width="stretch", column_config={
                "Impact": st.column_config.ProgressColumn(
                    format="%.2f", min_value=0.0,
                    max_value=float(max(n["importance"].max(), 1e-6))),
                "When": st.column_config.DatetimeColumn(format="DD MMM HH:mm"),
            })

    with st.expander("Evaluation: was it really laundering?", icon=":material/fact_check:"):
        st.caption("Simulator labels, not available to an investigator.")
        c = st.columns(2)
        c[0].metric("This payment", "Laundering" if t["is_laundering"] else "Not laundering")
        if not n.empty:
            c[1].metric("Earlier payments above that are laundering",
                        f"{int(n['is_laundering'].sum())} of {len(n)}")


def method_page() -> None:
    meta = load_meta()
    st.title("How it works")
    st.markdown("The pipeline, and the choices that keep the results honest.")
    weight = meta.get("ensemble_weight")
    steps = [
        (":material/calendar_month:", "Split by time",
         "Train on 1 to 6 September, tune on 6 to 8, test on 8 to 10. The simulator's last "
         "days are almost all laundering (59%, against 0.1% before), so they are removed: "
         "they would make the test far too easy."),
        (":material/history:", "Past-only graph features",
         "For each payment, what both accounts did in the previous 24 and 72 hours: payments, "
         "amounts, new partners. Only earlier payments are used, so nothing leaks from the "
         "future."),
        (":material/hub:", "Graph neural networks",
         "GraphSAGE and GINe look at each payment's recent neighbourhood, two hops deep. A "
         "custom GPU sampler only ever sees payments made before the one being scored."),
        (":material/join:", "Blend",
         "XGBoost + graph features and GINe make different mistakes, so their scores are "
         "combined" + (f" ({weight:.0%} XGBoost, chosen on validation data)." if weight
                       else ", with a weight chosen on validation data.")),
        (":material/group_work:", "Rings",
         "Flagged payments that connect 3 or more accounts form a ring: one case for an "
         "investigator, ranked by total score."),
        (":material/manage_search:", "Explanations",
         "SHAP values show which features drove XGBoost; removing earlier payments one at a "
         "time shows which ones GINe relied on."),
    ]
    for start in range(0, len(steps), 2):
        columns = st.columns(2, gap="medium")
        for column, (i, (icon, title, text)) in zip(columns, enumerate(steps[start:start + 2],
                                                                        start)):
            with column, st.container(border=True, height="stretch"):
                st.markdown(f":blue-badge[Step {i + 1}] **{icon} {title}**")
                st.markdown(text)

    st.subheader("Limits")
    with st.container(border=True):
        st.markdown(
            "- **The data is synthetic** (IBM's AML simulator), because real bank data is "
            "private.\n"
            "- **The model leans on a shortcut:** 85% of laundering uses ACH payments, and "
            "payment format is the top reason for almost every flagged ring payment.\n"
            "- **Only 10 days of data**, so nothing is known about long-term behaviour.\n"
            "- **Laundering outside any pattern is almost never caught**: with no network "
            "around it, there is little to find."
        )
    st.link_button("Full write-up on GitHub", REPO, icon=":material/code:")


CSS = """
<style>
.block-container {max-width: 1200px; padding-top: 3.2rem;}
[data-testid="stMetricValue"] {font-weight: 700;}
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
    st.divider()
    st.caption("FraudGraphX · synthetic data from IBM's AML transaction simulator (HI-Small) · "
               f"[source code]({REPO})")


if __name__ == "__main__":
    main()
