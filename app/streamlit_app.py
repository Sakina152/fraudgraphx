"""FraudGraphX dashboard: model results, laundering rings and explanations.

Reads only the small bundle in app/data/ (built by `python -m app.export`).
Set FRAUDGRAPHX_APP_DATA to read a bundle from somewhere else.

Run from the repo root: streamlit run app/streamlit_app.py
"""

import json
import os
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA_DIR = Path(os.environ.get("FRAUDGRAPHX_APP_DATA", Path(__file__).resolve().parent / "data"))
BLUE = "#2a78d6"
GREY = "#9aa3ad"
INK = "#3b4652"
METRICS = {"pr_auc": "PR-AUC", "f1": "F1", "precision": "Precision", "recall": "Recall"}
REPO = "https://github.com/Sakina152/fraudgraphx"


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


# ---------- helpers ----------

def mean_std(values: pd.Series) -> str:
    if len(values) == 1:
        return f"{values.iloc[0]:.3f}"
    return f"{values.mean():.3f} ± {values.std():.3f}"


def model_table(runs: pd.DataFrame, names: dict) -> pd.DataFrame:
    order = [m for m in names if m in set(runs["model"])]
    rows = []
    for model in order:
        group = runs[runs["model"] == model]
        row = {"Model": names[model], "Runs": len(group)}
        row.update({label: mean_std(group[f"test_{m}"]) for m, label in METRICS.items()})
        rows.append(row)
    return pd.DataFrame(rows)


def recall_table(runs: pd.DataFrame, names: dict) -> pd.DataFrame:
    columns = [c for c in runs if c.startswith("recall_")]
    patterns = sorted(c for c in columns if c != "recall_NONE")
    patterns += ["recall_NONE"] if "recall_NONE" in columns else []
    table = runs.groupby("model")[patterns].mean()
    table = table.loc[[m for m in names if m in table.index]]
    table.index = [names[m] for m in table.index]
    table.columns = [c.removeprefix("recall_").title().replace("None", "No pattern")
                     for c in patterns]
    return table.round(2)


def account_labels(tx: pd.DataFrame) -> dict:
    labels = {}
    for side, bank, account in (("src", "from_bank", "from_account"),
                                ("dst", "to_bank", "to_account")):
        for key, b, a in tx[[side, bank, account]].itertuples(index=False):
            labels[key] = f"bank {b} · {a}"
    return labels


def money(amount: float, currency: str) -> str:
    return f"{amount:,.2f} {currency}"


def style(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white",
        paper_bgcolor="white", font=dict(color=INK, size=13), showlegend=False,
        hoverlabel=dict(bgcolor="white", font_color=INK),
    )
    fig.update_xaxes(gridcolor="#e6e9ed", zerolinecolor="#c4cad1")
    fig.update_yaxes(gridcolor="#e6e9ed", zerolinecolor="#c4cad1")
    return fig


def bar_chart(labels, values, error=None, x_title="", hover=None, colors=None,
              height=None) -> go.Figure:
    """Thin horizontal bars, first item on top."""
    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h", marker_color=colors or BLUE, width=0.5,
        error_x=None if error is None else dict(type="data", array=error, color=INK,
                                                thickness=1, width=4),
        hovertext=hover, hoverinfo="text" if hover is not None else "x+y",
    ))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(title=x_title)
    return style(fig, height or 60 + 34 * len(labels))


def ring_figure(tx: pd.DataFrame) -> go.Figure:
    """Accounts as nodes, flagged transactions as arrows with a hover point each."""
    labels = account_labels(tx)
    graph = nx.Graph()
    graph.add_edges_from(zip(tx["src"], tx["dst"]))
    pos = nx.spring_layout(graph, seed=0, k=1.5 / np.sqrt(max(len(graph), 1)))

    fig = go.Figure()
    # Spread parallel transactions between the same accounts along the edge.
    tx = tx.assign(pair=[tuple(sorted(p)) for p in zip(tx["src"], tx["dst"])])
    tx["slot"] = tx.groupby("pair").cumcount()
    tx["slots"] = tx.groupby("pair")["slot"].transform("size")
    hx, hy, htext = [], [], []
    for t in tx.itertuples():
        (x0, y0), (x1, y1) = pos[t.src], pos[t.dst]
        fig.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x",
                           ayref="y", showarrow=True, arrowhead=2, arrowsize=1.2,
                           arrowwidth=1.5, arrowcolor=GREY, standoff=10, startstandoff=10)
        f = 0.5 if t.slots == 1 else 0.3 + 0.4 * t.slot / (t.slots - 1)
        hx.append(x0 + f * (x1 - x0))
        hy.append(y0 + f * (y1 - y0))
        htext.append(
            f"<b>{money(t.amount_paid, t.payment_currency)}</b><br>{t.payment_format}"
            f"<br>{t.timestamp:%Y-%m-%d %H:%M}<br>score {t.score:.4f}"
            f"<br>{labels[t.src]} → {labels[t.dst]}"
        )
    fig.add_trace(go.Scatter(x=hx, y=hy, mode="markers", hovertext=htext, hoverinfo="text",
                             marker=dict(size=9, color=BLUE, line=dict(color="white", width=2))))

    sent = tx.groupby("src").size()
    received = tx.groupby("dst").size()
    nodes = list(graph.nodes)
    fig.add_trace(go.Scatter(
        x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers",
        marker=dict(size=18, color="white", line=dict(color=INK, width=2)),
        hoverinfo="text",
        hovertext=[f"<b>{labels[n]}</b><br>sent {sent.get(n, 0)}, received "
                   f"{received.get(n, 0)} flagged transactions" for n in nodes],
    ))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x")
    return style(fig, 520)


def transaction_label(t) -> str:
    return (f"Ring {t.ring} · {t.timestamp:%Y-%m-%d %H:%M} · "
            f"{money(t.amount_paid, t.payment_currency)} · {t.payment_format} · row {t.row}")


# ---------- pages ----------

def overview(meta: dict) -> None:
    names = meta["names"]
    runs = load_csv("runs.csv")
    rings = load_csv("ring_results.csv")
    best = meta["best_model"]
    random_pr_auc = meta["test_laundering"] / meta["test_transactions"]

    st.markdown(
        "Money laundering hides in structure: money is split, passed along chains and "
        "gathered again across many accounts, so each transaction can look normal on its "
        "own. This project scores every transaction in the IBM AML **HI-Small** dataset "
        "(5.08 million synthetic transactions, about 0.1% laundering) with gradient "
        "boosting, graph neural networks and a blend of both, then groups the flagged "
        "transactions into **rings**: connected groups of accounts an investigator can "
        "review as one case."
    )

    best_runs = runs[runs["model"] == best]
    best_rings = rings[rings["model"] == best]
    seed_rings = best_rings[best_rings["seed"] == meta["best_seed"]]
    c = st.columns(4)
    c[0].metric("Test PR-AUC, best model", f"{best_runs['test_pr_auc'].mean():.3f}",
                help=f"{names[best]}, mean over {len(best_runs)} seeds.")
    c[0].caption(f"Random guessing scores {random_pr_auc:.4f}")
    c[1].metric("Flagged transactions in rings that are laundering",
                f"{best_rings['ring_transaction_precision'].mean():.0%}",
                help="Mean over seeds, test days.")
    c[1].caption(f"Outside rings: {best_rings['outside_ring_precision'].mean():.0%}")
    c[2].metric("Top 20 rings that are mostly laundering",
                f"{best_rings['top_20_rings_mostly_laundering'].mean():.0%}")
    c[2].caption("Rings ranked by total score")
    if len(seed_rings):
        c[3].metric("Rings found in the 2 test days", int(seed_rings["rings"].iloc[0]))
        c[3].caption(f"from {int(seed_rings['flagged_transactions'].iloc[0]):,} "
                     f"flagged of {meta['test_transactions']:,} transactions")

    st.subheader("Model comparison")
    st.caption("Test set (8 to 10 September 2022). Thresholds chosen on validation. "
               "Mean ± standard deviation over seeds.")
    table = model_table(runs, names)
    left, right = st.columns([3, 2])
    left.dataframe(table, hide_index=True, width="stretch")
    summary = runs.groupby("model")["test_pr_auc"].agg(["mean", "std"]).fillna(0)
    summary = summary.loc[[m for m in names if m in summary.index]]
    right.plotly_chart(bar_chart(
        [names[m] for m in summary.index], summary["mean"], error=summary["std"],
        x_title="Test PR-AUC (mean, bar = ± 1 std)",
        hover=[f"{names[m]}: {r['mean']:.3f} ± {r['std']:.3f}"
               for m, r in summary.iterrows()],
    ), width="stretch")

    st.subheader("Recall by laundering pattern")
    st.caption("Share of each pattern's laundering transactions that are flagged, test set. "
               "'No pattern' is laundering outside a labelled pattern.")
    st.dataframe(recall_table(runs, names), width="stretch")

    st.subheader("Ring detection by model")
    st.caption("Test set, mean over seeds.")
    ring_table = rings.groupby("model").agg(
        seeds=("seed", "size"),
        rings=("rings", "mean"),
        largest_ring_accounts=("largest_ring_accounts", "mean"),
        ring_precision=("ring_transaction_precision", "mean"),
        outside_ring_precision=("outside_ring_precision", "mean"),
        top_20_mostly_laundering=("top_20_rings_mostly_laundering", "mean"),
        attempts_half_covered=("attempts_half_covered", "mean"),
    )
    ring_table = ring_table.loc[[m for m in names if m in ring_table.index]]
    ring_table.index = [names[m] for m in ring_table.index]
    st.dataframe(ring_table, width="stretch", column_config={
        "seeds": "Seeds",
        "rings": st.column_config.NumberColumn("Rings", format="%.0f"),
        "largest_ring_accounts": st.column_config.NumberColumn("Largest ring (accounts)",
                                                               format="%.0f"),
        "ring_precision": st.column_config.NumberColumn("Laundering share in rings",
                                                        format="%.2f"),
        "outside_ring_precision": st.column_config.NumberColumn(
            "Laundering share outside rings", format="%.2f"),
        "top_20_mostly_laundering": st.column_config.NumberColumn(
            "Top 20 rings mostly laundering", format="%.2f"),
        "attempts_half_covered": st.column_config.NumberColumn(
            "Attempts at least half in rings", format="%.2f"),
    })

    st.subheader("How it works")
    weight = meta.get("ensemble_weight")
    blend = (f" (seed {meta['best_seed']}: {weight:.0%} XGBoost, {1 - weight:.0%} GINe)"
             if weight is not None else "")
    st.markdown(f"""
1. **Time split.** Train on 1 to 6 September, choose thresholds on 6 to 8, test on 8 to 10.
   The last hours of the simulation leak the label and are removed.
2. **Past-only graph features.** For each transaction, recent activity of both accounts,
   computed only from earlier transactions, feeds an XGBoost model.
3. **Graph neural networks.** GraphSAGE and GINe (with edge features) learn from each
   transaction's neighbourhood, with a sampler that only sees the past.
4. **Blend.** Percentile ranks of XGBoost + graph features and GINe are averaged with a
   weight chosen on validation{blend}.
5. **Rings.** Flagged transactions are linked through shared accounts; groups of 3 or
   more accounts become rings, ranked by total score.
""")


def rings_page(meta: dict) -> None:
    rings = load_csv("rings.csv")
    tx = load_parquet("ring_transactions.parquet")
    names = meta["names"]
    st.markdown(
        f"Rings found by **{names[meta['best_model']]}** (seed {meta['best_seed']}) in the "
        "test days, ranked by total score: ring 0 is the most suspicious. Scores are "
        "percentile ranks, so most are close to 1."
    )
    rings["start"] = pd.to_datetime(rings["start"])
    rings["end"] = pd.to_datetime(rings["end"])
    rings["span_hours"] = (rings["end"] - rings["start"]).dt.total_seconds() / 3600

    c = st.columns([2, 2, 3])
    lo, hi = int(rings["accounts"].min()), int(rings["accounts"].max())
    accounts = c[0].slider("Accounts in ring", lo, max(hi, lo + 1), (lo, max(hi, lo + 1)))
    formats = sorted(tx["payment_format"].unique())
    chosen = c[1].multiselect("Contains payment format", formats)
    search = c[2].text_input("Account or bank contains", placeholder="e.g. 8000E1590")

    keep = rings["accounts"].between(*accounts)
    if chosen:
        keep &= rings["ring"].isin(tx.loc[tx["payment_format"].isin(chosen), "ring"])
    if search:
        text = (tx["from_bank"] + " " + tx["from_account"] + " " + tx["to_bank"] + " "
                + tx["to_account"])
        keep &= rings["ring"].isin(tx.loc[text.str.contains(search, case=False,
                                                              regex=False), "ring"])
    shown = rings[keep]
    st.caption(f"{len(shown)} of {len(rings)} rings")
    st.dataframe(
        shown[["ring", "accounts", "transactions", "total_score", "mean_score", "start",
               "end", "span_hours"]],
        hide_index=True, width="stretch", height=280,
        column_config={
            "ring": st.column_config.NumberColumn("Ring (rank)"),
            "accounts": "Accounts",
            "transactions": "Transactions",
            "total_score": st.column_config.NumberColumn("Total score", format="%.2f"),
            "mean_score": st.column_config.NumberColumn("Mean score", format="%.4f"),
            "start": st.column_config.DatetimeColumn("First", format="YYYY-MM-DD HH:mm"),
            "end": st.column_config.DatetimeColumn("Last", format="YYYY-MM-DD HH:mm"),
            "span_hours": st.column_config.NumberColumn("Span (hours)", format="%.1f"),
        },
    )
    if shown.empty:
        st.info("No ring matches the filters.")
        return

    ring_id = st.selectbox("Ring", shown["ring"].tolist(), key="ring",
                           format_func=lambda r: f"Ring {r}")
    members = tx[tx["ring"] == ring_id].sort_values("timestamp")
    info = rings.set_index("ring").loc[ring_id]
    st.subheader(f"Ring {ring_id}")
    st.caption(f"{int(info['accounts'])} accounts, {int(info['transactions'])} flagged "
               f"transactions, {info['start']:%d %b %H:%M} to {info['end']:%d %b %H:%M}. "
               "Circles are accounts, arrows are flagged transactions; hover the blue "
               "points for details. Drag to pan, scroll to zoom.")
    st.plotly_chart(ring_figure(members), width="stretch")

    labels = account_labels(members)
    table = pd.DataFrame({
        "Time": members["timestamp"],
        "From": members["src"].map(labels),
        "To": members["dst"].map(labels),
        "Amount": members["amount_paid"],
        "Currency": members["payment_currency"],
        "Format": members["payment_format"],
        "Score": members["score"],
        "Row": members["row"],
    })
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "Time": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm"),
        "Amount": st.column_config.NumberColumn(format="%.2f"),
        "Score": st.column_config.NumberColumn(format="%.4f"),
    })

    with st.expander("Evaluation (ground truth)"):
        st.caption("Labels from the simulator. A real investigator would not have these; "
                   "they are shown only to check the model.")
        laundering = members["is_laundering"].mean()
        patterns = members["pattern"].dropna().value_counts() if "pattern" in members \
            else pd.Series(dtype=int)
        c = st.columns(2)
        c[0].metric("Transactions that are laundering", f"{laundering:.0%}")
        c[1].metric("Labelled attempts in this ring",
                    int(members.loc[members["attempt_id"] >= 0, "attempt_id"].nunique()))
        if len(patterns):
            st.write("Patterns: " + ", ".join(f"{p.title()} ({n})" for p, n in patterns.items()))
        st.dataframe(pd.DataFrame({
            "Time": members["timestamp"], "Row": members["row"],
            "Laundering": members["is_laundering"].astype(bool),
            "Attempt": members["attempt_id"].where(members["attempt_id"] >= 0),
            "Pattern": members.get("pattern"),
        }), hide_index=True, width="stretch", column_config={
            "Time": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm"),
        })


def explain_page(meta: dict) -> None:
    features = load_parquet("explain_features.parquet")
    neighbours = load_parquet("explain_neighbours.parquet")
    if features is None and neighbours is None:
        st.info("Explanations are not generated yet. They will show which features pushed "
                "XGBoost's score up or down, and which past transactions GINe relied on.")
        return
    tx = load_parquet("ring_transactions.parquet")
    rows = set()
    for df in (features, neighbours):
        if df is not None:
            rows |= set(df["row"])
    options = tx[tx["row"].isin(rows)].sort_values(["ring", "timestamp"])
    if options.empty:
        st.info("No ring transaction has an explanation in this bundle.")
        return
    labels = {t.row: transaction_label(t) for t in options.itertuples()}
    row = st.selectbox("Ring transaction", list(labels), format_func=labels.get)
    t = options.set_index("row").loc[row]
    names = account_labels(options[options["row"] == row])
    st.caption(f"{names[t['src']]} → {names[t['dst']]} · blended score {t['score']:.4f}")

    if features is not None:
        st.subheader("Top feature contributions (XGBoost + graph features)")
        f = features[features["row"] == row].sort_values("rank")
        if f.empty:
            st.write("No feature explanation for this transaction.")
        else:
            st.caption("SHAP contributions to the model's log-odds. Blue bars push towards "
                       "laundering, grey bars away from it.")
            fig = bar_chart(
                [f"{r.feature} = {r.value:,.4g}" if isinstance(r.value, (int, float, np.number))
                 else f"{r.feature} = {r.value}" for r in f.itertuples()],
                f["contribution"], x_title="Contribution (log-odds)",
                colors=[BLUE if v >= 0 else GREY for v in f["contribution"]],
                hover=[f"{r.feature}: value {r.value}, contribution {r.contribution:+.3f}"
                       for r in f.itertuples()],
            )
            st.plotly_chart(fig, width="stretch")

    if neighbours is not None:
        st.subheader("Most influential past transactions (GINe)")
        n = neighbours[neighbours["row"] == row].sort_values("rank")
        if n.empty:
            st.write("No neighbour explanation for this transaction.")
        else:
            st.caption("Earlier transactions in the sampled neighbourhood, ranked by how "
                       "much they affected GINe's score.")
            st.dataframe(pd.DataFrame({
                "Rank": n["rank"], "Importance": n["importance"], "Time": n["timestamp"],
                "From": n["src"], "To": n["dst"], "Amount": n["amount_paid"],
                "Currency": n["payment_currency"], "Format": n["payment_format"],
                "Row": n["past_row"],
            }), hide_index=True, width="stretch", column_config={
                "Importance": st.column_config.ProgressColumn(
                    format="%.3f", min_value=0.0, max_value=float(n["importance"].max()) or 1.0),
                "Time": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm"),
                "Amount": st.column_config.NumberColumn(format="%.2f"),
            })
            st.caption("'From' and 'To' are internal account ids.")
            with st.expander("Evaluation (ground truth)"):
                st.caption("Simulator labels, not available to an investigator.")
                st.dataframe(pd.DataFrame({
                    "Rank": n["rank"], "Row": n["past_row"],
                    "Laundering": n["is_laundering"].astype(bool),
                }), hide_index=True, width="stretch")
        with st.expander("Evaluation (ground truth) for this transaction"):
            st.write("Laundering" if t["is_laundering"] else "Not laundering")


# ---------- layout ----------

def main() -> None:
    st.set_page_config(page_title="FraudGraphX", layout="wide")
    meta = load_meta()
    st.title("FraudGraphX")
    st.caption("Finding money-laundering rings with graph neural networks. All data is "
               "synthetic, from IBM's AML transaction simulator (HI-Small). "
               f"[Code and write-up]({REPO})")
    tabs = st.tabs(["Overview", "Rings", "Explain a transaction"])
    with tabs[0]:
        overview(meta)
    with tabs[1]:
        rings_page(meta)
    with tabs[2]:
        explain_page(meta)


main()
