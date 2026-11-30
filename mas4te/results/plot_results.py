"""Plots of a grid-sim run (ASSUME + BUC), see GRID_SIM.md for the input files.

    python results/plot_results.py results/example

Writes PNG figures and a short Markdown report to <run>/plots/.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

# categorical slots in fixed order (identity follows the entity, never its rank)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9,
    "xtick.color": INK_2, "ytick.color": INK_2, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 1.4,
})


def week_label(ts) -> str:
    return pd.Timestamp(ts).strftime("week of %d %b %Y")


def load(run: Path) -> dict:
    files = {}
    for name in ("bids", "trades", "household_flows", "household_summary", "battery_schedule"):
        path = run / f"{name}.csv"
        if path.exists():
            files[name] = pd.read_csv(path, parse_dates=[c for c in ("timestamp", "product_start", "product_end")
                                                         if c in pd.read_csv(path, nrows=0).columns])
    return files


def colors_for(units) -> dict:
    return {u: SERIES[i % len(SERIES)] for i, u in enumerate(sorted(units))}


def fmt_time_axis(ax):
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d"))


# ---------------------------------------------------------------------------
def plot_bid_curves(bids: pd.DataFrame, out: Path) -> Path:
    """Aggregated supply and demand curves per week, with the clearing result."""
    weeks = sorted(bids["product_start"].unique())
    fig, axes = plt.subplots(1, len(weeks), figsize=(5.5 * len(weeks), 3.8), squeeze=False, sharey=True)
    for ax, week in zip(axes[0], weeks):
        w = bids[bids["product_start"] == week]
        demand = w[w["role"] == "buy"].sort_values("bid_price_eur_kwh", ascending=False)
        supply = w[w["role"] == "sell"].sort_values("bid_price_eur_kwh")
        for side, color, label in ((demand, SERIES[0], "buyers' bids"), (supply, SERIES[1], "sellers' asks")):
            if side.empty:
                continue
            x = side["bid_volume_kwh"].cumsum()
            ax.step([0, *x], [side["bid_price_eur_kwh"].iloc[0], *side["bid_price_eur_kwh"]],
                    where="pre", color=color, label=label, linewidth=2)
        accepted = w[(w["role"] == "buy")]["accepted_volume_kwh"].sum()
        price = w.loc[w["accepted_volume_kwh"] > 0, "accepted_price_eur_kwh"]
        if accepted > 0 and len(price):
            ax.plot(accepted, price.iloc[0], "o", markersize=8, color=INK,
                    markeredgecolor=SURFACE, markeredgewidth=2, zorder=5)
            ax.annotate(f"cleared {accepted:.0f} kWh\n@ {price.iloc[0]:.3f} EUR/kWh",
                        (accepted, price.iloc[0]), xytext=(8, -36), textcoords="offset points",
                        fontsize=8, color=INK)
        ax.set_title(week_label(week))
        ax.set_xlabel("cumulative storage volume (kWh)")
        ax.set_xlim(left=0)
        ax.ticklabel_format(axis="y", useOffset=False, style="plain")
        top = bids["bid_price_eur_kwh"].max()
        ax.set_ylim(0, top * 1.25 if top > 0 else 1)
    axes[0][0].set_ylabel("price (EUR per kWh of storage per week)")
    axes[0][0].legend(loc="lower left")
    fig.suptitle("Bidding curves and market clearing", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout()
    path = out / "01_bidding_curves.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_trades(trades: pd.DataFrame, out: Path) -> Path:
    """Rented volume per buyer -> seller pair and week."""
    agg = trades.groupby(["product_start", "buyer_unit", "seller_unit"])["volume_kwh"].sum().reset_index()
    agg["pair"] = agg["buyer_unit"] + " ← " + agg["seller_unit"]
    pivot = agg.pivot(index="product_start", columns="pair", values="volume_kwh").fillna(0)
    colors = colors_for(pivot.columns)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    n = len(pivot.columns)
    width = 0.8 / max(n, 1)
    for i, pair in enumerate(pivot.columns):
        xs = [k + (i - (n - 1) / 2) * width for k in range(len(pivot))]
        bars = ax.bar(xs, pivot[pair], width=width * 0.92, color=colors[pair], label=pair)
        ax.bar_label(bars, fmt="%.0f kWh", fontsize=8, color=INK_2, padding=2)
    ax.set_xticks(range(len(pivot)), [week_label(w) for w in pivot.index])
    ax.set_ylabel("rented storage (kWh)")
    ax.set_title("Awarded storage per buyer ← seller")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    path = out / "02_trades.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_net_grid(flows: pd.DataFrame, out: Path) -> Path:
    """Meter view per household: net grid exchange with vs without storage."""
    units = sorted(flows["unit_id"].unique())
    fig, axes = plt.subplots(len(units), 1, figsize=(11, 2.4 * len(units)), sharex=True, squeeze=False)
    for ax, unit in zip(axes[:, 0], units):
        f = flows[flows["unit_id"] == unit].sort_values("timestamp")
        role = f["role"].iloc[0]
        ax.plot(f["timestamp"], f["net_grid_without_storage_kw"], color=INK_2, linewidth=1,
                label="without storage (demand − PV)")
        ax.plot(f["timestamp"], f["net_grid_kw"], color=SERIES[0], label="with (virtual) storage")
        ax.axhline(0, color=INK_2, linewidth=0.8)
        ax.set_title(f"{unit} ({role}er)" if role == "buy" else f"{unit} (seller)", loc="left")
        ax.set_ylabel("kW (+ draw)")
        for start in f["product_start"].unique()[1:]:
            ax.axvline(start, color=INK_2, linestyle=":", linewidth=0.8)
    axes[0, 0].legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2)
    fmt_time_axis(axes[-1, 0])
    fig.suptitle("Net grid exchange at each household's meter", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout()
    path = out / "03_net_grid_per_household.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_soc(flows: pd.DataFrame, out: Path) -> Path:
    """Storage level per household, split by use case."""
    use_cases = [c for c in ("soc_home_kwh", "soc_community_kwh", "soc_wholesale_kwh", "soc_eeg_kwh")
                 if c in flows.columns]
    units = sorted(flows["unit_id"].unique())
    fig, axes = plt.subplots(len(units), 1, figsize=(11, 2.3 * len(units)), sharex=True, squeeze=False)
    for ax, unit in zip(axes[:, 0], units):
        f = flows[flows["unit_id"] == unit].sort_values("timestamp")
        stack = [f[c].fillna(0).clip(lower=0) for c in use_cases]
        ax.stackplot(f["timestamp"], stack, colors=SERIES[: len(use_cases)],
                     labels=[c[4:-4] for c in use_cases], edgecolor=SURFACE, linewidth=0.3)
        summ_vol = f["storage_soc_kwh"].max()
        ax.set_title(f"{unit} ({f['role'].iloc[0]}), peak level {summ_vol:.1f} kWh", loc="left")
        ax.set_ylabel("kWh")
        ax.set_ylim(bottom=0)
    axes[0, 0].legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=len(use_cases))
    fmt_time_axis(axes[-1, 0])
    fig.suptitle("Storage level by use case (buyers: virtual storage)", fontsize=12,
                 fontweight="bold", color=INK)
    fig.tight_layout()
    path = out / "04_storage_soc.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_battery_schedule(battery: pd.DataFrame, out: Path) -> Path:
    """Physical battery of each seller: own use + rented out, and the implied level."""
    sellers = sorted(battery["unit_id"].unique())
    fig, axes = plt.subplots(2 * len(sellers), 1, figsize=(11, 4.6 * len(sellers)), sharex=True, squeeze=False)
    for k, unit in enumerate(sellers):
        b = battery[battery["unit_id"] == unit].sort_values("timestamp")
        ax_p, ax_e = axes[2 * k, 0], axes[2 * k + 1, 0]
        ax_p.plot(b["timestamp"], b["own_use_kw"], color=SERIES[0], label="own use")
        ax_p.plot(b["timestamp"], b["rented_out_kw"], color=SERIES[1], label="rented out (tenants)")
        ax_p.plot(b["timestamp"], b["total_kw"], color=INK, linewidth=0.9, linestyle="--", label="total")
        ax_p.axhline(0, color=INK_2, linewidth=0.8)
        ax_p.set_ylabel("kW (+ charge)")
        ax_p.set_title(f"{unit}: battery power", loc="left")
        ax_p.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=3)
        # cumulated ΔSoC per week (storage_charge_kw is ΔSoC/h, so the integral is the level)
        step_h = b["timestamp"].diff().dropna().mode().iloc[0].total_seconds() / 3600
        level = b.groupby("product_start")[["own_use_kw", "rented_out_kw"]].cumsum() * step_h
        ax_e.stackplot(b["timestamp"], level["own_use_kw"].clip(lower=0), level["rented_out_kw"].clip(lower=0),
                       colors=[SERIES[0], SERIES[1]], labels=["own part", "rented part"],
                       edgecolor=SURFACE, linewidth=0.3)
        ax_e.set_ylabel("kWh")
        ax_e.set_ylim(bottom=0)
        ax_e.set_title(f"{unit}: stored energy (sum of the parts)", loc="left")
        ax_e.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2)
    fmt_time_axis(axes[-1, 0])
    fig.suptitle("Physical battery schedule of the sellers", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout()
    path = out / "05_battery_schedule.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_cashflows(summary: pd.DataFrame, out: Path) -> Path:
    """Weekly money per household: rent and the BUC cost components."""
    comps = ["rent_eur"] + [c for c in summary.columns if c.startswith("cashflow_")]
    comps = [c for c in comps if summary[c].abs().sum() > 1e-9]
    summary = summary.sort_values(["product_start", "unit_id"])
    labels = [f"{r.unit_id}\n{pd.Timestamp(r.product_start).strftime('%d %b')}" for r in summary.itertuples()]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    pos = [0.0] * len(summary)
    neg = [0.0] * len(summary)
    for i, c in enumerate(comps):
        vals = summary[c].to_numpy()
        bottoms = [p if v >= 0 else n for v, p, n in zip(vals, pos, neg)]
        ax.bar(range(len(summary)), vals, bottom=bottoms, color=SERIES[i], width=0.6,
               edgecolor=SURFACE, linewidth=1.5,
               label=c.replace("cashflow_", "").replace("_eur", "").replace("rent", "storage rent"))
        pos = [p + max(v, 0) for v, p in zip(vals, pos)]
        neg = [n + min(v, 0) for v, n in zip(vals, neg)]
    total = summary[comps].sum(axis=1).to_numpy()
    ax.plot(range(len(summary)), total, "D", color=INK, markersize=6, markeredgecolor=SURFACE, label="net")
    ax.axhline(0, color=INK_2, linewidth=0.8)
    ax.set_xticks(range(len(summary)), labels)
    ax.set_ylabel("EUR per week (+ revenue)")
    ax.set_title("Weekly cashflows per household")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    path = out / "06_cashflows.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
def main(run_dir: str) -> None:
    run = Path(run_dir)
    out = run / "plots"
    out.mkdir(parents=True, exist_ok=True)
    d = load(run)
    figures = []
    if "bids" in d and len(d["bids"]):
        figures.append(("Bidding curves and clearing", plot_bid_curves(d["bids"], out)))
    if "trades" in d and len(d["trades"]):
        figures.append(("Trades", plot_trades(d["trades"], out)))
    if "household_flows" in d:
        figures.append(("Net grid exchange per household", plot_net_grid(d["household_flows"], out)))
        figures.append(("Storage level by use case", plot_soc(d["household_flows"], out)))
    if "battery_schedule" in d:
        figures.append(("Physical battery schedule of the sellers", plot_battery_schedule(d["battery_schedule"], out)))
    if "household_summary" in d:
        figures.append(("Weekly cashflows", plot_cashflows(d["household_summary"], out)))

    s = d.get("household_summary")
    lines = [f"# Results of `{run.name}`", ""]
    if s is not None:
        lines += ["| household | role | week | awarded kWh | own storage kWh | rent EUR |", "|---|---|---|---|---|---|"]
        for r in s.sort_values(["product_start", "unit_id"]).itertuples():
            lines.append(f"| {r.unit_id} | {r.role} | {pd.Timestamp(r.product_start):%Y-%m-%d} | "
                         f"{r.awarded_kwh:.1f} | {r.own_storage_kwh:.1f} | {r.rent_eur:+.2f} |")
        lines.append("")
    for title, path in figures:
        lines += [f"## {title}", "", f"![{title}]({path.name})", ""]
    (out / "report.md").write_text("\n".join(lines))
    for _, path in figures:
        print(path)
    print(out / "report.md")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/example")
