import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from vae.utils import history_to_df


def plot_history(history: dict, title: str | None = None):
    """Plot train/val curves for each loss component in history, one panel per component."""
    df = history_to_df(history)

    g = sns.relplot(
        data=df, x="epoch", y="value", hue="split", col="component",
        kind="line", linewidth=2, height=3.5, aspect=1.2,
        facet_kws={"sharey": False},
    )
    g.set_titles("{col_name}")
    g.set_axis_labels("Epoch", "Loss")
    if title:
        g.figure.suptitle(title, y=1.03)
    plt.show()
    return g


def _late_ylim(df: pd.DataFrame, ylim_from: int) -> tuple[float, float]:
    """Return y-limits covering all values from epoch ylim_from on (with 5% padding)."""
    late = df.loc[df["epoch"] >= ylim_from, "value"]
    pad = 0.05 * (late.max() - late.min())
    return late.min() - pad, late.max() + pad


def plot_convergence(
    histories: pd.DataFrame,
    run: str,
    component: str = "loss",
    ylim_from: int = 2,
    title: str | None = None
):
    """
    Plot train/val curves of one loss component for one run: mean over seeds with min–max band.
    The y-axis is scaled to epochs >= ylim_from; mean values of earlier epochs that fall above it are written at the top.
    """
    df = histories[(histories["run"] == run) & (histories["component"] == component)]

    ylim = _late_ylim(df, ylim_from)

    fig, ax = plt.subplots(figsize=(3.3, 2.2))
    sns.lineplot(
        data=df, x="epoch", y="value", hue="split", errorbar=("pi", 100), # pi 100 = min–max over seeds
        linewidth=1.5, ax=ax
    )
    ax.set(ylim=ylim, xlabel="Epoch", ylabel=component.capitalize(), title=title or run)
    ax.legend(title=None, frameon=False, loc="center right")
    sns.despine(fig=fig)

    # Mean values cut off by the y-limit
    early = df[df["epoch"] < ylim_from].groupby(["epoch", "split"])["value"].mean().unstack()
    lines = [
        f"Epoch {epoch}: " + ", ".join(f"{split} {value:.0f}" for split, value in row.items() if value > ylim[1])
        for epoch, row in early.iterrows() if (row > ylim[1]).any()
    ]
    if lines:
        ax.text(0.98, 0.98, "\n".join(lines), transform=ax.transAxes, ha="right", va="top", fontsize="small")

    plt.show()
    return fig
