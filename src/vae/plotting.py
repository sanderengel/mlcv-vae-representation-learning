import torch
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from collections.abc import Sequence

from vae.utils import history_to_df

FIGSIZE = (3.5, 2.5) # Fits one IEEE column
FULL_WIDTH = 7.16 # Full width of two-column IEEE page
REFERENCE_COLORS = {"ae": "C2", "vqvae": "C3"}

MODEL_LABELS = {"ae": "AE", "vae": r"$\beta$-VAE", "vqvae": "VQ-VAE"}
COMPONENT_LABELS = {"loss": "Loss", "recon": r"$\mathcal{L}_{\mathrm{recon}}$ (nats)", "kl": "KL (nats)"}

# Line style per latent feature type
FEATURE_STYLES = {
    "mu": {"label": r"$\boldsymbol{\mu}$", "color": "C0"},
    "z": {"label": r"$\mathbf{z}$", "color": "C1"},
    "mu (active)": {"label": r"$\boldsymbol{\mu}$ (active)", "color": "#6baed6", "linestyle": "--"},
    "mu (inactive)": {"label": r"$\boldsymbol{\mu}$ (inactive)", "color": "#08306b", "linestyle": ":"}
}

# Style for report figures (IEEE captions are 8 pt)
plt.rcParams.update({
    "figure.constrained_layout.use": True, # Fit label and legends inside figure size
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.titlesize": "medium",
    "axes.labelsize": "medium",
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "lines.linewidth": 1,
    "lines.markersize": 3,
    "figure.constrained_layout.h_pad": 0.01,
    "figure.constrained_layout.w_pad": 0.01,
})


def beta_label(beta: float) -> str:
    """Return the display name of a beta value."""
    return rf"$\beta = {beta:g}$"


def run_label(run: str) -> str:
    """Return the display name of a run."""
    model, _, beta = run.partition("_beta")
    return MODEL_LABELS[model] + (f", {beta_label(float(beta))}" if beta else "")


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
) -> plt.Figure:
    """
    Plot train/val curves of one loss component for one run: mean over seeds with min–max band.
    The y-axis is scaled to epochs >= ylim_from; mean values of earlier epochs that fall above it are written at the top.
    """
    df = histories[(histories["run"] == run) & (histories["component"] == component)]

    ylim = _late_ylim(df, ylim_from)

    fig, ax = plt.subplots(figsize=FIGSIZE)
    sns.lineplot(
        data=df, x="epoch", y="value", hue="split", errorbar=("pi", 100), # pi 100 = min–max over seeds
        ax=ax
    )
    ax.set(ylim=ylim, xlabel="Epoch", ylabel=COMPONENT_LABELS[component], title=title or run_label(run))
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


def plot_seeds(
    histories: pd.DataFrame,
    run: str,
    component: str,
    split: str = "val",
    highlight: Sequence[int] = (),
    ylim_from: int = 2,
    title: str | None = None
) -> plt.Figure:
    """Plot one curve per seed for one run, component and split. Highlighted seeds are colored, the rest in grey."""
    df = histories[
        (histories["run"] == run) & (histories["component"] == component) & (histories["split"] == split)
    ]
    colors = dict(zip(highlight, sns.color_palette())) # Same color per seed across figures

    fig, ax = plt.subplots(figsize=FIGSIZE)
    for seed, seed_df in df.groupby("seed"):
        if seed in colors:
            ax.plot(seed_df["epoch"], seed_df["value"], color=colors[seed], label=str(seed), zorder=3)
        else:
            ax.plot(seed_df["epoch"], seed_df["value"], color="0.75", linewidth=0.75, zorder=2)

    ax.set(
        ylim=_late_ylim(df, ylim_from), xlabel="Epoch", ylabel=COMPONENT_LABELS[component],
        title=title or f"{run_label(run)} ({split})"
    )
    if colors:
        ax.legend(frameon=False)
    sns.despine(fig=fig)
    plt.show()
    return fig


def _legend_below(ax: plt.Axes, ncol: int) -> None:
    """Replace the legend of ax with a compact one below the axes."""
    handles, labels = ax.get_legend_handles_labels()
    if ax.get_legend():
        ax.get_legend().remove()
    ax.figure.legend(
        handles, labels, frameon=False, fontsize="small", ncol=ncol, 
        handlelength=1.5, columnspacing=1, loc="outside lower center"
    )


def _reference_line(ax: plt.Axes, values: pd.Series, color: str, label: str) -> None:
    """Horizontal line at the mean of values with a min-max band."""
    ax.axhline(values.mean(), color=color, linestyle="--", label=label)
    ax.axhspan(values.min(), values.max(), color=color, alpha=0.15, linewidth=0)


def plot_vs_beta(
    df: pd.DataFrame,
    value: str,
    hue: str | None = None,
    references: Sequence[str] = ("ae", "vqvae"),
    baselines: dict[str, float] | None = None,
    ylabel: str | None = None,
    title: str | None = None
) -> plt.Figure:
    """
    Plot a per-run value vs. beta for the VAEs: mean over seeds with min-max band, one line per hue level.
    references are drawn as horizontal mean lines with min-max bands, baselines as dotted lines.
    """
    vae = df[df["model"] == "vae"]

    fig, ax = plt.subplots(figsize=FIGSIZE)
    for level, level_df in vae.groupby(hue, sort=False) if hue else [("vae", vae)]:
        style = FEATURE_STYLES.get(level, {"label": MODEL_LABELS.get(level, level)})
        sns.lineplot(
            data=level_df, x="beta", y=value, errorbar=("pi", 100), # pi 100 = min–max over seeds
            marker="o", ax=ax, **style
        )
    for model in references:
        _reference_line(ax, df.loc[df["model"] == model, value], REFERENCE_COLORS[model], MODEL_LABELS[model])
    for label, baseline in (baselines or {}).items():
        ax.axhline(baseline, color="0.4", linestyle=":", label=label)

    betas = sorted(vae["beta"].unique())
    ax.set_xscale("log", base=2)
    ax.set_xticks(betas, labels=[f"{beta:g}" for beta in betas])
    ax.set(xlabel=r"$\beta$", ylabel=ylabel or value.capitalize(), title=title)
    ax.tick_params(labelsize="small")
    _legend_below(ax, ncol=5)
    sns.despine(fig=fig)
    plt.show()
    return fig


def plot_projections(
    panels: dict[str, pd.DataFrame],
    class_names: Sequence[str],
    ncols: int = 4,
    share_axes: bool = False,
    width: float = FULL_WIDTH,
    panel_height: float = 1.8
) -> plt.Figure:
    """Scatter 2-D LDA projections colored by class with one panel per entry."""
    nrows = -(-len(panels) // ncols) # Round up
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(width, panel_height * nrows + 0.5), # Full width of two-column IEEE page
        sharex=share_axes, sharey=share_axes, squeeze=False
    )
    for ax, (title, df) in zip(axes.flat, panels.items()):
        points = ax.scatter(
            df["ld1"], df["ld2"], c=df["label"], cmap="tab10",
            vmin=0, vmax=9, s=4, alpha=0.6, linewidths=0
        )
        ax.set_title(title, fontsize="medium")
        ax.tick_params(labelsize="small")
    for ax in axes.flat[len(panels):]:
        ax.set_axis_off()

    for ax in axes[-1]:
        ax.set_xlabel("LD 1", fontsize="small")
    for ax in axes[:, 0]:
        ax.set_ylabel("LD 2", fontsize="small")
    handles, _ = points.legend_elements(num=None, alpha=1, markersize=3) # One handle per class
    fig.legend(
        handles, class_names, loc="outside lower center", ncol=5, frameon=False, fontsize="small",
        handlelength=1, columnspacing=1
    )
    sns.despine(fig=fig)
    plt.show()
    return fig


def plot_kl_per_dim(metrics: pd.DataFrame, threshold: float = 0.01) -> plt.Figure:
    """Plot the KL of each latent dimension, sorted within each run and averaged over seeds, one line per beta."""
    vae = metrics[metrics["model"] == "vae"].sort_values("beta")
    df = pd.DataFrame([
        {"beta": beta_label(beta), "rank": rank, "kl": kl}
        for beta, dims in zip(vae["beta"], vae["kl_per_dim"])
        for rank, kl in enumerate(sorted(dims, reverse=True), start=1)
    ])

    fig, ax = plt.subplots(figsize=FIGSIZE)
    sns.lineplot(
        data=df, x="rank", y="kl", hue="beta", palette="crest", errorbar=None,
        marker="o", ax=ax
    )
    ax.axhline(threshold, color="0.4", linestyle=":")
    ax.set(yscale="log", xlabel="Dimension (sorted by KL)", ylabel=r"$\mathrm{KL}_j$ (nats)")
    ax.tick_params(labelsize="small")
    _legend_below(ax, ncol=4)
    sns.despine(fig=fig)
    plt.show()
    return fig


def plot_runs(
    df: pd.DataFrame,
    x: str,
    y: str,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None
) -> plt.Figure:
    """Scatter one per-run value against another, one point per run, colored by beta."""
    df = df.sort_values("beta").assign(beta=lambda d: d["beta"].map(beta_label))

    fig, ax = plt.subplots(figsize=FIGSIZE)
    sns.scatterplot(data=df, x=x, y=y, hue="beta", palette="crest", s=20, ax=ax)
    ax.set(xlabel=xlabel or x, ylabel=ylabel or y, title=title)
    ax.tick_params(labelsize="small")
    _legend_below(ax, ncol=4)
    sns.despine(fig=fig)
    plt.show()
    return fig


def plot_rate_distortion(df: pd.DataFrame, capacity: float) -> plt.Figure:
    """
    Plot rate (bits, log scale) vs. test BCE, one point per run, with a line through the VAE means per beta.
    The AE has no rate and is drawn as a horizontal line, the VQ-VAE capacity (bits) as a vertical line.
    """
    ae, vae, vqvae = (df[df["model"] == model] for model in ("ae", "vae", "vqvae"))
    means = vae.groupby("beta")[["rate_bits", "test_recon"]].mean()
    points = {"s": 8, "alpha": 0.4, "linewidths": 0}
    vq_color = REFERENCE_COLORS["vqvae"]

    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(means["rate_bits"], means["test_recon"], color="C0", marker="o", label=MODEL_LABELS["vae"])
    ax.scatter(vae["rate_bits"], vae["test_recon"], color="C0", **points)
    ax.scatter(vqvae["rate_bits"], vqvae["test_recon"], color=vq_color, **points)
    ax.scatter([], [], color=vq_color, s=9, label="VQ-VAE") # Opaque legend marker
    ax.axvline(capacity, color=vq_color, linestyle=":", label="VQ-VAE capacity")
    _reference_line(ax, ae["test_recon"], REFERENCE_COLORS["ae"], "AE")

    for beta, row in means.iterrows():
        ax.annotate(
            beta_label(beta), (row["rate_bits"], row["test_recon"]), xytext=(3, 3),
            textcoords="offset points", rotation=45, rotation_mode="anchor", fontsize="small"
        )

    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_formatter("{x:g}")
    ax.set(xlabel="Rate (bits)", ylabel=COMPONENT_LABELS["recon"])
    ax.tick_params(labelsize="small")
    _legend_below(ax, ncol=4)
    sns.despine(fig=fig)
    plt.show()
    return fig


def plot_reconstructions(
    images: dict[str, torch.Tensor],
    class_names: Sequence[str],
    transpose: bool = False,
    width: float = FULL_WIDTH,
    cell_size: float = 0.66
) -> plt.Figure:
    """
    Plot a grid of grayscale images with one row per entry (N, 1, H, W) and one column per class,
    or the other way around if transpose is True.
    """
    grid = torch.stack(list(images.values())) # (entries, classes, 1, H, W)
    row_labels, col_labels = list(images), list(class_names)
    if transpose:
        grid = grid.swapaxes(0, 1)
        row_labels, col_labels = col_labels, row_labels

    nrows, ncols = len(row_labels), len(col_labels)
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, cell_size * nrows + 0.2), squeeze=False)
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0, hspace=0)

    for row, label, batch in zip(axes, row_labels, grid):
        for ax, image in zip(row, batch):
            ax.imshow(image[0], cmap="gray", vmin=0, vmax=1)
            ax.set(xticks=[], yticks=[])
        row[0].set_ylabel(label, rotation=0, ha="right", va="center")
    for ax, name in zip(axes[0], col_labels):
        ax.set_title(name, fontsize="small")

    sns.despine(fig=fig, left=True, bottom=True)
    plt.show()
    return fig
