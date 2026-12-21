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


def plot_convergence(histories: pd.DataFrame, runs: list[str], component: str = "loss"):
    """Plot train/val curves of one loss component per run: mean over seeds with min-max band."""
    df = histories[(histories["component"] == component) & (histories["run"].isin(runs))]

    g = sns.relplot(
        data=df, x="epoch", y="value", hue="split", col="run", col_order=runs,
        kind="line", errorbar=("pi", 100), linewidth=2, height=3, aspect=1.1, # pi 100 = min-max over seeds
        facet_kws={"sharey": False}
    )
    g.set_titles("{col_name}")
    g.set_axis_labels("Epoch", component.capitalize())
    plt.show()
    return g
