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
