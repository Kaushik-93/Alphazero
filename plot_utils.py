import os
from typing import Dict, Sequence


def _ensure_matplotlib():
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns  # optional
        sns.set()
        return plt
    except Exception:
        try:
            import matplotlib.pyplot as plt
            return plt
        except Exception as e:
            raise RuntimeError(
                "matplotlib (and optionally seaborn) is required to plot. "
                "Install with `pip install matplotlib seaborn` or add to pyproject.toml.`"
            ) from e


def plot_training(history: Dict[str, Sequence], save_path: str | None = None, show: bool = False):
    """Plot training metrics stored in `history`.

    Expected keys in history (any subset):
      - 'iteration' (x-axis)
      - 'train_loss' (list of floats)
      - 'win_rate' (list of floats 0..1)
      - 'elo' (list of floats)

    Args:
        history: dict with metric lists.
        save_path: if provided, save figure to this path (png supported).
        show: if True, call plt.show().

    Returns:
        path where the figure was saved (or None).
    """
    plt = _ensure_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    xs = history.get("iteration")
    if xs is None:
        # default x axis: 0..n-1 from length of first metric found
        for v in ("train_loss", "win_rate", "elo"):
            if v in history:
                xs = list(range(len(history[v])))
                break
        if xs is None:
            xs = []

    # Left: training loss
    ax = axes[0]
    if "train_loss" in history:
        ax.plot(xs, history["train_loss"], marker="o", label="train_loss")
        ax.set_ylabel("Loss")
        ax.set_title("Training loss over iterations")
        ax.grid(True)
        ax.legend()
    else:
        ax.text(0.5, 0.5, "No train_loss in history", ha="center")
        ax.set_axis_off()

    # Right: win rate / elo if available
    ax2 = axes[1]
    plotted = False
    if "win_rate" in history:
        ax2.plot(xs, history["win_rate"], marker="o", color="tab:green", label="win_rate")
        ax2.set_ylabel("Win rate")
        ax2.set_ylim(0, 1)
        plotted = True
    if "elo" in history:
        ax3 = ax2.twinx()
        ax3.plot(xs, history["elo"], marker="x", color="tab:red", label="elo")
        ax3.set_ylabel("Elo")
        plotted = True
    if not plotted:
        ax2.text(0.5, 0.5, "No win_rate or elo in history", ha="center")
        ax2.set_axis_off()
    else:
        ax2.set_title("Performance metrics")
        ax2.grid(True)

    plt.tight_layout()

    saved = None
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path)
        saved = save_path

    if show:
        plt.show()

    # close to free memory when used in long-running processes
    plt.close(fig)
    return saved
