"""Publication- and dashboard-quality Matplotlib/Seaborn charts."""
import matplotlib

matplotlib.use("Agg")  # non-interactive backend: safe for scripts and Streamlit
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402


def _apply_theme(fig, axes, dark_mode: bool):
    """Style figure and axes consistently for light (report) or dark (dashboard) mode."""
    if dark_mode:
        bg = "#0f172a"
        fg = "#e2e8f0"
        muted = "#94a3b8"
        grid_color = "#1e293b"
    else:
        bg = "#ffffff"
        fg = "#0f172a"
        muted = "#475569"
        grid_color = "#e2e8f0"

    fig.patch.set_facecolor(bg)
    ax_list = axes if isinstance(axes, (list, tuple, np.ndarray)) else [axes]
    for ax in np.ravel(ax_list):
        ax.set_facecolor(bg)
        ax.tick_params(colors=muted, labelsize=9.5)
        ax.xaxis.label.set_color(fg)
        ax.yaxis.label.set_color(fg)
        ax.title.set_color(fg)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("bottom", "left"):
            ax.spines[spine].set_color(grid_color)
        ax.grid(color=grid_color, linestyle="--", linewidth=0.8, alpha=0.85)
    return bg, fg, muted


def plot_training_history(history_df, save_path=None, dark_mode: bool = False):
    """Plot training/validation accuracy and loss from a history DataFrame."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    bg, fg, _ = _apply_theme(fig, axes, dark_mode)

    epochs = history_df.index
    best_epoch = history_df["val_loss"].idxmin()

    train_color = "#38bdf8" if dark_mode else "#2563eb"
    val_color = "#fb923c" if dark_mode else "#ea580c"
    best_color = "#34d399" if dark_mode else "#059669"

    # Accuracy subplot
    axes[0].plot(epochs, history_df["accuracy"] * 100, marker="o", markersize=4.5,
                 linewidth=2.2, color=train_color, label="Training Accuracy")
    axes[0].plot(epochs, history_df["val_accuracy"] * 100, marker="s", markersize=4.5,
                 linewidth=2.2, color=val_color, label="Validation Accuracy")
    axes[0].axvline(best_epoch, color=best_color, linestyle=":", linewidth=1.5,
                    label=f"Best Epoch ({best_epoch})")
    axes[0].set_title("Accuracy Across Epochs", fontweight="bold", pad=10)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    legend0 = axes[0].legend(frameon=False, fontsize=9)
    for text in legend0.get_texts():
        text.set_color(fg)

    # Loss subplot
    axes[1].plot(epochs, history_df["loss"], marker="o", markersize=4.5,
                 linewidth=2.2, color=train_color, label="Training Loss")
    axes[1].plot(epochs, history_df["val_loss"], marker="s", markersize=4.5,
                 linewidth=2.2, color=val_color, label="Validation Loss")
    axes[1].axvline(best_epoch, color=best_color, linestyle=":", linewidth=1.5,
                    label=f"Min Val Loss (Epoch {best_epoch})")
    axes[1].set_title("Binary Crossentropy Loss", fontweight="bold", pad=10)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    legend1 = axes[1].legend(frameon=False, fontsize=9)
    for text in legend1.get_texts():
        text.set_color(fg)

    fig.tight_layout(pad=1.6)
    if save_path is not None:
        fig.savefig(save_path, dpi=160, bbox_inches="tight", facecolor=bg)
    return fig


def plot_confusion_matrix(cm, class_labels, save_path=None, dark_mode: bool = False):
    """Render confusion matrix heatmap with counts and row-normalized percentages."""
    cm = np.asarray(cm, dtype=int)
    row_sums = cm.sum(axis=1, keepdims=True)
    pct = np.divide(cm, np.maximum(row_sums, 1)) * 100.0
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({pct[i, j]:.1f}%)"

    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    bg, fg, muted = _apply_theme(fig, ax, dark_mode)
    ax.grid(False)

    cmap = sns.color_palette("Blues", as_cmap=True)
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap=cmap,
        cbar=False,
        linewidths=1.5,
        linecolor=bg,
        xticklabels=class_labels,
        yticklabels=class_labels,
        annot_kws={"size": 11, "weight": "bold"},
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontweight="bold", labelpad=8, color=fg)
    ax.set_ylabel("True Label", fontweight="bold", labelpad=8, color=fg)
    ax.set_title("Confusion Matrix (Held-Out Test Set)", fontweight="bold", pad=12, color=fg)
    ax.tick_params(colors=muted, labelsize=10)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=160, bbox_inches="tight", facecolor=bg)
    return fig


def plot_probabilities(prob_cat: float, prob_dog: float, dark_mode: bool = True):
    """Horizontal bar chart comparing Cat vs Dog prediction probabilities."""
    labels = ["Cat", "Dog"]
    values = np.array([prob_cat, prob_dog]) * 100.0
    colors = ["#06b6d4", "#f97316"]

    fig, ax = plt.subplots(figsize=(6.2, 2.35))
    _, fg, muted = _apply_theme(fig, ax, dark_mode)
    ax.grid(axis="y", visible=False)

    bars = ax.barh(labels, values, color=colors, height=0.52, edgecolor="none")
    ax.axvline(50.0, color=muted, linestyle="--", linewidth=1.1, alpha=0.75)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Class Probability (%)", fontsize=9.5)
    ax.invert_yaxis()

    for bar, value in zip(bars, values):
        ax.text(
            min(value + 1.8, 88.0),
            bar.get_y() + bar.get_height() / 2.0,
            f"{value:.2f}%",
            va="center",
            color=fg,
            fontweight="bold",
            fontsize=10.5,
        )

    fig.tight_layout()
    return fig


def plot_session_distribution(cat_count: int, dog_count: int, dark_mode: bool = True):
    """Render Dog vs Cat prediction counts for the analytics dashboard."""
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    _, fg, _ = _apply_theme(fig, ax, dark_mode)
    ax.grid(axis="x", visible=False)

    classes = ["Cat Predictions", "Dog Predictions"]
    counts = [cat_count, dog_count]
    colors = ["#06b6d4", "#f97316"]

    bars = ax.bar(classes, counts, color=colors, width=0.48)
    ax.set_ylabel("Images Classified")
    ax.set_title("Session Prediction Distribution", fontweight="bold", pad=10)
    top = max(counts) if max(counts) > 0 else 1
    ax.set_ylim(0, top * 1.25)

    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            count + top * 0.04,
            str(count),
            ha="center",
            va="bottom",
            color=fg,
            fontweight="bold",
            fontsize=11,
        )

    fig.tight_layout()
    return fig


def plot_cnn_tensor_progression(dark_mode: bool = True):
    """Visualize spatial downsampling vs feature-channel expansion across the 3 Conv blocks."""
    stages = ["Input\n(RGB)", "Conv1 + Pool1\n(Block 1)", "Conv2 + Pool2\n(Block 2)", "Conv3 + Pool3\n(Block 3)"]
    spatial = [150, 74, 36, 17]
    channels = [3, 32, 64, 128]

    fig, ax1 = plt.subplots(figsize=(8.5, 3.4))
    _, fg, muted = _apply_theme(fig, ax1, dark_mode)

    x = np.arange(len(stages))
    width = 0.34

    bars1 = ax1.bar(x - width / 2, spatial, width, color="#38bdf8", label="Spatial Width/Height (px)")
    ax1.set_ylabel("Spatial Size (px)", color="#38bdf8", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(stages, color=fg, fontsize=9.5)
    ax1.set_ylim(0, 178)

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_color("#1e293b" if dark_mode else "#e2e8f0")
    ax2.tick_params(colors=muted, labelsize=9.5)
    ax2.grid(False)

    bars2 = ax2.bar(x + width / 2, channels, width, color="#f97316", label="Feature Channels (Filters)")
    ax2.set_ylabel("Feature Channels", color="#f97316", fontweight="bold")
    ax2.set_ylim(0, 155)

    for bar, val in zip(bars1, spatial):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 4, f"{val}px",
                 ha="center", color="#38bdf8", fontweight="bold", fontsize=9)
    for bar, val in zip(bars2, channels):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 3.5, f"{val}ch",
                 ha="center", color="#f97316", fontweight="bold", fontsize=9)

    ax1.set_title("3-Layer CNN Feature Hierarchy: Spatial Compression vs Channel Expansion",
                  fontweight="bold", pad=12, color=fg)
    fig.tight_layout()
    return fig
