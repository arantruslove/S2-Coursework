import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines


def plot_holes(
    x_true, y_true, sections, x_pred1=None, y_pred1=None, x_pred2=None, y_pred2=None
):
    """Plot the positions of the holes with a different colour for each section and a legend."""
    plt.figure(figsize=(12, 4), dpi=150)  # Width, height in inches

    cmap = plt.get_cmap("tab10")
    cmap = {i: cmap(i) for i in range(8)}
    colours = [cmap[int(section)] for section in sections]

    # Measured points
    plt.scatter(x_true, y_true, c=colours, marker=".", s=90)

    # Anisotropic
    if (x_pred1 is not None) and (y_pred1 is not None):
        plt.scatter(x_pred1, y_pred1, color="white", marker=".", s=25, linewidths=0.75)

    # Isotropic
    if (x_pred2 is not None) and (y_pred2 is not None):
        plt.scatter(x_pred2, y_pred2, color="black", marker="x", s=40, linewidths=0.6)

    plt.xlabel("X Coordinate", fontsize=12)
    plt.ylabel("Y Coordinate", fontsize=12)
    plt.xticks(fontsize=10)
    plt.yticks(fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.gca().set_aspect("equal", adjustable="box")

    # Create legend handles
    # Section handles
    section_handles = [
        mpatches.Patch(color=cmap[i], label=f"Section {i+1}")
        for i in sorted(np.unique(np.array(sections)))
    ]

    # Prediction handles
    pred_handles = []
    if (x_pred1 is not None) and (y_pred1 is not None):
        pred_handles.append(
            mlines.Line2D(
                [],
                [],
                color="white",
                markeredgecolor="grey",
                marker=".",
                markersize=12,
                label="Anisotropic",
            )
        )
    if (x_pred2 is not None) and (y_pred2 is not None):
        pred_handles.append(
            mlines.Line2D(
                [],
                [],
                color="black",
                marker="x",
                linestyle="None",
                markersize=5,
                label="Isotropic",
            )
        )

    # Combine all handles
    all_handles = section_handles + pred_handles

    # Add legend
    plt.legend(
        handles=all_handles,
        bbox_to_anchor=(1.03, 1.0),
        loc="upper left",
        borderaxespad=0.0,
    )

    plt.show()
