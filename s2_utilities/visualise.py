import numpy as np
import arviz as az
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import seaborn as sns


def plot_holes(
    x_true, y_true, sections, x_pred1=None, y_pred1=None, x_pred2=None, y_pred2=None
):
    """Plot the positions of the holes with a different colour for each section and a legend."""
    plt.figure(figsize=(10, 4), dpi=300)  # Width, height in inches

    cmap = plt.get_cmap("tab10")
    cmap = {i: cmap(i) for i in range(8)}
    colours = [cmap[int(section)] for section in sections]

    # Measured points
    plt.scatter(x_true, y_true, c=colours, marker=".", s=90)

    # Rdaial/tangential
    if (x_pred1 is not None) and (y_pred1 is not None):
        plt.scatter(x_pred1, y_pred1, color="white", marker=".", s=25, linewidths=0.75)

    # Isotropic
    if (x_pred2 is not None) and (y_pred2 is not None):
        plt.scatter(x_pred2, y_pred2, color="black", marker="x", s=40, linewidths=0.6)

    plt.xlabel("Distance (mm)", fontsize=14)
    plt.ylabel("Distance (mm)", fontsize=14)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.gca().set_aspect("equal", adjustable="box")

    # Create legend handles
    # Section handles
    section_handles = [
        mpatches.Patch(color=cmap[i], label=f"S{i}")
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
                label="Rad/Tan",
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
        fontsize=12,
    )

    plt.show()


def mcmc_summary(mcmc):
    """
    Summarize and display metrics associated with the MCMC. Includes median, confidence
    intervals, number of effective points, and the GR statistic.
    """
    # Analyse with arviz
    idata = az.from_numpyro(mcmc)
    summary_68 = az.summary(idata, hdi_prob=0.68, stat_focus="median")
    summary_95 = az.summary(idata, hdi_prob=0.95, stat_focus="median")

    # Calculate percentile difference from median
    summary_68["eti_16%"] = summary_68["eti_16%"] - summary_68["median"]
    summary_68["eti_84%"] = summary_68["eti_84%"] - summary_68["median"]
    summary_95["eti_2.5%"] = summary_95["eti_2.5%"] - summary_95["median"]
    summary_95["eti_97.5%"] = summary_95["eti_97.5%"] - summary_95["median"]

    # Concatenate statistics
    summary = pd.concat([summary_68, summary_95[["eti_2.5%", "eti_97.5%"]]], axis=1)

    # Convert from rad to deg
    n_sections = idata.posterior["x0_vals"].shape[2]
    alpha_rows = [f"alpha_vals[{i}]" for i in range(n_sections)]
    unit_cols = ["median", "eti_16%", "eti_84%", "eti_2.5%", "eti_97.5%"]
    summary.loc[alpha_rows, unit_cols] = np.degrees(summary.loc[alpha_rows, unit_cols])

    # Reorder and display
    top_params = ["r", "N", "sigma_r", "sigma_t"]
    if "sigma" in idata.posterior.data_vars:
        top_params = ["r", "N", "sigma"]

    top_rows = summary.loc[top_params]
    remaining = summary.drop(top_params)
    summary_reordered = pd.concat([top_rows, remaining])
    summary_reordered = summary_reordered[
        [
            "median",
            "eti_16%",
            "eti_84%",
            "eti_2.5%",
            "eti_97.5%",
            "ess_median",
            "r_hat",
        ]
    ].round(3)

    print(summary_reordered)


def trace_plots(mcmc):
    """Present trace plots of all of parameters in the mcmc samples."""
    idata = az.from_numpyro(mcmc)

    # Plot intrinsic parameters
    az.plot_trace(idata, var_names=["N"], compact=False)
    az.plot_trace(idata, var_names=["r"], compact=False)

    if "sigma" in idata.posterior.data_vars:
        az.plot_trace(idata, var_names=["sigma"], compact=False)
    else:
        az.plot_trace(idata, var_names=["sigma_r"], compact=False)
        az.plot_trace(idata, var_names=["sigma_t"], compact=False)

    # Plot extrinsic parameters
    n_sections = idata.posterior["x0_vals"].shape[2]
    for i in range(n_sections):
        az.plot_trace(
            idata, var_names=["x0_vals"], coords={"x0_vals_dim_0": [i]}, compact=False
        )

    for i in range(n_sections):
        az.plot_trace(
            idata, var_names=["y0_vals"], coords={"y0_vals_dim_0": [i]}, compact=False
        )

    for i in range(n_sections):
        az.plot_trace(
            idata,
            var_names=["alpha_vals"],
            coords={"alpha_vals_dim_0": [i]},
            compact=False,
        )


def plot_kde(x_samples, y_samples, x_true, y_true, ax=None, title=None, cmap="Blues"):
    """Plot a KDE along with the true x and y position on a given Axes (optional)."""
    if ax is None:
        ax = plt.gca()  # Use current Axes if none provided

    sns.kdeplot(x=x_samples, y=y_samples, fill=True, cmap=cmap, bw_adjust=0.9, ax=ax)
    ax.scatter(x_true, y_true, s=150, marker="x", color="black", label="Measured Hole")
    ax.set_xlabel("Distance (mm)", fontsize=16)
    ax.set_ylabel("Distance (mm)", fontsize=16)
    ax.tick_params(labelsize=14)
    if title:
        ax.set_title(title, fontsize=16)
    ax.set_aspect("equal", adjustable="box")
