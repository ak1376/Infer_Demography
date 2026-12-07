import colorsys
import matplotlib.pyplot as plt
import math
import numpy as np


def create_color_scheme(num_params):
    """
    Create a professional, muted color scheme with softer tones.
    Uses lower saturation and adjusted brightness for less jarring colors.
    """
    main_colors = []
    color_shades = {}

    for i in range(num_params):
        # Generate main color using HSV color space
        # Use golden ratio for better color distribution
        hue = (i * 0.618033988749895) % 1.0  # golden ratio conjugate

        # Use softer saturation and value for less jarring colors
        # Main color: moderate saturation, high but not max brightness
        sat_main = 0.6  # reduced from 1.0 for softer colors
        val_main = 0.85  # slightly reduced from 1.0 for less brightness

        rgb = colorsys.hsv_to_rgb(hue, sat_main, val_main)

        # Convert RGB to hex
        main_color = "#{:02x}{:02x}{:02x}".format(
            int(rgb[0] * 255), int(rgb[1] * 255), int(rgb[2] * 255)
        )
        main_colors.append(main_color)

        # Generate shades - create lighter and darker variants
        shades = []
        for j in range(3):
            # Create more subtle shade variations
            if j == 0:
                # Main shade (same as main color)
                sat = sat_main
                val = val_main
            elif j == 1:
                # Lighter shade
                sat = sat_main * 0.5
                val = min(1.0, val_main * 1.1)
            else:
                # Darker shade
                sat = sat_main * 0.8
                val = val_main * 0.7

            shade_rgb = colorsys.hsv_to_rgb(hue, sat, val)
            shade = "#{:02x}{:02x}{:02x}".format(
                int(shade_rgb[0] * 255),
                int(shade_rgb[1] * 255),
                int(shade_rgb[2] * 255),
            )
            shades.append(shade)

        color_shades[main_color] = shades

    return color_shades, main_colors


def visualizing_results(
    linear_mdl_obj,
    analysis,
    save_loc="results",
    outlier_indices=None,
    stages=None,
    color_shades=None,
    main_colors=None,
):
    # Default to all stages if not specified
    if stages is None:
        stages = ["training", "validation", "testing"]

    params = linear_mdl_obj["param_names"]
    num_params = linear_mdl_obj["training"]["targets"].shape[1]

    rows = math.ceil(math.sqrt(num_params))
    cols = math.ceil(num_params / rows)

    # ------------------------------------------------------------------
    # Choose colors per STAGE - make it intuitive and consistent
    # ------------------------------------------------------------------
    # Define intuitive stage colors explicitly
    stage_color_map = {
        "training": "#FF6B6B",  # Red/pink for training
        "validation": "#4ECDC4",  # Teal/blue for validation
        "testing": "#45B7D1",  # Blue for testing
        "tune": "#96CEB4",  # Green for tuning
        "test": "#45B7D1",  # Same as testing
    }

    if color_shades is not None and main_colors is not None:
        # Use first len(stages) main colors, first shade for each
        stage_colors = {}
        for idx, stage in enumerate(stages):
            base_color = main_colors[idx % len(main_colors)]
            shades_for_base = color_shades.get(base_color, [base_color])
            # Take the "main" shade (index 0)
            stage_colors[stage] = shades_for_base[0]
    else:
        # Use intuitive colors based on stage names
        stage_colors = {}
        for stage in stages:
            if stage in stage_color_map:
                stage_colors[stage] = stage_color_map[stage]
            else:
                # Fallback for unknown stages
                fallback_colors = ["tab:purple", "tab:brown", "tab:olive", "tab:cyan"]
                stage_colors[stage] = fallback_colors[
                    len(stage_colors) % len(fallback_colors)
                ]

    # Debug: print color assignments
    print(f"Stage color assignments: {stage_colors}")

    plt.figure(figsize=(5 * cols, 5 * rows))

    # Loop through each parameter (dimension of the parameters)
    for i, param in enumerate(params):
        plt.subplot(rows, cols, i + 1)

        all_predictions = []
        all_targets = []

        # Loop through each stage and parameter combination
        for stage in stages:
            # Skip stages that aren't present
            if stage not in linear_mdl_obj:
                continue

            # Ensure predictions are NumPy arrays
            if not isinstance(linear_mdl_obj[stage]["predictions"], np.ndarray):
                linear_mdl_obj[stage]["predictions"] = linear_mdl_obj[stage][
                    "predictions"
                ].to_numpy()

            # Ensure targets are NumPy arrays
            if not isinstance(linear_mdl_obj[stage]["targets"], np.ndarray):
                linear_mdl_obj[stage]["targets"] = linear_mdl_obj[stage][
                    "targets"
                ].to_numpy()

            predictions = linear_mdl_obj[stage]["predictions"][:, i]
            targets = linear_mdl_obj[stage]["targets"][:, i]

            # Append current parameter's predictions and targets for axis scaling
            all_predictions.extend(predictions)
            all_targets.extend(targets)

            # Scatter plot for each stage — **color depends only on stage**
            plt.scatter(
                targets,
                predictions,
                alpha=0.5,
                color=stage_colors[stage],
                label=f"{stage.capitalize()}",
            )

        # Set equal axis limits based on global min/max for each parameter
        max_value = max(max(all_predictions), max(all_targets))
        min_value = min(min(all_predictions), min(all_targets))

        plt.xlim([min_value, max_value])
        plt.ylim([min_value, max_value])

        # Add the ideal line y = x
        plt.plot(
            [min_value, max_value],
            [min_value, max_value],
            color="black",
            linestyle="--",
            label="Ideal: Prediction = Target",
        )

        # Set equal aspect ratio
        plt.gca().set_aspect("equal", "box")

        # Labels and title
        plt.xlabel(f"True {param}")
        plt.ylabel(f"Predicted {param}")
        plt.title(f"{param}: True vs Predicted")

        plt.legend()

    plt.tight_layout()

    # Save the figure
    filename = f"{save_loc}/{analysis}"
    if outlier_indices is not None:
        filename += "_outliers_removed"
    filename += ".png"

    plt.savefig(filename, format="png", dpi=300)
    plt.show()


# ── Parametric bootstrap ────────────────────────────────────────────────────
_BOOT_FILL, _BOOT_EST, _BOOT_CI = "#8FA8C8", "#1F3A5F", "#6B7785"
_INK, _MUTED = "#1E1E1E", "#5A5A5A"


def plot_bootstrap_histograms(predictions, summary_params, out_path, model_label="XGBoost", ncol=4):
    """
    One histogram per parameter of the parametric-bootstrap predictions, with
    the real-data estimate the replicates were simulated at (theta_hat) and
    the 95% percentile interval.

    predictions     DataFrame, one row per bootstrap replicate, one column per
                    parameter (predictions.csv from summarize_calibration_bootstrap.py)
    summary_params  bootstrap_summary.json["parameters"]: per parameter a dict
                    with theta_hat, percentile_ci_95, rel_bias
    out_path        where to save the figure
    """
    params = [p for p in predictions.columns
              if isinstance(summary_params.get(p), dict) and "theta_hat" in summary_params[p]]
    if not params:
        raise ValueError("no parameter in predictions has a theta_hat in the summary")

    nrow = math.ceil(len(params) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.2 * nrow), squeeze=False)
    axes = axes.ravel()
    for ax, p in zip(axes, params):
        x, s = predictions[p].dropna(), summary_params[p]
        ax.hist(x, bins=15, color=_BOOT_FILL, edgecolor="white", linewidth=1.5)
        ax.axvline(s["theta_hat"], color=_BOOT_EST, lw=2.2)
        for q in s["percentile_ci_95"]:
            ax.axvline(q, color=_BOOT_CI, lw=1, ls="--")
        ax.set_title(f"{p}\nbias {s['rel_bias']:+.1%}", fontsize=10, color=_INK)
        ax.ticklabel_format(axis="x", style="sci", scilimits=(-3, 4))
        ax.tick_params(colors=_MUTED, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#BBBBBB")
    for ax in axes[len(params):]:
        ax.set_visible(False)
    axes[0].set_ylabel("bootstrap replicates", color=_MUTED)

    handles = [plt.Rectangle((0, 0), 1, 1, color=_BOOT_FILL),
               plt.Line2D([], [], color=_BOOT_EST, lw=2.2),
               plt.Line2D([], [], color=_BOOT_CI, lw=1, ls="--")]
    fig.legend(handles, [f"bootstrap predictions (n={len(predictions)})",
                         f"{model_label} estimate on real data",
                         "95% percentile interval"],
               loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle(f"Parametric bootstrap of the {model_label} real-data estimates", color=_INK)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path
