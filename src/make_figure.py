from __future__ import annotations

import math

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter

import figure_components as base


POSITIVE_LABELS = {
    "Zhengzhou": (-3, 8),
    "Hangzhou": (-12, -14),
    "Nanjing": (-12, -26),
    "Qingdao": (-12, -38),
    "Jinan": (-12, -50),
}

NEGATIVE_LABELS = {
    "Dingxi": (-14, 12),
    "Zhaotong": (-14, 28),
    "Nanping": (18, 24),
    "Bijie": (18, 8),
    "Qujing": (18, -16),
}


# PDF uses the standard Helvetica family so Illustrator imports text as text
# rather than subset CID glyph runs. All displayed strings avoid mathtext.
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "pdf.use14corefonts": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "pdf.compression": 0,
        "axes.unicode_minus": False,
        "axes.linewidth": 0.6,
        "legend.frameon": False,
    }
)


def draw_area_legend_editable(ax: plt.Axes, cities: pd.DataFrame) -> None:
    max_demand = float(cities["raw_jobs"].max())
    values = [5_000, 50_000, 250_000]
    marker_sizes = [
        3.2 + 7.0 * math.sqrt((value / max_demand) ** base.AREA_EXPONENT)
        for value in values
    ]
    handles = [
        mpl.lines.Line2D(
            [0],
            [0],
            marker="s",
            linestyle="",
            markerfacecolor="#FBFCFC",
            markeredgecolor="#8A9BA5",
            markeredgewidth=0.45,
            markersize=size,
            label=f"{value / 1_000:.0f}k",
        )
        for value, size in zip(values, marker_sizes)
    ]
    ax.legend(
        handles=handles,
        title="Tile area scales with D^0.60",
        loc="lower left",
        bbox_to_anchor=(0.17, 0.01),
        ncol=3,
        fontsize=8,
        title_fontsize=8,
        borderpad=0.2,
        columnspacing=0.65,
        handletextpad=0.3,
    )


def add_top_city_labels_editable(
    ax: plt.Axes,
    cities: pd.DataFrame,
    count: int = 35,
) -> None:
    selected = cities.nlargest(count, "raw_jobs").copy()
    required = cities.loc[cities["city_en"].eq("Urumqi")]
    selected = (
        pd.concat([selected, required], ignore_index=True)
        .drop_duplicates(subset="city_cn", keep="first")
    )
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    x_span = x_max - x_min
    y_span = y_max - y_min
    centre_x = (x_min + x_max) / 2
    centre_y = (y_min + y_max) / 2
    placed: list[tuple[float, float, float, float]] = []
    annotations: list[plt.Annotation] = []

    for _, city in selected.iterrows():
        x = float(city["plot_x"])
        y = float(city["plot_y"])
        label = str(city["city_en"])
        side_x = 1 if x >= centre_x else -1
        side_y = 1 if y >= centre_y else -1
        directions = [
            (side_x, side_y),
            (side_x, 0),
            (0, side_y),
            (side_x, -side_y),
            (-side_x, side_y),
            (-side_x, 0),
            (0, -side_y),
            (-side_x, -side_y),
        ]
        radii = [0.030, 0.045, 0.062, 0.082, 0.105, 0.135, 0.165]
        label_width = max(0.044, min(0.155, 0.0096 * len(label))) * x_span
        label_height = 0.027 * y_span
        best = None
        best_score = float("inf")
        for radius in radii:
            for dx_sign, dy_sign in directions:
                tx = x + dx_sign * radius * x_span
                ty = y + dy_sign * radius * y_span
                align = "left" if dx_sign >= 0 else "right"
                left = tx if align == "left" else tx - label_width
                right = tx + label_width if align == "left" else tx
                bottom = ty - label_height / 2
                top = ty + label_height / 2
                if left < x_min or right > x_max or bottom < y_min or top > y_max:
                    continue
                overlap = 0.0
                for old_left, old_right, old_bottom, old_top in placed:
                    overlap_x = max(0.0, min(right, old_right) - max(left, old_left))
                    overlap_y = max(0.0, min(top, old_top) - max(bottom, old_bottom))
                    overlap += overlap_x * overlap_y
                score = overlap / max(label_width * label_height, 1e-12) + radius * 0.02
                if score < best_score:
                    best_score = score
                    best = (tx, ty, align, left, right, bottom, top)
                if overlap == 0:
                    break
            if best_score < 0.01:
                break
        if best is None:
            continue
        tx, ty, align, left, right, bottom, top = best
        placed.append((left, right, bottom, top))
        annotation = ax.annotate(
            label,
            xy=(x, y),
            xytext=(tx, ty),
            textcoords="data",
            ha=align,
            va="center",
            fontsize=8,
            color="#40515A",
            bbox={
                "boxstyle": "square,pad=0.04",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.86,
            },
            arrowprops={
                "arrowstyle": "-",
                "color": "#718893",
                "linewidth": 0.48,
                "shrinkA": 0.0,
                "shrinkB": 0.0,
            },
            zorder=6,
            clip_on=False,
        )
        annotations.append(annotation)

    # Resolve overlaps in display coordinates while retaining editable text objects.
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    axis_box = ax.get_window_extent(renderer)
    anchors = np.array(
        [ax.transData.transform(annotation.get_position()) for annotation in annotations],
        dtype=float,
    )
    original = anchors.copy()
    offsets = []
    for annotation, anchor in zip(annotations, anchors):
        box = annotation.get_bbox_patch().get_window_extent(renderer)
        offsets.append(
            [box.x0 - anchor[0], box.x1 - anchor[0], box.y0 - anchor[1], box.y1 - anchor[1]]
        )
    offsets = np.asarray(offsets, dtype=float)
    offsets[:, 0] -= 3.0
    offsets[:, 1] += 3.0
    offsets[:, 2] -= 2.0
    offsets[:, 3] += 2.0

    for _ in range(500):
        shift = np.zeros_like(anchors)
        boxes = np.column_stack(
            [
                anchors[:, 0] + offsets[:, 0],
                anchors[:, 0] + offsets[:, 1],
                anchors[:, 1] + offsets[:, 2],
                anchors[:, 1] + offsets[:, 3],
            ]
        )
        collision_count = 0
        for left_index in range(len(annotations)):
            for right_index in range(left_index + 1, len(annotations)):
                overlap_x = min(boxes[left_index, 1], boxes[right_index, 1]) - max(
                    boxes[left_index, 0], boxes[right_index, 0]
                )
                overlap_y = min(boxes[left_index, 3], boxes[right_index, 3]) - max(
                    boxes[left_index, 2], boxes[right_index, 2]
                )
                if overlap_x <= 1.0 or overlap_y <= 1.0:
                    continue
                collision_count += 1
                centre_left = np.array(
                    [
                        (boxes[left_index, 0] + boxes[left_index, 1]) / 2,
                        (boxes[left_index, 2] + boxes[left_index, 3]) / 2,
                    ]
                )
                centre_right = np.array(
                    [
                        (boxes[right_index, 0] + boxes[right_index, 1]) / 2,
                        (boxes[right_index, 2] + boxes[right_index, 3]) / 2,
                    ]
                )
                if overlap_x < overlap_y:
                    direction = 1.0 if centre_right[0] >= centre_left[0] else -1.0
                    amount = (overlap_x + 2.0) * 0.52
                    shift[left_index, 0] -= direction * amount
                    shift[right_index, 0] += direction * amount
                else:
                    direction = 1.0 if centre_right[1] >= centre_left[1] else -1.0
                    amount = (overlap_y + 2.0) * 0.52
                    shift[left_index, 1] -= direction * amount
                    shift[right_index, 1] += direction * amount
        shift += (original - anchors) * 0.003
        anchors += shift * 0.46
        anchors[:, 0] = np.clip(
            anchors[:, 0],
            axis_box.x0 + 3.0 - offsets[:, 0],
            axis_box.x1 - 3.0 - offsets[:, 1],
        )
        anchors[:, 1] = np.clip(
            anchors[:, 1],
            axis_box.y0 + 3.0 - offsets[:, 2],
            axis_box.y1 - 3.0 - offsets[:, 3],
        )
        if collision_count == 0:
            break

    inverse = ax.transData.inverted()
    for annotation, anchor in zip(annotations, anchors):
        annotation.set_position(inverse.transform(anchor))


def draw_network_key_editable(ax: plt.Axes, max_demand: float) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    values = [100_000, 500_000, 900_000]
    handles = [
        mpl.lines.Line2D(
            [0], [0], color="#3F6472", linewidth=0.55, alpha=0.48,
            label="Weaker"
        ),
        mpl.lines.Line2D(
            [0], [0], color="#3F6472", linewidth=4.60, alpha=0.92,
            label="Stronger"
        ),
    ]
    for value in values:
        marker_area = 36 + 165 * math.sqrt(value / max(max_demand, 1))
        handles.append(
            mpl.lines.Line2D(
                [0], [0], marker="o", linestyle="",
                markerfacecolor="#7B7B7B", markeredgecolor="white",
                markeredgewidth=0.5, markersize=math.sqrt(marker_area),
                label=f"{value / 1_000_000:.1f}m",
            )
        )
    ax.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.0, 0.0, 1.0, 1.0),
        mode="expand",
        ncol=5,
        fontsize=8,
        borderaxespad=0,
        columnspacing=0.20,
        handlelength=0.85,
        handletextpad=0.22,
    )


def draw_skill_terrain_editable(
    fig: plt.Figure,
    ax: plt.Axes,
    key_ax: plt.Axes,
    clusters: pd.DataFrame,
    edges: pd.DataFrame,
) -> None:
    x, y = base.rescaled_network_positions(clusters)
    plot_clusters = clusters.copy()
    plot_clusters["plot_x"] = x
    plot_clusters["plot_y"] = y
    wage = plot_clusters["median_monthly_salary"].to_numpy(float)
    finite = np.isfinite(wage)
    contour = None
    if finite.sum() >= 4:
        triangulation = mtri.Triangulation(x[finite], y[finite])
        levels = np.linspace(
            np.nanpercentile(wage, 10),
            np.nanpercentile(wage, 90),
            8,
        )
        contour = ax.tricontourf(
            triangulation,
            wage[finite],
            levels=levels,
            cmap="Greys",
            alpha=0.26,
            zorder=0,
        )

    lookup = plot_clusters.set_index("cluster_id")
    edge_limit = edges["weight"].quantile(0.70) if not edges.empty else np.inf
    visible_edges = edges.loc[edges["weight"] >= edge_limit].sort_values("weight").copy()
    edge_min = float(visible_edges["weight"].min()) if not visible_edges.empty else 0.0
    edge_max = float(visible_edges["weight"].max()) if not visible_edges.empty else 1.0
    edge_span = max(edge_max - edge_min, 1e-12)
    for _, edge in visible_edges.iterrows():
        source = lookup.loc[int(edge["source"])]
        target = lookup.loc[int(edge["target"])]
        strength = (float(edge["weight"]) - edge_min) / edge_span
        ax.plot(
            [source["plot_x"], target["plot_x"]],
            [source["plot_y"], target["plot_y"]],
            color="#3F6472",
            linewidth=0.48 + 4.12 * strength**1.10,
            alpha=0.34 + 0.58 * strength,
            zorder=1,
        )
    demand = plot_clusters["raw_demand"].to_numpy(float)
    sizes = 36 + 165 * np.sqrt(demand / max(demand.max(), 1))
    colors = [
        base.FAMILY_COLORS[int(value) % 7]
        for value in plot_clusters["family_id"]
    ]
    ax.scatter(
        x,
        y,
        s=sizes,
        c=colors,
        edgecolors="white",
        linewidths=0.65,
        zorder=3,
        clip_on=False,
    )
    for index, cluster_id in enumerate(plot_clusters["cluster_id"].astype(int)):
        ax.text(
            x[index],
            y[index],
            str(cluster_id + 1),
            ha="center",
            va="center",
            fontsize=8,
            fontweight="bold",
            color="white",
            zorder=4,
        )
    ax.set_xlim(-1.04, 1.04)
    ax.set_ylim(-1.04, 1.04)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("")

    if contour is not None:
        cax = ax.inset_axes([0.945, 0.30, 0.020, 0.32])
        colorbar = fig.colorbar(contour, cax=cax, orientation="vertical")
        wage_ticks = [
            value
            for value in (7_000, 8_000, 9_000, 10_000)
            if contour.levels[0] <= value <= contour.levels[-1]
        ]
        if len(wage_ticks) >= 2:
            colorbar.set_ticks(wage_ticks)
            colorbar.set_ticklabels([f"{value / 1_000:.0f}k" for value in wage_ticks])
        colorbar.ax.tick_params(labelsize=8, width=0.4, length=1.8, pad=1)
        colorbar.ax.yaxis.set_ticks_position("right")
        colorbar.ax.yaxis.set_label_position("left")
        colorbar.set_label("Median wage", fontsize=8, labelpad=2)
    draw_network_key_editable(key_ax, float(demand.max()))


def draw_vector_residual_key(ax: plt.Axes) -> None:
    key = ax.inset_axes([0.06, 0.10, 0.27, 0.030])
    bins = 64
    for index in range(bins):
        left = index / bins
        key.add_patch(
            Rectangle(
                (left, 0),
                1 / bins + 1e-6,
                1,
                facecolor=base.RESIDUAL_CMAP((index + 0.5) / bins),
                edgecolor="none",
                linewidth=0,
            )
        )
    key.set_xlim(0, 1)
    key.set_ylim(0, 1)
    key.set_yticks([])
    key.set_xticks([0, 0.5, 1])
    key.set_xticklabels(["-", "0", "+"])
    key.tick_params(axis="x", labelsize=8, width=0.35, length=1.5, pad=1)
    key.set_title("Residual", fontsize=8, pad=1)
    for spine in key.spines.values():
        spine.set_linewidth(0.35)
        spine.set_color("#333333")


def add_selected_residual_labels_editable(
    ax: plt.Axes,
    data: pd.DataFrame,
    residuals: pd.Series,
) -> None:
    """Annotate the fixed city set used in the final artwork."""
    labelled = data[["city_en", "population_10k", "raw_jobs"]].copy()
    labelled["residual"] = residuals.to_numpy(float)
    expected = set(POSITIVE_LABELS) | set(NEGATIVE_LABELS)
    missing = expected.difference(labelled["city_en"])
    if missing:
        raise RuntimeError(f"Labelled cities are missing from the 282-city sample: {sorted(missing)}")

    positive = labelled[labelled["city_en"].isin(POSITIVE_LABELS)].copy()
    negative = labelled[labelled["city_en"].isin(NEGATIVE_LABELS)].copy()
    styles = [
        (positive, POSITIVE_LABELS, "#9E3F32"),
        (negative, NEGATIVE_LABELS, "#245A78"),
    ]
    for subset, offsets, colour in styles:
        x = subset["population_10k"].to_numpy(float) * 10_000
        y = subset["raw_jobs"].to_numpy(float)
        ax.scatter(
            x,
            y,
            s=21,
            facecolors="none",
            edgecolors=colour,
            linewidths=0.55,
            zorder=5,
        )
        for row in subset.itertuples(index=False):
            dx, dy = offsets[row.city_en]
            horizontal = "left" if dx >= 0 else "right"
            ax.annotate(
                row.city_en,
                xy=(float(row.population_10k) * 10_000, float(row.raw_jobs)),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=horizontal,
                va="center",
                fontsize=8,
                color=colour,
                annotation_clip=False,
                bbox={
                    "boxstyle": "square,pad=0.06",
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.80,
                },
                arrowprops={
                    "arrowstyle": "-",
                    "color": colour,
                    "linewidth": 0.42,
                    "alpha": 0.88,
                    "shrinkA": 0.0,
                    "shrinkB": 0.0,
                },
                zorder=6,
            )


def compact_log_tick(value: float, position: int) -> str:
    if value >= 1_000_000:
        scaled = value / 1_000_000
        return f"{scaled:g}m"
    if value >= 1_000:
        scaled = value / 1_000
        return f"{scaled:g}k"
    return f"{value:g}"


def draw_population_scaling_editable(
    ax: plt.Axes,
    cities: pd.DataFrame,
) -> None:
    data = cities.loc[
        (cities["population_10k"] > 0)
        & (cities["raw_jobs"] >= 100)
    ].copy()
    population = data["population_10k"].to_numpy(float) * 10_000
    demand = data["raw_jobs"].to_numpy(float)
    design = sm.add_constant(np.log(data["population_10k"]))
    model = sm.OLS(np.log(data["raw_jobs"]), design).fit(cov_type="HC3")
    local_residual = np.log(data["raw_jobs"]) - model.predict(design)
    residual_limit = max(1.0, float(np.nanpercentile(np.abs(local_residual), 95)))
    norm = TwoSlopeNorm(vmin=-residual_limit, vcenter=0, vmax=residual_limit)

    ax.scatter(
        population,
        demand,
        c=base.RESIDUAL_CMAP(norm(local_residual)),
        s=14,
        alpha=0.84,
        edgecolors="white",
        linewidths=0.3,
        zorder=2,
    )
    grid_population = np.geomspace(
        data["population_10k"].min(),
        data["population_10k"].max(),
        180,
    )
    prediction = model.get_prediction(
        sm.add_constant(np.log(grid_population))
    ).summary_frame()
    ax.plot(
        grid_population * 10_000,
        np.exp(prediction["mean"]),
        color="#1E1E1E",
        linewidth=1.0,
        zorder=3,
        label="OLS fit (95% CI)",
    )
    ax.fill_between(
        grid_population * 10_000,
        np.exp(prediction["mean_ci_lower"]),
        np.exp(prediction["mean_ci_upper"]),
        color="#777777",
        alpha=0.16,
        linewidth=0,
        zorder=1,
    )
    ax.text(
        0.02,
        0.98,
        f"Exponent = {model.params.iloc[1]:.2f}\n"
        f"R2 = {model.rsquared:.2f}; n = {len(data)}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8,
    )
    ax.legend(loc="lower right", fontsize=8, handlelength=1.6)
    draw_vector_residual_key(ax)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(compact_log_tick))
    ax.yaxis.set_major_formatter(FuncFormatter(compact_log_tick))
    ax.set_xlabel("Population", fontsize=9)
    ax.set_ylabel("Skilled-labour demand", fontsize=9, labelpad=1)
    ax.set_title(
        "Superlinear labour demand",
        fontsize=10,
        loc="left",
        pad=5,
        fontweight="bold",
    )
    ax.tick_params(axis="both", labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    add_selected_residual_labels_editable(ax, data, local_residual)


def add_family_legend_editable(fig: plt.Figure) -> None:
    handles = [
        mpl.lines.Line2D(
            [0],
            [0],
            marker="s",
            linestyle="",
            markerfacecolor=color,
            markeredgecolor="none",
            markersize=5.5,
            label=label,
        )
        for color, label in zip(base.FAMILY_COLORS, base.FAMILY_LABELS)
    ]
    fig.legend(
        handles=handles,
        title="Skill family (tile pixels and node colour)",
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.50, 0.003),
        columnspacing=0.75,
        handletextpad=0.30,
        fontsize=8,
        title_fontsize=8,
    )


def main() -> None:
    required = [
        base.INPUT_DIR / "city_metrics_city100_raw.csv",
        base.INPUT_DIR / "skill_clusters_city100_raw.csv",
        base.INPUT_DIR / "cluster_edges_city100_raw.csv",
    ]
    missing = [path for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing analysis files: {missing}")

    cities = pd.read_csv(required[0])
    clusters = pd.read_csv(required[1])
    edges = pd.read_csv(required[2])
    cities = base.packed_demand_layout(cities)

    # Override only the two base helpers called internally by draw_city_cartogram.
    base.add_top_city_labels = add_top_city_labels_editable
    base.draw_area_legend = draw_area_legend_editable

    fig = plt.figure(
        figsize=(base.WIDTH_MM / 25.4, base.HEIGHT_MM / 25.4),
        facecolor="white",
    )
    outer = fig.add_gridspec(
        2,
        2,
        width_ratios=[1.82, 1.0],
        height_ratios=[1.08, 0.92],
        left=0.022,
        right=0.988,
        top=0.960,
        bottom=0.112,
        wspace=0.10,
        hspace=0.18,
    )
    ax_map = fig.add_subplot(outer[:, 0])
    b_grid = outer[0, 1].subgridspec(
        2,
        1,
        height_ratios=[0.87, 0.13],
        hspace=0.01,
    )
    ax_skill = fig.add_subplot(b_grid[0, 0])
    ax_bkey = fig.add_subplot(b_grid[1, 0])
    ax_scale = fig.add_subplot(outer[1, 1])
    ax_scale.set_box_aspect(1.0)
    ax_scale.set_anchor("E")

    base.draw_city_cartogram(ax_map, cities)
    draw_skill_terrain_editable(fig, ax_skill, ax_bkey, clusters, edges)
    draw_population_scaling_editable(ax_scale, cities)
    ax_map.set_title("")
    ax_skill.set_title("")

    panel_y = 0.965
    fig.text(
        0.003, panel_y, "a", fontsize=11, fontweight="bold",
        ha="left", va="top",
    )
    fig.text(
        0.021, panel_y, "Demand-resized city skill cartogram",
        fontsize=10, fontweight="bold", ha="left", va="top",
    )
    b_x = ax_skill.get_position().x0
    fig.text(
        b_x - 0.018, panel_y, "b", fontsize=11, fontweight="bold",
        ha="left", va="top",
    )
    fig.text(
        b_x, panel_y, "Skill clusters form a wage terrain",
        fontsize=10, fontweight="bold", ha="left", va="top",
    )
    ax_scale.text(
        -0.035,
        1.03,
        "c",
        transform=ax_scale.transAxes,
        fontsize=11,
        fontweight="bold",
        ha="right",
        va="bottom",
    )
    add_family_legend_editable(fig)

    base.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = (
        base.OUTPUT_DIR
        / "urban_opportunity_2025_282_cities_editable"
    )
    png = stem.with_suffix(".png")
    pdf = stem.with_suffix(".pdf")
    fig.savefig(png, dpi=600, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    plt.close(fig)
    print(png)
    print(pdf)


if __name__ == "__main__":
    main()