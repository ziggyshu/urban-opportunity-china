from __future__ import annotations

import math
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import matplotlib.tri as mtri
import networkx as nx
import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter

from settings import (
    FIGURE_INPUT_DIR,
    NATIONAL_BOUNDARY_PATH,
    NINE_DASH_LINE_PATH,
    OUTPUT_DIR,
)


INPUT_DIR = FIGURE_INPUT_DIR
NATIONAL_SHP = NATIONAL_BOUNDARY_PATH
NINE_DASH_SHP = NINE_DASH_LINE_PATH

WIDTH_MM = 189
HEIGHT_MM = 126
AREA_EXPONENT = 0.60
AREA_FLOOR_QUANTILE = 0.10
SEED = 20260731

FAMILY_COLORS = [
    "#4E79A7",
    "#59A14F",
    "#F28E2B",
    "#B07AA1",
    "#76B7B2",
    "#EDC948",
    "#E15759",
]
FAMILY_LABELS = [
    "Local services & mobility",
    "Sales, media & trade",
    "Manufacturing & engineering",
    "Business operations",
    "Digital & design",
    "Education & health",
    "Specialised occupations",
]
RESIDUAL_CMAP = mpl.colors.LinearSegmentedColormap.from_list(
    "opportunity_residual",
    ["#2A6F9E", "#DDE8EC", "#F4E2D7", "#C4513F"],
)


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Microsoft YaHei"],
        "font.size": 6,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 6,
        "pdf.fonttype": 42,
        "axes.linewidth": 0.6,
        "legend.frameon": False,
    }
)


def largest_remainder(values: np.ndarray, total: int = 49) -> np.ndarray:
    values = np.nan_to_num(values, nan=0.0)
    if values.sum() <= 0:
        return np.zeros(len(values), dtype=int)
    raw = values / values.sum() * total
    allocated = np.floor(raw).astype(int)
    remainder = total - allocated.sum()
    if remainder > 0:
        order = np.argsort(-(raw - allocated))
        allocated[order[:remainder]] += 1
    return allocated


def packed_demand_layout(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    x_raw = result["x_geo"].to_numpy(float)
    y_raw = result["y_geo"].to_numpy(float)
    x_anchor = (x_raw - x_raw.min()) / max(x_raw.max() - x_raw.min(), 1)
    y_anchor = (y_raw - y_raw.min()) / max(y_raw.max() - y_raw.min(), 1)
    x_anchor *= 1.30

    demand = result["raw_jobs"].to_numpy(float)
    raw_area = np.power(demand, AREA_EXPONENT)
    area_floor = float(np.quantile(raw_area, AREA_FLOOR_QUANTILE))
    display_area = np.maximum(raw_area, area_floor)
    target_total_area = 0.49
    sides = np.sqrt(display_area / display_area.sum() * target_total_area)

    x = x_anchor.copy()
    y = y_anchor.copy()
    left, right = np.triu_indices(len(result), 1)
    for iteration in range(5000):
        dx = x[right] - x[left]
        dy = y[right] - y[left]
        clearance = (sides[left] + sides[right]) * 0.52 + 0.0007
        overlap_x = clearance - np.abs(dx)
        overlap_y = clearance - np.abs(dy)
        collision = (overlap_x > 0) & (overlap_y > 0)
        if not collision.any():
            break
        li = left[collision]
        ri = right[collision]
        ox = overlap_x[collision]
        oy = overlap_y[collision]
        ddx = dx[collision]
        ddy = dy[collision]
        delta_x = np.zeros(len(result))
        delta_y = np.zeros(len(result))
        along_x = ox <= oy
        sx = np.where(ddx >= 0, 1.0, -1.0)
        sy = np.where(ddy >= 0, 1.0, -1.0)
        push_x = (ox + 3e-4) * 0.58 * sx
        push_y = (oy + 3e-4) * 0.58 * sy
        np.add.at(delta_x, li[along_x], -push_x[along_x])
        np.add.at(delta_x, ri[along_x], push_x[along_x])
        np.add.at(delta_y, li[~along_x], -push_y[~along_x])
        np.add.at(delta_y, ri[~along_x], push_y[~along_x])
        counts = np.bincount(np.concatenate([li, ri]), minlength=len(result))
        counts = np.maximum(counts, 1)
        anchor_pull = 0.00025 if iteration < 3800 else 0.0
        x += delta_x / counts + (x_anchor - x) * anchor_pull
        y += delta_y / counts + (y_anchor - y) * anchor_pull

    x -= x.min() - sides.max() / 2
    y -= y.min() - sides.max() / 2
    result["plot_x"] = x
    result["plot_y"] = y
    result["plot_side"] = sides
    result["area_floor_applied"] = raw_area < area_floor
    return result

def residual_norm(cities: pd.DataFrame) -> TwoSlopeNorm:
    limit = max(
        1.0,
        float(np.nanpercentile(np.abs(cities["residual_z"]), 95)),
    )
    return TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)


def draw_locator(ax: plt.Axes) -> None:
    inset = ax.inset_axes([0.01, 0.015, 0.145, 0.145])
    national = gpd.read_file(NATIONAL_SHP, encoding="gbk")
    nine = gpd.read_file(NINE_DASH_SHP, encoding="gbk")
    national.boundary.plot(ax=inset, color="#5D5D5D", linewidth=0.30)
    nine.plot(ax=inset, color="#2F2F2F", linewidth=0.50)
    inset.set_xlim(73, 136)
    inset.set_ylim(3, 54)
    inset.set_xticks([])
    inset.set_yticks([])
    for spine in inset.spines.values():
        spine.set_linewidth(0.35)
        spine.set_color("#808080")


def draw_area_legend(ax: plt.Axes, cities: pd.DataFrame) -> None:
    max_demand = float(cities["raw_jobs"].max())
    values = [5_000, 50_000, 250_000]
    marker_sizes = [
        3.2 + 7.0 * math.sqrt((value / max_demand) ** AREA_EXPONENT)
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
        title=r"Tile area $\propto D^{0.60}$",
        loc="lower left",
        bbox_to_anchor=(0.18, 0.01),
        ncol=3,
        fontsize=6,
        title_fontsize=6,
        borderpad=0.2,
        columnspacing=0.65,
        handletextpad=0.3,
    )

def add_top_city_labels(ax: plt.Axes, cities: pd.DataFrame, count: int = 35) -> None:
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

    for _, city in selected.iterrows():
        x = float(city["plot_x"])
        y = float(city["plot_y"])
        label = str(city["city_en"])
        side_x = 1 if x >= centre_x else -1
        side_y = 1 if y >= centre_y else -1
        directions = [
            (side_x, side_y), (side_x, 0), (0, side_y),
            (side_x, -side_y), (-side_x, side_y),
            (-side_x, 0), (0, -side_y), (-side_x, -side_y),
        ]
        radii = [0.025, 0.038, 0.052, 0.070, 0.090, 0.115]
        label_width = max(0.034, min(0.120, 0.0072 * len(label))) * x_span
        label_height = 0.020 * y_span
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
            fontsize=6,
            color="#40515A",
            arrowprops={
                "arrowstyle": "-",
                "color": "#718893",
                "linewidth": 0.48,
                "shrinkA": 2.5,
                "shrinkB": 1.0,
            },
            zorder=6,
            clip_on=False,
        )
        annotation.set_path_effects([pe.withStroke(linewidth=1.25, foreground="white")])

def draw_city_cartogram(ax: plt.Axes, cities: pd.DataFrame) -> None:
    family_columns = [f"family_{index:02d}_share" for index in range(7)]
    for _, city in cities.iterrows():
        x = float(city["plot_x"])
        y = float(city["plot_y"])
        side = float(city["plot_side"])
        ax.add_patch(
            Rectangle(
                (x - side / 2, y - side / 2),
                side,
                side,
                facecolor="#FBFCFC",
                edgecolor="#8A9BA5",
                linewidth=0.38,
                linestyle="-",
                joinstyle="miter",
                zorder=2,
            )
        )
        allocation = largest_remainder(city[family_columns].to_numpy(float), 49)
        colors: list[str] = []
        for family, count in enumerate(allocation):
            colors.extend([FAMILY_COLORS[family]] * int(count))
        cell_gap = side * 0.038
        usable = side * 0.78
        cell = (usable - 6 * cell_gap) / 7
        x0 = x - usable / 2
        y0 = y - usable / 2
        for position, color in enumerate(colors[:49]):
            row, column = divmod(position, 7)
            ax.add_patch(
                Rectangle(
                    (
                        x0 + column * (cell + cell_gap),
                        y0 + (6 - row) * (cell + cell_gap),
                    ),
                    cell,
                    cell,
                    facecolor=color,
                    edgecolor="none",
                    alpha=0.96,
                    zorder=3,
                )
            )

    left_extent = (cities["plot_x"] - cities["plot_side"] / 2).min()
    right_extent = (cities["plot_x"] + cities["plot_side"] / 2).max()
    bottom_extent = (cities["plot_y"] - cities["plot_side"] / 2).min()
    top_extent = (cities["plot_y"] + cities["plot_side"] / 2).max()
    x_pad = (right_extent - left_extent) * 0.018
    y_pad = (top_extent - bottom_extent) * 0.020
    ax.set_xlim(left_extent - x_pad, right_extent + x_pad)
    ax.set_ylim(bottom_extent - y_pad, top_extent + y_pad)
    ax.set_aspect("equal")
    ax.set_anchor("C")
    add_top_city_labels(ax, cities, count=35)
    ax.axis("off")
    ax.set_title("")
    draw_area_legend(ax, cities)
    draw_locator(ax)

def rescaled_network_positions(clusters: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    x = clusters["x"].to_numpy(float)
    y = clusters["y"].to_numpy(float)
    x = (x - (x.min() + x.max()) / 2) / max((x.max() - x.min()) / 2, 1e-9)
    y = (y - (y.min() + y.max()) / 2) / max((y.max() - y.min()) / 2, 1e-9)
    return x * 0.79, y * 0.79


def draw_network_key(ax: plt.Axes, max_demand: float) -> None:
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
        marker_area = 30 + 150 * math.sqrt(value / max(max_demand, 1))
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
        ncol=5,
        fontsize=6,
        borderaxespad=0,
        columnspacing=0.55,
        handletextpad=0.30,
    )

def draw_skill_terrain(
    fig: plt.Figure,
    ax: plt.Axes,
    key_ax: plt.Axes,
    clusters: pd.DataFrame,
    edges: pd.DataFrame,
) -> None:
    x, y = rescaled_network_positions(clusters)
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
    visible_edges = (
        edges.loc[edges["weight"] >= edge_limit]
        .sort_values("weight")
        .copy()
    )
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
    sizes = 30 + 150 * np.sqrt(demand / max(demand.max(), 1))
    colors = [FAMILY_COLORS[int(value) % 7] for value in plot_clusters["family_id"]]
    ax.scatter(
        x,
        y,
        s=sizes,
        c=colors,
        edgecolors="white",
        linewidths=0.65,
        zorder=3,
        clip_on=True,
    )
    for index, cluster_id in enumerate(plot_clusters["cluster_id"].astype(int)):
        ax.text(
            x[index],
            y[index],
            str(cluster_id + 1),
            ha="center",
            va="center",
            fontsize=6,
            fontweight="bold",
            color="white",
            zorder=4,
        )
    ax.set_xlim(-0.96, 0.96)
    ax.set_ylim(-0.96, 0.96)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("")

    if contour is not None:
        cax = ax.inset_axes([0.945, 0.30, 0.018, 0.32])
        colorbar = fig.colorbar(contour, cax=cax, orientation="vertical")
        wage_ticks = [
            value
            for value in (7_000, 8_000, 9_000, 10_000)
            if contour.levels[0] <= value <= contour.levels[-1]
        ]
        if len(wage_ticks) >= 2:
            colorbar.set_ticks(wage_ticks)
            colorbar.set_ticklabels([f"{value / 1_000:.0f}k" for value in wage_ticks])
        colorbar.ax.tick_params(labelsize=7, width=0.4, length=1.8, pad=1)
        colorbar.ax.yaxis.set_ticks_position("right")
        colorbar.ax.yaxis.set_label_position("left")
        colorbar.set_label("Median wage", fontsize=6, labelpad=2)
    draw_network_key(key_ax, float(demand.max()))

def draw_population_scaling(
    fig: plt.Figure,
    ax: plt.Axes,
    cities: pd.DataFrame,
) -> None:
    data = cities.loc[
        (cities["population_10k"] > 0) & (cities["raw_jobs"] >= 100)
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
        c=RESIDUAL_CMAP(norm(local_residual)),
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
        f"$R^2$ = {model.rsquared:.2f}; n = {len(data)}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7,
    )
    ax.legend(loc="lower right", fontsize=7, handlelength=1.6)
    residual_cax = ax.inset_axes([0.06, 0.10, 0.27, 0.022])
    colorbar = fig.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=RESIDUAL_CMAP),
        cax=residual_cax,
        orientation="horizontal",
    )
    colorbar.set_ticks([norm.vmin, 0, norm.vmax])
    colorbar.set_ticklabels(["−", "0", "+"])
    colorbar.ax.tick_params(labelsize=7, width=0.35, length=1.5, pad=1)
    colorbar.ax.set_title("Residual", fontsize=7, pad=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Population")
    ax.set_ylabel("Skilled-labour demand", fontsize=8, labelpad=1)
    ax.set_title(
        "Superlinear skilled-labour demand",
        fontsize=8,
        loc="left",
        pad=5,
        fontweight="bold",
    )
    ax.spines[["top", "right"]].set_visible(False)


def add_family_legend(fig: plt.Figure) -> None:
    handles = [
        mpl.lines.Line2D(
            [0],
            [0],
            marker="s",
            linestyle="",
            markerfacecolor=color,
            markeredgecolor="none",
            markersize=5,
            label=label,
        )
        for color, label in zip(FAMILY_COLORS, FAMILY_LABELS)
    ]
    fig.legend(
        handles=handles,
        title="Skill family (tile pixels and node colour)",
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.50, 0.003),
        columnspacing=0.9,
        handletextpad=0.35,
        fontsize=7,
        title_fontsize=7,
    )



def main() -> None:
    raise SystemExit("Run make_figure.py to generate the final figure.")


if __name__ == "__main__":
    main()
