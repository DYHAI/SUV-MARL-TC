#!/usr/bin/env python3
"""Draw the finalized PPO/IPPO actor-critic architecture for Appendix C.

The topology follows the saved training checkpoints:

* The surface controller is SB3 ``PPO("MlpPolicy")`` with
  ``net_arch=[256, 256]``.  The actor head predicts only the Gaussian mean;
  ``log_std`` is a separate learned two-element parameter.
* The subsurface controller is ``SharedPerAgentPolicy``.  One actor MLP and
  one critic MLP are reused for all four SUVs, the four actions are sampled
  independently, and the per-SUV critic values are summed for the team value.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle


DOC = Path(__file__).resolve().parents[2] / "paper"
OUT = DOC / "figures" / "FigC1_PPO_IPPO_Architecture"

INK = "#26343D"
MUTED = "#68747D"
FAINT = "#B7C0C6"
GRID = "#D5DBDF"
WHITE = "#FFFFFF"

BLUE = "#2F6F98"
BLUE_DARK = "#214F6D"
BLUE_FILL = "#E6F1F7"
BLUE_PALE = "#F3F8FB"

ORANGE = "#A86A37"
ORANGE_DARK = "#7F4E29"
ORANGE_FILL = "#F7EBDD"

GREEN = "#477969"
GREEN_FILL = "#E6F0EC"

VIOLET = "#5D5A85"
VIOLET_FILL = "#EEEFF7"


def arrow(
    ax,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = INK,
    linewidth: float = 1.05,
    rad: float = 0.0,
    linestyle: str = "-",
    mutation_scale: float = 8.5,
    zorder: float = 3,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>",
            mutation_scale=mutation_scale,
            linewidth=linewidth,
            linestyle=linestyle,
            color=color,
            shrinkA=1.5,
            shrinkB=1.5,
            zorder=zorder,
        )
    )


def polyline(
    ax,
    points: list[tuple[float, float]],
    *,
    color: str = FAINT,
    linewidth: float = 0.9,
    linestyle: str = "-",
    zorder: float = 2,
) -> None:
    xs, ys = zip(*points)
    ax.plot(
        xs,
        ys,
        color=color,
        linewidth=linewidth,
        linestyle=linestyle,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=zorder,
    )


def rounded_box(
    ax,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    facecolor: str = WHITE,
    edgecolor: str = INK,
    linewidth: float = 1.0,
    linestyle: str = "-",
    rounding: float = 0.018,
    alpha: float = 1.0,
    zorder: float = 3,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=f"round,pad=0.008,rounding_size={rounding}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        linestyle=linestyle,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def panel_title(ax, title: str) -> None:
    ax.text(
        0.005,
        0.965,
        title,
        ha="left",
        va="top",
        fontsize=11.0,
        fontweight="bold",
        color=INK,
    )


def stacked_observation(
    ax,
    x: float,
    y: float,
    *,
    width: float = 0.058,
    height: float = 0.012,
    gap: float = 0.007,
    count: int = 5,
    edgecolor: str = MUTED,
    facecolor: str = WHITE,
) -> None:
    total = count * height + (count - 1) * gap
    y0 = y - total / 2
    for index in range(count):
        ax.add_patch(
            Rectangle(
                (x, y0 + index * (height + gap)),
                width,
                height,
                facecolor=facecolor if index < 3 else GRID,
                edgecolor=edgecolor,
                linewidth=0.55,
                zorder=3,
            )
        )


def draw_layer_block(
    ax,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    title: str,
    detail: str,
    edgecolor: str,
    facecolor: str,
    title_size: float = 9.2,
    detail_size: float = 7.8,
) -> FancyBboxPatch:
    rounded_box(
        ax,
        x,
        y,
        width,
        height,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.15,
    )
    ax.text(
        x + width / 2,
        y + height * 0.67,
        title,
        ha="center",
        va="center",
        fontsize=title_size,
        fontweight="bold",
        color=edgecolor,
        zorder=4,
    )
    ax.text(
        x + width / 2,
        y + height * 0.27,
        detail,
        ha="center",
        va="center",
        fontsize=detail_size,
        color=INK,
        linespacing=1.22,
        zorder=4,
    )


def draw_ppo_update_route(
    ax,
    *,
    reward_bottom_x: float,
    route_x: float = 0.2875,
    reward_bottom_y: float = 0.530,
    route_y: float = 0.045,
    critic_bottom_y: float = 0.120,
    critic_top_y: float = 0.370,
    actor_bottom_y: float = 0.500,
) -> None:
    line_style = (0, (3.0, 2.0))
    polyline(
        ax,
        [
            (reward_bottom_x, reward_bottom_y),
            (reward_bottom_x, route_y),
            (route_x, route_y),
        ],
        color=GREEN,
        linewidth=0.95,
        linestyle=line_style,
    )
    arrow(
        ax,
        (route_x, route_y),
        (route_x, critic_bottom_y),
        color=GREEN,
        linewidth=0.95,
        linestyle=line_style,
    )
    arrow(
        ax,
        (route_x, critic_top_y),
        (route_x, actor_bottom_y),
        color=GREEN,
        linewidth=0.95,
        linestyle=line_style,
    )


def draw_surface_panel(ax) -> None:
    ax.set_xlim(0, 1.03)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel_title(ax, "(a) Centralized surface PPO for surface TC tracking")

    input_x = 0.035
    input_y = 0.4575
    stacked_observation(
        ax,
        input_x,
        input_y,
        width=0.070,
        height=0.016,
        gap=0.007,
        count=5,
    )
    ax.text(
        input_x + 0.035,
        input_y + 0.130,
        r"$\mathbf{o}^{\mathrm{s}}$",
        ha="center",
        va="center",
        fontsize=10.0,
        color=INK,
    )
    ax.text(
        input_x + 0.035,
        input_y - 0.140,
        "SUV Joint\nObservation",
        ha="center",
        va="center",
        fontsize=8.3,
        color=MUTED,
        linespacing=1.05,
    )

    draw_layer_block(
        ax,
        0.185,
        0.500,
        0.205,
        0.340,
        title=r"Joint actor $\pi_{\theta_{\mathrm{s}}}$",
        detail="2 × 256, Tanh",
        edgecolor=BLUE,
        facecolor=BLUE_FILL,
        title_size=10.0,
        detail_size=9.2,
    )
    draw_layer_block(
        ax,
        0.185,
        0.120,
        0.205,
        0.250,
        title=r"Joint critic $V_{\phi_{\mathrm{s}}}$",
        detail="2 × 256, Tanh",
        edgecolor=ORANGE,
        facecolor=ORANGE_FILL,
        title_size=10.0,
        detail_size=9.2,
    )

    input_bus = 0.150
    polyline(
        ax,
        [(0.105, input_y), (input_bus, input_y)],
        color=INK,
        linewidth=0.80,
    )
    polyline(
        ax,
        [(input_bus, 0.245), (input_bus, 0.670)],
        color=INK,
        linewidth=0.80,
    )
    arrow(ax, (input_bus, 0.670), (0.185, 0.670), color=BLUE, linewidth=1.15)
    arrow(ax, (input_bus, 0.245), (0.185, 0.245), color=ORANGE, linewidth=1.15)

    rounded_box(
        ax,
        0.450,
        0.700,
        0.115,
        0.090,
        facecolor=WHITE,
        edgecolor=BLUE,
        linewidth=0.95,
    )
    ax.text(
        0.5075,
        0.745,
        r"$\boldsymbol{\mu}_{\mathrm{s}}\in\mathbb{R}^{2}$",
        ha="center",
        va="center",
        fontsize=9.2,
        color=BLUE_DARK,
        zorder=4,
    )
    branch_x = 0.420
    polyline(
        ax,
        [(0.390, 0.670), (branch_x, 0.670), (branch_x, 0.745)],
        color=BLUE,
        linewidth=0.95,
    )
    polyline(
        ax,
        [(branch_x, 0.670), (branch_x, 0.595)],
        color=BLUE,
        linewidth=0.85,
        linestyle=(0, (3.0, 2.0)),
    )
    arrow(ax, (branch_x, 0.745), (0.450, 0.745), color=BLUE, linewidth=0.95)

    rounded_box(
        ax,
        0.450,
        0.560,
        0.115,
        0.070,
        facecolor=BLUE_PALE,
        edgecolor=BLUE,
        linewidth=0.80,
        linestyle=(0, (3.2, 2.0)),
    )
    ax.text(
        0.5075,
        0.595,
        r"$\log\boldsymbol{\sigma}_{\mathrm{s}}\in\mathbb{R}^{2}$",
        ha="center",
        va="center",
        fontsize=8.5,
        color=BLUE_DARK,
        zorder=4,
    )
    arrow(
        ax,
        (branch_x, 0.595),
        (0.450, 0.595),
        color=BLUE,
        linewidth=0.85,
        linestyle=(0, (3.0, 2.0)),
    )

    rounded_box(
        ax,
        0.625,
        0.555,
        0.150,
        0.230,
        facecolor=WHITE,
        edgecolor=GREEN,
        linewidth=1.05,
    )
    ax.text(
        0.700,
        0.730,
        r"sample $\mathbf{a}^{\mathrm{s}}$",
        ha="center",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color=GREEN,
        zorder=4,
    )
    ax.text(
        0.700,
        0.640,
        r"$\mathcal{N}(\boldsymbol{\mu}_{\mathrm{s}},"
        r"\operatorname{diag}(\boldsymbol{\sigma}_{\mathrm{s}}^{2}))$",
        ha="center",
        va="center",
        fontsize=9.2,
        color=INK,
        zorder=4,
    )
    arrow(ax, (0.565, 0.745), (0.625, 0.670), color=BLUE)
    arrow(
        ax,
        (0.565, 0.595),
        (0.625, 0.670),
        color=BLUE,
        linewidth=0.85,
        linestyle=(0, (3.0, 2.0)),
    )

    draw_layer_block(
        ax,
        0.835,
        0.530,
        0.150,
        0.280,
        title="Reward function",
        detail=r"$r_k^{\mathrm{s}}$",
        edgecolor=GREEN,
        facecolor=GREEN_FILL,
        title_size=8.9,
        detail_size=10.4,
    )
    arrow(ax, (0.775, 0.670), (0.835, 0.670), color=GREEN, linewidth=1.0)

    rounded_box(
        ax,
        0.475,
        0.2025,
        0.135,
        0.085,
        facecolor=WHITE,
        edgecolor=ORANGE,
        linewidth=0.95,
    )
    ax.text(
        0.5425,
        0.245,
        r"$V_{\mathrm{s}}\in\mathbb{R}$",
        ha="center",
        va="center",
        fontsize=10.5,
        color=ORANGE_DARK,
        zorder=4,
    )
    arrow(ax, (0.390, 0.245), (0.475, 0.245), color=ORANGE)

    draw_ppo_update_route(ax, reward_bottom_x=0.910)
    ax.text(
        0.599,
        -0.002,
        "PPO update",
        ha="center",
        va="center",
        fontsize=10.0,
        color=GREEN,
        zorder=4,
    )


def draw_ippo_panel(ax) -> None:
    ax.set_xlim(0, 1.03)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel_title(
        ax,
        "(b) Decentralized shared-parameter subsurface IPPO",
    )

    input_ys = (0.6525, 0.5225, 0.3925, 0.2625)
    obs_right = 0.130
    for index, y in enumerate(input_ys, start=1):
        stacked_observation(
            ax,
            0.035,
            y,
            width=0.047,
            height=0.011,
            gap=0.006,
            count=4,
            edgecolor=VIOLET,
        )
        ax.text(
            0.095,
            y,
            r"$\mathbf{o}_{%d}^{\mathrm{u}}$" % index,
            ha="left",
            va="center",
            fontsize=9.3,
            color=INK,
        )
    ax.text(
        0.070,
        0.155,
        "SUV Independent\nObservation",
        ha="center",
        va="center",
        fontsize=8.3,
        color=MUTED,
        linespacing=1.05,
    )

    input_bus = 0.150
    input_bus_center = (0.245 + 0.670) / 2
    polyline(
        ax,
        [(obs_right, input_bus_center), (input_bus, input_bus_center)],
        color=VIOLET,
        linewidth=0.80,
    )
    polyline(
        ax,
        [(input_bus, 0.245), (input_bus, 0.670)],
        color=VIOLET,
        linewidth=0.80,
    )

    draw_layer_block(
        ax,
        0.185,
        0.500,
        0.205,
        0.340,
        title=r"Shared actor $\pi_{\theta_{\mathrm{u}}}$",
        detail="2 × 256, Tanh",
        edgecolor=BLUE,
        facecolor=BLUE_FILL,
        title_size=10.0,
        detail_size=9.2,
    )
    draw_layer_block(
        ax,
        0.185,
        0.120,
        0.205,
        0.250,
        title=r"Shared critic $V_{\phi_{\mathrm{u}}}$",
        detail="2 × 256, Tanh",
        edgecolor=ORANGE,
        facecolor=ORANGE_FILL,
        title_size=10.0,
        detail_size=9.2,
    )
    arrow(ax, (input_bus, 0.670), (0.185, 0.670), color=BLUE, linewidth=1.15)
    arrow(ax, (input_bus, 0.245), (0.185, 0.245), color=ORANGE, linewidth=1.15)

    rounded_box(
        ax,
        0.450,
        0.700,
        0.115,
        0.090,
        facecolor=WHITE,
        edgecolor=BLUE,
        linewidth=0.95,
    )
    ax.text(
        0.5075,
        0.745,
        r"$\boldsymbol{\mu}_{\mathrm{u},i}\in\mathbb{R}^{2}$",
        ha="center",
        va="center",
        fontsize=8.5,
        color=BLUE_DARK,
        zorder=4,
    )
    branch_x = 0.420
    polyline(
        ax,
        [(0.390, 0.670), (branch_x, 0.670), (branch_x, 0.745)],
        color=BLUE,
        linewidth=0.95,
    )
    polyline(
        ax,
        [(branch_x, 0.670), (branch_x, 0.595)],
        color=BLUE,
        linewidth=0.85,
        linestyle=(0, (3.0, 2.0)),
    )
    arrow(ax, (branch_x, 0.745), (0.450, 0.745), color=BLUE, linewidth=0.95)

    rounded_box(
        ax,
        0.450,
        0.560,
        0.115,
        0.070,
        facecolor=BLUE_PALE,
        edgecolor=BLUE,
        linewidth=0.80,
        linestyle=(0, (3.2, 2.0)),
    )
    ax.text(
        0.5075,
        0.595,
        r"$\log\boldsymbol{\sigma}_{\mathrm{u}}\in\mathbb{R}^{2}$",
        ha="center",
        va="center",
        fontsize=8.2,
        color=BLUE_DARK,
        zorder=4,
    )
    arrow(
        ax,
        (branch_x, 0.595),
        (0.450, 0.595),
        color=BLUE,
        linewidth=0.85,
        linestyle=(0, (3.0, 2.0)),
    )

    rounded_box(
        ax,
        0.625,
        0.555,
        0.150,
        0.230,
        facecolor=WHITE,
        edgecolor=BLUE,
        linewidth=0.90,
    )
    ax.text(
        0.700,
        0.730,
        r"sample $\mathbf{a}_{i}^{\mathrm{u}}$",
        ha="center",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color=BLUE_DARK,
        zorder=4,
    )
    ax.text(
        0.700,
        0.640,
        r"$\mathcal{N}(\boldsymbol{\mu}_{\mathrm{u},i},"
        r"\operatorname{diag}(\boldsymbol{\sigma}_{\mathrm{u}}^{2}))$",
        ha="center",
        va="center",
        fontsize=9.2,
        color=INK,
        zorder=4,
    )
    arrow(ax, (0.565, 0.745), (0.625, 0.670), color=BLUE)
    arrow(
        ax,
        (0.565, 0.595),
        (0.625, 0.670),
        color=BLUE,
        linewidth=0.85,
        linestyle=(0, (3.0, 2.0)),
    )

    draw_layer_block(
        ax,
        0.835,
        0.530,
        0.150,
        0.280,
        title="Reward function",
        detail=r"$r_k^{\mathrm{u}}$",
        edgecolor=GREEN,
        facecolor=GREEN_FILL,
        title_size=8.9,
        detail_size=10.4,
    )
    arrow(ax, (0.775, 0.670), (0.835, 0.670), color=GREEN, linewidth=1.0)

    rounded_box(
        ax,
        0.520,
        0.120,
        0.230,
        0.250,
        facecolor=WHITE,
        edgecolor=ORANGE,
        linewidth=1.0,
    )
    ax.text(
        0.635,
        0.245,
        r"$V_{\mathrm{team}}=\sum_{i=1}^{4}V_{\phi_{\mathrm{u}}}"
        r"(\mathbf{o}_{i}^{\mathrm{u}})$",
        ha="center",
        va="center",
        fontsize=10.4,
        color=ORANGE_DARK,
        zorder=4,
    )
    arrow(ax, (0.390, 0.245), (0.520, 0.245), color=ORANGE, linewidth=1.0)

    draw_ppo_update_route(ax, reward_bottom_x=0.910)
    ax.text(
        0.599,
        -0.002,
        "PPO update",
        ha="center",
        va="center",
        fontsize=10.0,
        color=GREEN,
        zorder=4,
    )


def draw_dense_edges(
    ax,
    left: list[tuple[float, float]],
    right: list[tuple[float, float]],
    *,
    color: str,
    alpha: float = 0.20,
    linewidth: float = 0.42,
) -> None:
    for x0, y0 in left:
        for x1, y1 in right:
            polyline(
                ax,
                [(x0, y0), (x1, y1)],
                color=color,
                linewidth=linewidth,
                zorder=1,
            )


def draw_nodes(
    ax,
    positions: list[tuple[float, float]],
    *,
    edgecolor: str,
    facecolor: str = WHITE,
    radius: float = 0.014,
) -> None:
    for x, y in positions:
        ax.scatter(
            [x],
            [y],
            s=52,
            facecolors=facecolor,
            edgecolors=edgecolor,
            linewidths=0.9,
            zorder=4,
        )


def layer_label(ax, x: float, y: float, text: str) -> None:
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=9.0,
        color=MUTED,
        linespacing=1.15,
    )


def draw_mlp_panel(ax) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel_title(
        ax,
        "(c) Actor-critic MLP and Tanh activation",
    )

    xs = (0.115, 0.285, 0.455)
    actor_y = 0.630
    critic_y = 0.270

    offsets_4 = np.linspace(-0.060, 0.060, 4)
    offsets_6 = np.linspace(-0.100, 0.100, 6)
    actor_cols = [
        [(xs[0], actor_y + dy) for dy in offsets_4],
        [(xs[1], actor_y + dy) for dy in offsets_6],
        [(xs[2], actor_y + dy) for dy in offsets_6],
    ]
    critic_cols = [
        [(xs[0], critic_y + dy) for dy in offsets_4],
        [(xs[1], critic_y + dy) for dy in offsets_6],
        [(xs[2], critic_y + dy) for dy in offsets_6],
    ]

    draw_dense_edges(ax, actor_cols[0], actor_cols[1], color=BLUE, alpha=0.30)
    draw_dense_edges(ax, actor_cols[1], actor_cols[2], color=BLUE, alpha=0.30)
    draw_dense_edges(ax, critic_cols[0], critic_cols[1], color=ORANGE, alpha=0.28)
    draw_dense_edges(ax, critic_cols[1], critic_cols[2], color=ORANGE, alpha=0.28)

    for column in actor_cols:
        draw_nodes(ax, column, edgecolor=BLUE)
    for column in critic_cols:
        draw_nodes(ax, column, edgecolor=ORANGE)

    ax.text(
        0.045,
        actor_y,
        "Actor",
        ha="left",
        va="center",
        fontsize=10.2,
        fontweight="bold",
        color=BLUE_DARK,
    )
    ax.text(
        0.045,
        critic_y,
        "Critic",
        ha="left",
        va="center",
        fontsize=10.2,
        fontweight="bold",
        color=ORANGE_DARK,
    )

    layer_label(ax, xs[1], actor_y + 0.175, "256 units + Tanh")
    layer_label(ax, xs[2], actor_y + 0.175, "256 units + Tanh")
    layer_label(ax, xs[1], critic_y + 0.175, "256 units + Tanh")
    layer_label(ax, xs[2], critic_y + 0.175, "256 units + Tanh")

    mean_x = 0.625
    mean_ys = (actor_y + 0.023, actor_y - 0.023)
    mean_positions = [(mean_x, y) for y in mean_ys]
    draw_nodes(ax, mean_positions, edgecolor=BLUE, facecolor=BLUE_FILL)
    for target_x, target_y in mean_positions:
        for source_x, source_y in actor_cols[2]:
            polyline(
                ax,
                [
                    (source_x + 0.014, source_y),
                    (target_x - 0.014, target_y),
                ],
                color=BLUE,
                linewidth=0.42,
                zorder=1,
            )
    for index, (_, y) in enumerate(mean_positions, start=1):
        ax.text(
            mean_x + 0.035,
            y,
            rf"$\mu_{{{index}}}$",
            ha="left",
            va="center",
            fontsize=8.4,
            color=BLUE_DARK,
        )
    value_pos = (0.625, critic_y)
    draw_nodes(ax, [value_pos], edgecolor=ORANGE, facecolor=ORANGE_FILL)
    for source_x, source_y in critic_cols[2]:
        polyline(
            ax,
            [
                (source_x + 0.014, source_y),
                (value_pos[0] - 0.014, value_pos[1]),
            ],
            color=ORANGE,
            linewidth=0.52,
            zorder=1,
        )
    ax.text(
        value_pos[0] + 0.035,
        critic_y,
        r"$V\in\mathbb{R}$",
        ha="left",
        va="center",
        fontsize=8.6,
        color=ORANGE_DARK,
    )

    tanh_ax = ax.inset_axes([0.755, 0.200, 0.225, 0.555])
    tanh_x = np.linspace(-4.0, 4.0, 401)
    tanh_y = np.tanh(tanh_x)
    tanh_ax.plot(tanh_x, tanh_y, color=BLUE_DARK, linewidth=1.7, zorder=4)
    tanh_ax.axhline(0.0, color=FAINT, linewidth=0.8, zorder=1)
    tanh_ax.axhline(1.0, color=ORANGE, linewidth=0.8, linestyle=(0, (3, 2)))
    tanh_ax.axhline(-1.0, color=ORANGE, linewidth=0.8, linestyle=(0, (3, 2)))
    tanh_ax.set_xlim(-4.0, 4.0)
    tanh_ax.set_ylim(-1.12, 1.12)
    tanh_ax.set_xticks([-4, 0, 4])
    tanh_ax.set_yticks([-1, 0, 1])
    tanh_ax.set_xlabel(r"$x$", fontsize=9.2, labelpad=1.5)
    tanh_ax.set_ylabel(r"$\tanh(x)$", fontsize=9.2, labelpad=1.5)
    tanh_ax.set_title("Tanh activation", fontsize=9.8, fontweight="bold", pad=5)
    tanh_ax.tick_params(axis="both", labelsize=8.4, width=0.7)
    tanh_ax.grid(axis="x", color=GRID, linewidth=0.55, alpha=0.65)
    tanh_ax.set_facecolor(WHITE)
    for spine in tanh_ax.spines.values():
        spine.set_color(MUTED)
        spine.set_linewidth(0.75)

def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
            "font.size": 8.0,
            "axes.linewidth": 0.8,
            "savefig.facecolor": WHITE,
        }
    )
    fig = plt.figure(figsize=(8.20, 9.40))
    grid = fig.add_gridspec(
        3,
        1,
        height_ratios=(0.90, 0.90, 1.36),
        hspace=0.10,
        left=0.025,
        right=0.985,
        top=0.982,
        bottom=0.025,
    )
    surface_ax = fig.add_subplot(grid[0, 0])
    ippo_ax = fig.add_subplot(grid[1, 0])
    mlp_ax = fig.add_subplot(grid[2, 0])

    draw_surface_panel(surface_ax)
    draw_ippo_panel(ippo_ax)
    draw_mlp_panel(mlp_ax)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        OUT.with_suffix(".pdf"),
        bbox_inches="tight",
        pad_inches=0.025,
    )
    fig.savefig(
        OUT.with_suffix(".png"),
        dpi=420,
        bbox_inches="tight",
        pad_inches=0.025,
        facecolor=WHITE,
    )
    plt.close(fig)
    print(OUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
