#!/usr/bin/env python3
"""Generate publication-grade light & dark benchmark charts for README.md.

Usage:
    uv run --with matplotlib --with numpy --with pillow \
        python3 scripts/generate_readme_charts.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "docs" / "assets"
DPI = 260

THEMES: Dict[str, Dict[str, str]] = {
    "light": {
        "bg": "#FFFFFF",
        "text": "#1F2328",
        "muted": "#57606A",
        "spine": "#D0D7DE",
        "grid": "#EAEEF2",
        "mlx": "#64748B",
        "fp16": "#2563EB",
        "default": "#059669",
        "vit": "#2563EB",
        "lang": "#059669",
        "cpu": "#D97706",
        "orch": "#64748B",
        "pill_em_bg": "#DCFCE7",
        "pill_em_edge": "#86EFAC",
        "pill_em_fg": "#065F46",
        "pill_bl_bg": "#DBEAFE",
        "pill_bl_edge": "#93C5FD",
        "pill_bl_fg": "#1E40AF",
        "pill_slate_bg": "#F1F5F9",
        "pill_slate_edge": "#CBD5E1",
        "pill_slate_fg": "#334155",
    },
    "dark": {
        "bg": "#0D1117",
        "text": "#E6EDF3",
        "muted": "#8B949E",
        "spine": "#30363D",
        "grid": "#21262D",
        "mlx": "#7D8590",
        "fp16": "#58A6FF",
        "default": "#10B981",
        "vit": "#58A6FF",
        "lang": "#10B981",
        "cpu": "#F59E0B",
        "orch": "#7D8590",
        "pill_em_bg": "#0D2818",
        "pill_em_edge": "#10B981",
        "pill_em_fg": "#6EE7B7",
        "pill_bl_bg": "#0C2D6B",
        "pill_bl_edge": "#58A6FF",
        "pill_bl_fg": "#A5D6FF",
        "pill_slate_bg": "#1C2128",
        "pill_slate_edge": "#484F58",
        "pill_slate_fg": "#C9D1D9",
    },
}


def configure_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "savefig.dpi": DPI,
            "svg.fonttype": "none",
        }
    )


def style_axes(ax: plt.Axes, t: Dict[str, str], axis_grid: str = "y") -> None:
    ax.set_facecolor(t["bg"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(t["spine"])
        ax.spines[side].set_linewidth(0.9)
    ax.tick_params(colors=t["text"], labelsize=8.8, length=3.5, width=0.8)
    ax.grid(axis=axis_grid, linestyle="--", linewidth=0.7, color=t["grid"], zorder=0)
    ax.set_axisbelow(True)


def draw_pill(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    bg: str,
    edge: str,
    fg: str,
    fontsize: float = 8.0,
    ha: str = "center",
    va: str = "center",
    pad: float = 0.28,
    zorder: int = 5,
) -> None:
    ax.text(
        x,
        y,
        text,
        ha=ha,
        va=va,
        fontsize=fontsize,
        fontweight="bold",
        color=fg,
        zorder=zorder,
        bbox={
            "boxstyle": f"round,pad={pad},rounding_size=0.35",
            "facecolor": bg,
            "edgecolor": edge,
            "linewidth": 0.9,
        },
    )


def render_latency_and_rss(theme_name: str, t: Dict[str, str], out_path: Path) -> None:
    fig, (ax_lat, ax_rss) = plt.subplots(
        1,
        2,
        figsize=(10.4, 4.75),
        dpi=DPI,
        gridspec_kw={"width_ratios": [1.38, 1.0]},
    )
    fig.patch.set_facecolor(t["bg"])
    fig.subplots_adjust(left=0.072, right=0.975, top=0.700, bottom=0.145, wspace=0.25)

    fig.text(
        0.5,
        0.945,
        "dexter-metal vs. Official MLX — Latency & Memory",
        ha="center",
        va="center",
        fontsize=14.5,
        fontweight="bold",
        color=t["text"],
    )
    fig.text(
        0.5,
        0.883,
        "Apple M5 Pro 48 GB · Dexter-1-0.8B · 3 interleaved trials × 120 frames + 500-step sustained",
        ha="center",
        va="center",
        fontsize=9.1,
        color=t["muted"],
    )

    legend_handles = [
        Patch(facecolor=t["mlx"], edgecolor="none", label="Official MLX"),
        Patch(
            facecolor=t["fp16"],
            edgecolor="none",
            label="dexter-metal FP16 (DEXTER_FP16=1)",
        ),
        Patch(
            facecolor=t["default"],
            edgecolor="none",
            label="dexter-metal Default (W8A8)",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.842),
        ncol=3,
        frameon=False,
        fontsize=8.9,
        handlelength=1.25,
        handleheight=0.9,
        columnspacing=1.8,
        labelcolor=t["text"],
    )

    # --- Left panel: Step Latency ---
    style_axes(ax_lat, t, axis_grid="y")
    groups = ["30 Hz Client A/B\n(p50, 3×120 frames)", "Sustained 500-Step\n(p50, pacing 0)"]
    mlx_vals = [148.63, 148.90]
    fp16_vals = [119.92, 120.30]
    def_vals = [81.25, 72.55]
    fp16_speedups = ["1.24×", "1.24×"]
    def_speedups = ["1.83×", "2.05×"]

    x = np.arange(len(groups))
    w = 0.245
    offsets = [-0.265, 0.0, 0.265]

    bars_mlx = ax_lat.bar(x + offsets[0], mlx_vals, width=w, color=t["mlx"], zorder=3)
    bars_fp16 = ax_lat.bar(x + offsets[1], fp16_vals, width=w, color=t["fp16"], zorder=3)
    bars_def = ax_lat.bar(x + offsets[2], def_vals, width=w, color=t["default"], zorder=3)

    ax_lat.set_ylim(0, 192)
    ax_lat.set_yticks([0, 40, 80, 120, 160])
    ax_lat.set_xticks(x)
    ax_lat.set_xticklabels(groups, fontsize=8.9, color=t["text"])
    ax_lat.set_ylabel("Latency (ms)", fontsize=9.3, color=t["muted"], labelpad=6)
    ax_lat.set_title(
        "Step Latency (ms) — lower is better",
        fontsize=10.8,
        fontweight="bold",
        color=t["text"],
        pad=11,
    )

    for b in bars_mlx:
        val = b.get_height()
        ax_lat.text(
            b.get_x() + b.get_width() / 2,
            val + 3.2,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.3,
            color=t["muted"],
            fontweight="semibold",
            zorder=4,
        )
    for b, spd in zip(bars_fp16, fp16_speedups):
        val = b.get_height()
        cx = b.get_x() + b.get_width() / 2
        ax_lat.text(
            cx,
            val + 3.2,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.3,
            color=t["text"],
            fontweight="semibold",
            zorder=4,
        )
        draw_pill(
            ax_lat,
            cx,
            val + 22.0,
            spd,
            t["pill_bl_bg"],
            t["pill_bl_edge"],
            t["pill_bl_fg"],
            fontsize=7.9,
            pad=0.26,
        )
    for b, spd in zip(bars_def, def_speedups):
        val = b.get_height()
        cx = b.get_x() + b.get_width() / 2
        ax_lat.text(
            cx,
            val + 3.2,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.4,
            color=t["text"],
            fontweight="bold",
            zorder=4,
        )
        draw_pill(
            ax_lat,
            cx,
            val + 22.0,
            spd,
            t["pill_em_bg"],
            t["pill_em_edge"],
            t["pill_em_fg"],
            fontsize=8.0,
            pad=0.26,
        )

    # --- Right panel: Peak RSS ---
    style_axes(ax_rss, t, axis_grid="y")
    rss_labels = ["Official\nMLX", "dexter-metal\nFP16", "dexter-metal\nDefault"]
    rss_vals = [1922.5, 1801.0, 1368.0]
    rss_colors = [t["mlx"], t["fp16"], t["default"]]
    rss_texts = ["1922.5 MB", "1801 MB", "1368 MB"]
    xr = np.arange(len(rss_labels))

    bars_rss = ax_rss.bar(xr, rss_vals, width=0.56, color=rss_colors, zorder=3)
    ax_rss.set_ylim(0, 2400)
    ax_rss.set_yticks([0, 500, 1000, 1500, 2000])
    ax_rss.set_xticks(xr)
    ax_rss.set_xticklabels(rss_labels, fontsize=8.8, color=t["text"])
    ax_rss.set_ylabel("Memory (MB)", fontsize=9.3, color=t["muted"], labelpad=6)
    ax_rss.set_title(
        "Peak RSS (MB) — lower is better",
        fontsize=10.8,
        fontweight="bold",
        color=t["text"],
        pad=11,
    )

    for i, (b, label_txt) in enumerate(zip(bars_rss, rss_texts)):
        val = b.get_height()
        cx = b.get_x() + b.get_width() / 2
        ax_rss.text(
            cx,
            val + 42,
            label_txt,
            ha="center",
            va="bottom",
            fontsize=8.4,
            color=t["text"] if i > 0 else t["muted"],
            fontweight="bold" if i == 2 else "semibold",
            zorder=4,
            bbox={"facecolor": t["bg"], "edgecolor": "none", "pad": 1.2},
        )

    draw_pill(
        ax_rss,
        2.0,
        1368.0 + 275.0,
        "−555 MB (−29%)",
        t["pill_em_bg"],
        t["pill_em_edge"],
        t["pill_em_fg"],
        fontsize=7.9,
        pad=0.30,
    )

    fig.savefig(out_path, dpi=DPI, facecolor=t["bg"])
    plt.close(fig)


def render_stage_breakdown(theme_name: str, t: Dict[str, str], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.4, 3.95), dpi=DPI)
    fig.patch.set_facecolor(t["bg"])
    fig.subplots_adjust(left=0.118, right=0.975, top=0.755, bottom=0.295)

    fig.text(
        0.5,
        0.925,
        "Per-Stage Latency Breakdown: Step 0 → Phase 3",
        ha="center",
        va="center",
        fontsize=14.2,
        fontweight="bold",
        color=t["text"],
    )
    fig.text(
        0.5,
        0.842,
        "Apple M5 Pro 48 GB · Dexter-1-0.8B · click_save_f002 (T=1117) · 500-step p50: 85.41 → 72.96 ms (−12.45 ms)",
        ha="center",
        va="center",
        fontsize=8.9,
        color=t["muted"],
    )

    style_axes(ax, t, axis_grid="x")
    ax.spines["left"].set_color(t["spine"])

    y_step0 = 1.05
    y_phase3 = 0.15
    bar_h = 0.40

    stages = [
        ("ViT frame+fovea: 29.35 → 25.34 ms (−4.01 ms)", 29.35, 25.34, t["vit"]),
        ("Language backbone: 51.94 → 44.28 ms (−7.66 ms)", 51.94, 44.28, t["lang"]),
        ("CPU prep + heads: 2.22 → 2.20 ms (−0.02 ms)", 2.22, 2.20, t["cpu"]),
        ("Orchestration / sync / WS: ~2.8 → ~1.1 ms (−1.7 ms)", 2.80, 1.10, t["orch"]),
    ]

    left0 = 0.0
    left3 = 0.0
    for idx, (label, v0, v3, color) in enumerate(stages):
        ax.barh(y_step0, v0, left=left0, height=bar_h, color=color, edgecolor=t["bg"], linewidth=0.9, zorder=3)
        ax.barh(y_phase3, v3, left=left3, height=bar_h, color=color, edgecolor=t["bg"], linewidth=0.9, zorder=3)
        if idx in (0, 1):
            ax.text(left0 + v0 / 2, y_step0, f"{v0:.2f} ms", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#FFFFFF", zorder=4)
            ax.text(left3 + v3 / 2, y_phase3, f"{v3:.2f} ms", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#FFFFFF", zorder=4)
        left0 += v0
        left3 += v3

    # Delta pills centered between bars
    draw_pill(ax, 13.7, 0.60, "−4.01 ms", t["pill_bl_bg"], t["pill_bl_edge"], t["pill_bl_fg"], fontsize=7.9, pad=0.26)
    draw_pill(ax, 49.0, 0.60, "−7.66 ms", t["pill_em_bg"], t["pill_em_edge"], t["pill_em_fg"], fontsize=7.9, pad=0.26)

    # Tail annotation with subtle dashed leader lines pointing to Orch/sync/WS segments
    s0_orch_cx = 29.35 + 51.94 + 2.22 + 2.80 / 2
    p3_orch_cx = 25.34 + 44.28 + 2.20 + 1.10 / 2
    annot_x, annot_y = 82.0, 0.60
    ax.plot([annot_x + 2.0, s0_orch_cx], [annot_y + 0.08, y_step0 - bar_h / 2 - 0.015], linestyle="--", linewidth=0.9, color=t["muted"], alpha=0.75, zorder=2)
    ax.plot([annot_x - 5.5, p3_orch_cx], [annot_y - 0.08, y_phase3 + bar_h / 2 + 0.015], linestyle="--", linewidth=0.9, color=t["muted"], alpha=0.75, zorder=2)
    draw_pill(ax, annot_x, annot_y, "Orch/sync/WS: −1.7 ms", t["pill_slate_bg"], t["pill_slate_edge"], t["pill_slate_fg"], fontsize=7.6, pad=0.25)

    # Right-of-bar total labels
    ax.text(left0 + 1.5, y_step0 + 0.06, "85.41 ms p50", ha="left", va="center", fontsize=9.1, fontweight="bold", color=t["text"], zorder=4)
    ax.text(left0 + 1.5, y_step0 - 0.11, "(sum 86.3 ms)", ha="left", va="center", fontsize=7.6, color=t["muted"], zorder=4)

    ax.text(left3 + 1.5, y_phase3 + 0.06, "72.96 ms p50", ha="left", va="center", fontsize=9.1, fontweight="bold", color=t["text"], zorder=4)
    draw_pill(ax, left3 + 13.6, y_phase3 + 0.06, "−12.45 ms", t["pill_em_bg"], t["pill_em_edge"], t["pill_em_fg"], fontsize=7.9, ha="left", pad=0.25)
    ax.text(left3 + 1.5, y_phase3 - 0.11, "(sum 72.9 ms)", ha="left", va="center", fontsize=7.6, color=t["muted"], zorder=4)

    ax.set_xlim(0, 108)
    ax.set_ylim(-0.34, 1.52)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_yticks([y_phase3, y_step0])
    ax.set_yticklabels(["Phase 3\n(95d23d7)", "Step 0\n(7de70c4)"], fontsize=9.3, fontweight="semibold", color=t["text"])
    ax.set_xlabel("Latency (ms)", fontsize=9.4, color=t["muted"], labelpad=6)

    handles = [Patch(facecolor=c, edgecolor="none", label=lbl) for lbl, _, _, c in stages]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.47, -0.26),
        ncol=2,
        frameon=False,
        fontsize=8.3,
        handlelength=1.2,
        handleheight=0.85,
        columnspacing=2.2,
        labelcolor=t["text"],
    )

    fig.savefig(out_path, dpi=DPI, facecolor=t["bg"])
    plt.close(fig)


def main() -> None:
    configure_rc()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for theme_name, theme in THEMES.items():
        render_latency_and_rss(theme_name, theme, OUT_DIR / f"latency_and_rss_{theme_name}.png")
        render_stage_breakdown(theme_name, theme, OUT_DIR / f"stage_breakdown_{theme_name}.png")
    print(f"Generated 4 charts in {OUT_DIR}")


if __name__ == "__main__":
    main()
