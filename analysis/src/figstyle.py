"""Shared figure style and safe-annotation helpers.

WHY THIS FILE EXISTS
--------------------
The first generation of figures placed explanatory notes at hard-coded data
coordinates — `ax.annotate(..., xy=(2014.6, 38))` — and at axes fractions that
collided with axis labels — `xy=(0.5, -0.13)` under an existing `set_xlabel`.
Both are invisible in code review and obvious on the page: text printed over a
bar, and two lines of type sitting on top of each other.

The fix is not to nudge the numbers. It is to stop writing positions by hand:

  * `note()`  places a block of text in the emptiest corner of the axes,
              measured from the data actually plotted, never guessed.
  * `caption()` puts method notes BELOW the figure in reserved space, so they
              can never collide with an axis label.
  * `headline()` owns the top strip; nothing else is allowed to draw there.

Every figure in this project is built through these three functions.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# --- palette ---------------------------------------------------------------
# Checked for CVD separation in light mode. Identity is never carried by
# colour alone: every series is direct-labelled or in a legend.
BLUE   = "#2a78d6"   # model / primary
ORANGE = "#eb6834"   # baseline / contrast
AQUA   = "#1baf7a"   # third series
PLUM   = "#8a5bd6"   # fourth series
GOLD   = "#d8a33a"   # highlight band
RED    = "#c0392b"   # failure / warning
INK    = "#0b0b0b"
INK2   = "#52514e"
MUTED  = "#b8b7b2"
GRID   = "#e8e7e3"
SURFACE = "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.size": 9, "font.family": "DejaVu Sans",
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "axes.labelsize": 9,
    "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "figure.dpi": 150,
    "legend.frameon": False, "legend.fontsize": 8,
})


import textwrap as _tw

# Text bands are reserved in INCHES, not axes fractions. A fraction that looks
# fine on a 5-inch figure overlaps on a 3-inch one, which is how the rebuilt
# fig7 collided its own title with its own subtitle.
_TITLE_LINE_IN = 0.235
_SUB_LINE_IN = 0.175
_CAP_LINE_IN = 0.155
_PAD_IN = 0.10


def _wrap(text, width):
    return _tw.wrap(text, width=width) or [""]


def headline(fig, text, sub=None, wrap_at=96):
    """The top strip. Nothing else draws here. Returns inches consumed."""
    W = fig.get_figwidth()
    tl = _wrap(text, int(wrap_at * W / 10.5))
    sl = _wrap(sub, int((wrap_at + 18) * W / 10.5)) if sub else []
    fig._hz_title, fig._hz_sub = tl, sl
    return _PAD_IN + len(tl) * _TITLE_LINE_IN + len(sl) * _SUB_LINE_IN + _PAD_IN


def caption(fig, text, wrap_at=118):
    """Method note below the axes. Returns inches consumed."""
    W = fig.get_figwidth()
    cl = _wrap(text, int(wrap_at * W / 10.5))
    fig._hz_cap = cl
    return _PAD_IN + len(cl) * _CAP_LINE_IN + _PAD_IN


def _occupancy(ax, nx=3, ny=3):
    """How full is each cell of a 3x3 grid over the axes, in data terms?"""
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    counts = np.zeros((ny, nx))
    pts = []
    for ln in ax.get_lines():
        xd, yd = ln.get_xdata(), ln.get_ydata()
        if len(xd):
            pts.append((np.asarray(xd, float), np.asarray(yd, float)))
    for pc in ax.patches:
        try:
            bb = pc.get_bbox()
            pts.append((np.array([bb.x0, bb.x1]), np.array([bb.y1, bb.y1])))
        except Exception:
            pass
    for coll in ax.collections:
        try:
            off = coll.get_offsets()
            if len(off):
                pts.append((off[:, 0].astype(float), off[:, 1].astype(float)))
        except Exception:
            pass
    for xd, yd in pts:
        m = np.isfinite(xd) & np.isfinite(yd)
        xd, yd = xd[m], yd[m]
        if not len(xd):
            continue
        ix = np.clip(((xd - x0) / max(x1 - x0, 1e-12) * nx).astype(int), 0, nx - 1)
        iy = np.clip(((yd - y0) / max(y1 - y0, 1e-12) * ny).astype(int), 0, ny - 1)
        for a, b in zip(iy, ix):
            counts[a, b] += 1
    return counts


def note(ax, text, prefer=("upper right", "upper left",
                           "lower right", "lower left"), fontsize=8,
         color=None, box=True):
    """Place a text block in the emptiest corner, measured not guessed.

    This is the function that replaces hand-written `xy=(2014.6, 38)`.
    """
    counts = _occupancy(ax)
    corner_cell = {"upper left": (2, 0), "upper right": (2, 2),
                   "lower left": (0, 0), "lower right": (0, 2)}
    best, best_load = prefer[0], np.inf
    for p in prefer:
        r, c = corner_cell[p]
        load = counts[r, c] + 0.5 * counts[r, max(c - 1, 0)] \
            + 0.5 * counts[r, min(c + 1, 2)]
        if load < best_load:
            best, best_load = p, load
    xy = {"upper left": (0.025, 0.975), "upper right": (0.975, 0.975),
          "lower left": (0.025, 0.035), "lower right": (0.975, 0.035)}[best]
    ha = "left" if "left" in best else "right"
    va = "top" if "upper" in best else "bottom"
    ax.annotate(text, xy=xy, xycoords="axes fraction", ha=ha, va=va,
                fontsize=fontsize, color=color or INK2, linespacing=1.45,
                bbox=dict(boxstyle="round,pad=0.42", fc=SURFACE,
                          ec=GRID, lw=0.8, alpha=0.93) if box else None,
                zorder=20)


def panel_title(ax, text):
    ax.set_title(text, color=INK, loc="left", fontsize=9.5, pad=6)


def finish(fig, path, caption_text=None, title=None, sub=None):
    """Reserve the title and caption bands in inches, lay the axes out inside
    what is left, then draw the text into the reserved bands.

    `tight_layout(rect=...)` is what guarantees axis labels and tick labels fit
    inside the remaining area — so a long y-tick label can no longer be
    clipped, and an x-axis label can no longer land on the caption.
    """
    if title is not None:
        top_in = headline(fig, title, sub)
    else:
        top_in = (_PAD_IN + len(getattr(fig, "_hz_title", [])) * _TITLE_LINE_IN
                  + len(getattr(fig, "_hz_sub", [])) * _SUB_LINE_IN + _PAD_IN)
    bot_in = caption(fig, caption_text) if caption_text else 0.0

    H = fig.get_figheight()
    top_f = 1.0 - top_in / H
    bot_f = bot_in / H
    fig.tight_layout(rect=[0.008, bot_f, 0.995, top_f])

    # draw the reserved text, measuring down from the very top
    y = 1.0 - _PAD_IN / H
    for ln in getattr(fig, "_hz_title", []):
        y -= _TITLE_LINE_IN / H
        fig.text(0.012, y, ln, ha="left", va="bottom", color=INK,
                 fontsize=11.5, fontweight="bold")
    for ln in getattr(fig, "_hz_sub", []):
        y -= _SUB_LINE_IN / H
        fig.text(0.012, y, ln, ha="left", va="bottom", color=INK2,
                 fontsize=8.6)
    y = (bot_in - _PAD_IN) / H          # top of the caption band
    for ln in getattr(fig, "_hz_cap", []):
        y -= _CAP_LINE_IN / H
        fig.text(0.012, y, ln, ha="left", va="bottom", color=INK2,
                 fontsize=7.8)
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
