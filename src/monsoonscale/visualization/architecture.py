"""Schematic of the implemented Y-Net (Figure 2).

The drawing is generated from the layer counts of the model that is passed
in, so it cannot drift from the code: 15 encoder blocks, 15 decoder blocks,
14 additive skip connections, one upsampling stage and the fusion head.
Thumbnails of real fields can be supplied for the input, the static fields
and the output; without them, plain boxes are drawn.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

from monsoonscale.models.ynet import YNet, count_parameters

ENC_COLOR = "#cfe3f3"
ENC_EDGE = "#2b6c9e"
DEC_COLOR = "#d5ede4"
DEC_EDGE = "#2e7d5b"
UP_COLOR = "#fbe3c4"
UP_EDGE = "#b26b00"
FUSE_COLOR = "#ead7e8"
FUSE_EDGE = "#8a3f84"
TEXT = "#1a1a1a"


def _box(ax, x, y, w, h, fc, ec, text=None, fs=6.0, lw=0.7, radius=0.6, **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                fc=fc, ec=ec, lw=lw, **kw))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=TEXT, linespacing=1.15)


def _arrow(ax, p0, p1, color="#404040", lw=0.8, style="-|>", rad=0.0, ms=6):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, lw=lw, color=color,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def _thumb(ax, img, x0, x1, y0, y1, cmap, vmin=None, vmax=None, edge="#4d4d4d"):
    ax.imshow(img, extent=[x0, x1, y0, y1], origin="lower", cmap=cmap, vmin=vmin, vmax=vmax,
              interpolation="nearest", aspect="auto", zorder=3)
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fc="none", ec=edge, lw=0.5, zorder=4))


def draw_ynet_architecture(model: YNet, thumbs: dict[str, np.ndarray] | None = None,
                           predictor_names: list[str] | None = None, coarse_shape=(34, 36),
                           fine_shape=(136, 144)):
    """Return a figure illustrating ``model``.

    ``thumbs`` may contain ``inputs`` (list of 2-D coarse fields), ``tp_up``,
    ``elevation``, ``climatology`` and ``output`` (2-D arrays, NaN outside the domain).
    """
    import cmocean

    C = model.num_blocks
    d1 = model.enc[0][0].out_channels
    d2 = model.up_conv1.out_channels
    cin = model.in_channels
    hc, wc = coarse_shape
    hf, wf = fine_shape
    n_params = count_parameters(model)

    fig = plt.figure(figsize=(7.2, 3.55))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.axis("off")

    yc, slab_h = 27.0, 12.0
    y0 = yc - slab_h / 2

    # ---- input deck --------------------------------------------------------------------
    inputs = (thumbs or {}).get("inputs")
    deck = inputs[:4] if inputs else [None] * 4
    cmaps = [cmocean.cm.rain, cmocean.cm.thermal, cmocean.cm.haline, cmocean.cm.balance]
    for i, img in enumerate(reversed(deck)):
        k = len(deck) - 1 - i
        xo, yo = 0.8 + 0.9 * k, y0 - 1.0 + 0.9 * k
        if img is not None:
            _thumb(ax, img, xo, xo + 8.2, yo, yo + 8.2 * hc / wc, cmaps[k % 4])
        else:
            _box(ax, xo, yo, 8.2, 8.2 * hc / wc, "#eeeeee", "#4d4d4d", radius=0.2)
    names = ", ".join(predictor_names) if predictor_names else f"{cin} predictors"
    ax.text(5.6, y0 - 3.2, f"ERA5 predictors\n{cin} × {hc} × {wc} (1°)", ha="center", va="top", fontsize=6.2,
            fontweight="bold")
    ax.text(5.6, y0 - 7.6, names.replace(", u850", ",\nu850") if cin > 4 else names, ha="center", va="top",
            fontsize=5.2, color="#4d4d4d")

    # ---- encoder / decoder slabs --------------------------------------------------------
    step = 1.3
    enc_x0, dec_x0 = 13.5, 35.5
    enc_xs = [enc_x0 + i * step for i in range(C)]
    dec_xs = [dec_x0 + i * step for i in range(C)]
    for x in enc_xs:
        _box(ax, x, y0, 0.9, slab_h, ENC_COLOR, ENC_EDGE, radius=0.15, lw=0.5)
    for x in dec_xs:
        _box(ax, x, y0, 0.9, slab_h, DEC_COLOR, DEC_EDGE, radius=0.15, lw=0.5)
    _arrow(ax, (10.2, yc), (enc_x0 - 0.3, yc))
    _arrow(ax, (enc_xs[-1] + 1.0, yc), (dec_x0 - 0.3, yc))

    # skip connections: decoder block k receives encoder block C-2-k
    for k in range(C - 1):
        j = C - 2 - k
        xa, xb = enc_xs[j] + 0.45, dec_xs[k] + 0.45
        h = 1.2 + 0.62 * (xb - xa) / step
        t = np.linspace(0, 1, 40)
        xs = xa + (xb - xa) * t
        ys = y0 + slab_h + 0.2 + h * np.sin(np.pi * t) * 0.55
        ax.plot(xs, ys, color="#7f7f7f", lw=0.45, alpha=0.85, solid_capstyle="round")
    ax.text((enc_xs[0] + dec_xs[-1]) / 2 + 0.5, 45.0,
            f"{C - 1} additive skip connections (encoder block i → decoder block {C - 1}−i)",
            ha="center", va="center", fontsize=5.8, color="#4d4d4d")

    ax.text(enc_xs[C // 2] + 0.45, y0 - 2.0, f"Encoder · {C} blocks", ha="center", va="top", fontsize=6.4,
            fontweight="bold", color=ENC_EDGE)
    ax.text(enc_xs[C // 2] + 0.45, y0 - 5.0, f"[conv 3×3 → ReLU] × 2\n{d1} channels, stride 1", ha="center",
            va="top", fontsize=5.6, color=TEXT)
    ax.text(dec_xs[C // 2] + 0.45, y0 - 2.0, f"Decoder · {C} blocks", ha="center", va="top", fontsize=6.4,
            fontweight="bold", color=DEC_EDGE)
    ax.text(dec_xs[C // 2] + 0.45, y0 - 5.0, "convT 3×3 → ReLU → conv 3×3\n+ skip → ReLU", ha="center",
            va="top", fontsize=5.6, color=TEXT)
    ax.text((enc_xs[0] + dec_xs[-1]) / 2 + 0.5, y0 - 10.6,
            f"all {2 * C} blocks operate on the coarse {hc} × {wc} grid (no pooling)",
            ha="center", va="top", fontsize=5.4, color="#666666", style="italic")

    # ---- upsampling stage --------------------------------------------------------------
    xu = dec_xs[-1] + 2.6
    _arrow(ax, (dec_xs[-1] + 1.0, yc), (xu - 0.2, yc))
    _box(ax, xu, yc - 4.0, 4.4, 8.0, UP_COLOR, UP_EDGE, f"conv\n3×3\n{d1}→{d2}", fs=5.4, radius=0.4)
    xt = xu + 5.6
    _arrow(ax, (xu + 4.4, yc), (xt - 0.1, yc))
    ax.add_patch(Polygon([[xt, yc - 3.0], [xt + 4.2, yc - 6.5], [xt + 4.2, yc + 6.5], [xt, yc + 3.0]],
                         closed=True, fc=UP_COLOR, ec=UP_EDGE, lw=0.7))
    ax.text(xt + 2.1, yc, f"bilinear\n×{model.scale}", ha="center", va="center", fontsize=5.4)
    xc = xt + 5.4
    _arrow(ax, (xt + 4.2, yc), (xc - 0.1, yc))
    _box(ax, xc, yc - 6.5, 4.6, 13.0, UP_COLOR, UP_EDGE, f"conv\n3×3\n{d2}→{d2}\n\n{hf}×{wf}", fs=5.4,
         radius=0.4)
    ax.text(xu + 7.5, yc + 9.2, "Upsampling", ha="center", fontsize=6.4, fontweight="bold", color=UP_EDGE)

    # ---- fusion ------------------------------------------------------------------------
    xcat = xc + 7.6
    _arrow(ax, (xc + 4.6, yc), (xcat - 1.7, yc))
    ax.add_patch(plt.Circle((xcat, yc), 1.6, fc=FUSE_COLOR, ec=FUSE_EDGE, lw=0.8, zorder=5))
    ax.text(xcat, yc, "C", ha="center", va="center", fontsize=6.5, fontweight="bold", zorder=6)
    ax.text(xcat - 0.4, yc + 2.4, f"concat\n{d2 + 3} ch", ha="center", va="bottom", fontsize=5.4)

    xf = xcat + 3.0
    _arrow(ax, (xcat + 1.6, yc), (xf - 0.1, yc))
    _box(ax, xf, yc - 5.5, 4.0, 11.0, FUSE_COLOR, FUSE_EDGE, f"conv\n3×3\n{d2 + 3}→{d1}\nReLU", fs=5.4,
         radius=0.4)
    xf2 = xf + 5.0
    _arrow(ax, (xf + 4.0, yc), (xf2 - 0.1, yc))
    _box(ax, xf2, yc - 5.5, 3.6, 11.0, FUSE_COLOR, FUSE_EDGE, f"conv\n1×1\n{d1}→1", fs=5.4, radius=0.4)
    ax.text((xcat + xf2 + 3.6) / 2, yc + 9.2, "Fusion", ha="center", fontsize=6.4, fontweight="bold",
            color=FUSE_EDGE)

    # ---- output ------------------------------------------------------------------------
    xo = xf2 + 4.8
    _arrow(ax, (xf2 + 3.6, yc), (xo - 0.1, yc))
    out_w = 100 - xo - 0.6
    out = (thumbs or {}).get("output")
    out_h = out_w * hf / wf
    if out is not None:
        _thumb(ax, out, xo, xo + out_w, yc - out_h / 2, yc + out_h / 2, cmocean.cm.rain, 0, 60, edge="none")
    else:
        _box(ax, xo, yc - out_h / 2, out_w, out_h, "#eeeeee", "#4d4d4d", radius=0.2)
    ax.text(xo + out_w / 2, yc - out_h / 2 - 1.2, f"Rainfall\n{hf} × {wf} (0.25°)\nmm day$^{{-1}}$, clipped ≥ 0",
            ha="center", va="top", fontsize=5.8, fontweight="bold")

    # ---- auxiliary high-resolution inputs ----------------------------------------------
    aux = [("tp_up", f"input precipitation\nbilinear ×{model.scale}", cmocean.cm.rain, (0, 0.8)),
           ("elevation", "elevation\n(ETOPO 2022)", None, (0, 0.85)),
           ("climatology", "monthly climatology\n(training seasons)", cmocean.cm.rain, (0, 0.7))]
    tw, th = 6.4, 6.4
    x_aux0 = xcat - (3 * tw + 2 * 2.2) / 2
    for i, (key, label, cmap, (lo, hi)) in enumerate(aux):
        xa = x_aux0 + i * (tw + 2.2)
        ya = 3.2
        img = (thumbs or {}).get(key)
        if img is not None:
            cm = cmap if cmap is not None else cmocean.tools.crop_by_percent(cmocean.cm.topo, 50, which="min")
            _thumb(ax, img, xa, xa + tw, ya, ya + th, cm, lo, hi)
        else:
            _box(ax, xa, ya, tw, th, "#eeeeee", "#4d4d4d", radius=0.2)
        ax.text(xa + tw / 2, ya - 0.6, label, ha="center", va="top", fontsize=5.0, color=TEXT)
        _arrow(ax, (xa + tw / 2, ya + th + 0.2), (xcat + 0.9 * (i - 1), yc - 1.4 + 0.25 * abs(i - 1)),
               color=FUSE_EDGE, lw=0.6, rad=0.0)
    ax.text(x_aux0 - 0.8, 3.2 + th / 2, "High-resolution\nfusion inputs\n(0.25°)", ha="right", va="center",
            fontsize=5.6, color=FUSE_EDGE, fontweight="bold")

    ax.text(99.5, 49.0, f"{n_params:,} trainable parameters ({cin}-channel model)", ha="right", va="top",
            fontsize=5.4, color="#666666")
    ax.text(0.5, 0.6, "Architecture after Liu, Ganguly & Dy (2020); layer sizes as in Chandel et al. (2025)",
            ha="left", va="bottom", fontsize=5.4, color="#666666")
    return fig
