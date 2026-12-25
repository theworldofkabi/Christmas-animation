"""Cozy Christmas fireplace room dot-matrix animation.

Self-contained interactive Pygame animation on a 240x290 logical canvas
rendered with a 3x3 phosphor dot shader (720x870 native), multi-resolution
Gaussian bloom, sequential holiday lighting choreography, turbulent hearth fire,
swaying stockings, sleeping fireplace cat, steaming cocoa mug, winter aurora &
shooting stars, interactive mouse sparkles, theme palettes, and synthesized
80s synth-chime + sleigh-bell audio.
"""

from __future__ import annotations

import ctypes
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw
import pygame
from scipy.ndimage import affine_transform, gaussian_filter

# ---------------------------------------------------------------------------
# Canvas & Timing Constants
# ---------------------------------------------------------------------------
W: int = 240
H: int = 290
CELL: int = 3
CANVAS_W: int = W * CELL  # 720
CANVAS_H: int = H * CELL  # 870

# 2x & 4x downsampled grids for fast multi-band bounce lighting & bloom
W2, H2 = W // 2, H // 2      # 120 x 145
W4, H4 = W // 4, H // 4      # 60 x 72

FPS: int = 30
LOOP: float = 20.2
SAMPLE_RATE: int = 44100
BEAT_SEC: float = LOOP / 36.0  # ~106.93 BPM

# 3x3 phosphor dot kernel matching the 720x870 dot-matrix style
DOT_KERNEL = np.array(
    [
        [0.46, 0.85, 0.46],
        [0.85, 1.00, 0.85],
        [0.46, 0.85, 0.46],
    ],
    dtype=np.float32,
)

# Normalized timeline windows (seconds)
GROUP_WINDOWS: Dict[str, Tuple[float, float]] = {
    "lanterns": (0.00, 1.50),
    "candles": (1.85, 3.45),
    "tree lights": (3.55, 8.80),
    "the star": (8.85, 9.65),
    "red lights": (9.75, 10.75),
    "hanging stars": (10.80, 11.75),
    "garland": (11.80, 12.75),
    "wreath": (12.80, 13.95),
    "little trees": (14.00, 14.75),
    "the fire": (14.80, 16.00),
}

THEME_NAMES = ("Classic Gold", "Festival Multicolor", "Winter Frost", "Candy Cane")
PATTERN_NAMES = ("Steady Twinkle", "Golden Wave", "Sparkle Chase", "Cozy Breathe")
FIRE_MODES = ("Cozy Ember", "Mystic Cobalt", "Emerald Magic", "Phoenix Prism")

# Crisp 5x7 dot-matrix glyphs for animated MERRY CHRISTMAS greeting
_FONT_5X7: Dict[str, Tuple[str, ...]] = {
    "M": ("#...#", "##.##", "#.#.#", "#...#", "#...#", "#...#", "#...#"),
    "E": ("#####", "#....", "####.", "#....", "#....", "#....", "#####"),
    "R": ("####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"),
    "Y": ("#...#", "#...#", ".#.#.", "..#..", "..#..", "..#..", "..#.."),
    "C": (".####", "#....", "#....", "#....", "#....", "#....", ".####"),
    "H": ("#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"),
    "I": (".###.", "..#..", "..#..", "..#..", "..#..", "..#..", ".###."),
    "S": (".####", "#....", "#....", ".###.", "....#", "....#", "####."),
    "T": ("#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."),
    "A": ("..#..", ".#.#.", "#...#", "#####", "#...#", "#...#", "#...#"),
}

# Coordinate grids (shape: H x W)
YY, XX = np.mgrid[0:H, 0:W]
XX = XX.astype(np.float32)
YY = YY.astype(np.float32)


# ---------------------------------------------------------------------------
# Fast Zero-Matrix 2x Bilinear Upsampler (< 0.2 ms total)
# ---------------------------------------------------------------------------
def _upsample2x(src: np.ndarray, dst: np.ndarray) -> None:
    """Bilinearly upsample src (sh, sw, 3) by ~2x into preallocated dst."""
    sh, sw, _ = src.shape
    dh, dw, _ = dst.shape
    mh = min(sh, (dh + 1) // 2)
    mw = min(sw, (dw + 1) // 2)
    s = src[:mh, :mw]

    # Even/odd rows vertical blend
    eh = min(2 * mh, dh)
    ew = min(2 * mw, dw)
    dst[0:eh:2, 0:ew:2] = s[: (eh + 1) // 2, : (ew + 1) // 2]
    if eh > 1:
        n_v = eh // 2
        dst[1:eh:2, 0:ew:2][:n_v] = 0.5 * (s[:n_v, : (ew + 1) // 2] + np.vstack([s[1:n_v], s[n_v - 1 : n_v]])[:, : (ew + 1) // 2])
    if ew > 1:
        n_h = ew // 2
        dst[0:eh, 1:ew:2] = 0.5 * (
            dst[0:eh, 0 : 2 * n_h : 2] + np.hstack([dst[0:eh, 2 : 2 * n_h : 2], dst[0:eh, 2 * n_h - 2 : 2 * n_h - 1]])
        )
    if dh > eh:
        dst[eh:dh] = dst[eh - 1 : eh]
    if dw > ew:
        dst[:, ew:dw] = dst[:, ew - 1 : ew]


# ---------------------------------------------------------------------------
# Vectorized Procedural Helpers
# ---------------------------------------------------------------------------
def rgb(r: float, g: float, b: float) -> np.ndarray:
    """Return a float32 RGB color triple."""
    return np.array([r, g, b], dtype=np.float32)


def smooth(t: np.ndarray | float) -> np.ndarray | float:
    """Smoothstep interpolation on [0, 1]."""
    c = np.clip(t, 0.0, 1.0)
    return c * c * (3.0 - 2.0 * c)


def hash2(ix: np.ndarray, iy: np.ndarray) -> np.ndarray:
    """Deterministic fast 2D hash in [0, 1)."""
    n = np.sin(ix * 127.1 + iy * 311.7) * 43758.5453123
    return n - np.floor(n)


def vnoise(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """2D smooth value noise in [0, 1]."""
    ix = np.floor(x)
    iy = np.floor(y)
    fx = smooth(x - ix)
    fy = smooth(y - iy)
    a = hash2(ix, iy)
    b = hash2(ix + 1.0, iy)
    c = hash2(ix, iy + 1.0)
    d = hash2(ix + 1.0, iy + 1.0)
    return (a + (b - a) * fx) + ((c - a) + (a - b - c + d) * fx) * fy


def fbm(x: np.ndarray | float, y: np.ndarray | float, octaves: int = 3) -> np.ndarray:
    """Fractal Brownian motion normalized to roughly [0, 1]."""
    xa = np.asarray(x, dtype=np.float32)
    ya = np.asarray(y, dtype=np.float32)
    total = np.zeros(np.broadcast_shapes(xa.shape, ya.shape), dtype=np.float32)
    amp = 0.5
    norm = 0.0
    freq = 1.0
    for _ in range(octaves):
        total = total + amp * vnoise(xa * freq, ya * freq)
        norm += amp
        amp *= 0.5
        freq *= 2.03
    return total / max(norm, 1e-6)


def rect(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    """Boolean rectangle mask on the W x H grid."""
    return (XX >= x0) & (XX < x1) & (YY >= y0) & (YY < y1)


def poly(pts: List[Tuple[float, float]]) -> np.ndarray:
    """Rasterize a closed polygon onto the W x H grid."""
    img = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(img)
    draw.polygon([(float(x), float(y)) for x, y in pts], fill=255)
    return np.asarray(img, dtype=np.uint8) > 0


# Precomputed noise textures reused across room construction
FBM_PLASTER = fbm(XX * 0.15, YY * 0.15, 3)
FBM_FINE = fbm(XX * 0.65, YY * 0.65, 3)
FBM_MED = fbm(XX * 0.22, YY * 0.22, 3)
CELL_HASH = hash2(np.floor(XX), np.floor(YY))

# Palette colors for Festival Multicolor theme
FESTIVAL_COLORS = (
    np.array([1.68, 0.24, 0.20], dtype=np.float32),  # Ruby
    np.array([0.32, 1.58, 0.54], dtype=np.float32),  # Emerald
    np.array([0.36, 0.82, 1.78], dtype=np.float32),  # Sapphire
    np.array([1.66, 1.20, 0.34], dtype=np.float32),  # Amber gold
    np.array([1.52, 0.48, 1.58], dtype=np.float32),  # Magenta violet
)


# ---------------------------------------------------------------------------
# Scene & Light Builder
# ---------------------------------------------------------------------------
class Room:
    """Builds the 240x290 cozy room layers, living props, and special effects."""

    def __init__(self) -> None:
        self.alb = np.zeros((H, W, 3), dtype=np.float32)
        self.dep = np.full((H, W), -1e3, dtype=np.float32)
        self.emis_base = np.zeros((H, W, 3), dtype=np.float32)
        self.refl = np.ones((H, W), dtype=np.float32)
        self.lights: List[dict] = []

        self.window_glass = np.zeros((H, W), dtype=bool)
        self.window_pane_open = np.zeros((H, W), dtype=bool)
        self.window_sky_only = np.zeros((H, W), dtype=bool)
        self.firebox_interior = np.zeros((H, W), dtype=bool)
        self.stockings_specs: List[dict] = []
        self.fire_tongues = [
            (30.0, 6.8, 22.0),
            (38.0, 7.6, 30.0),
            (46.0, 8.2, 36.0),
            (55.0, 8.8, 42.0),
            (65.0, 8.2, 35.0),
            (74.0, 7.5, 29.0),
            (84.0, 6.5, 22.0),
        ]

        # Build architectural shell & decorations in depth order
        self._build_walls_and_floor()
        self._build_window_and_curtain()
        self._build_fireplace()
        self._build_furniture_and_rug()
        self._build_wreath()
        self._build_garland_and_stockings()
        self._build_lanterns_and_candles()
        self._build_main_tree_and_presents()
        self._build_little_tree()
        self._build_festive_lights()
        self._build_sleeping_cat_and_mug()
        self._assign_choreography()

        # Compact region around both swaying stockings for fast per-frame partial restore
        self._stock_box = (108, 166, 12, 84)  # y0, y1, x0, x1
        sy0, sy1, sx0, sx1 = self._stock_box
        self._stock_bg_alb = self.alb[sy0:sy1, sx0:sx1].copy()
        self._stock_bg_dep = self.dep[sy0:sy1, sx0:sx1].copy()

        # Fire bounce mask (hearth stones, chimney brick, stockings, cat, floorboards & rug arc)
        fb_dist = np.hypot((XX - 58.0) * 0.65, (YY - 196.0) * 0.72)
        bounce = np.exp(-(fb_dist**2) / (2.0 * 66.0**2)) * 0.95
        bounce += np.exp(-(((XX - 60.0) / 54.0) ** 2 + ((YY - 222.0) / 36.0) ** 2)) * 0.85
        bounce *= np.clip((YY - 110.0) / 22.0, 0.0, 1.0)
        bounce *= np.exp(-((np.maximum(XX - 118.0, 0.0) / 68.0) ** 2))
        bounce *= np.exp(-((np.maximum(YY - 246.0, 0.0) / 48.0) ** 2))
        # Gentle room vignette fading bottom-right corner smoothly
        vig_floor = 1.0 - 0.58 * smooth((XX - 145.0) / 110.0) * smooth((YY - 230.0) / 60.0)
        self.vignette = vig_floor.astype(np.float32)

        # Nighttime baseline illumination (clean dark ambiance without blue tree wash)
        moon_bounce = rgb(0.025, 0.035, 0.065)[None, None, :] * (
            np.exp(-((XX - 226.0) ** 2 / 3600.0 + (YY - 120.0) ** 2 / 7500.0))[:, :, None]
        )
        self.night_amb = (rgb(0.045, 0.055, 0.088)[None, None, :] + moon_bounce).astype(np.float32)
        self.frost_amb = (rgb(0.048, 0.070, 0.135)[None, None, :] + moon_bounce * 1.45).astype(np.float32)

        # Precompute fire bounce * vignette together & fast scroll-tile fire turbulence
        bounce = np.where(self.firebox_interior, bounce * 1.45, bounce) * vig_floor
        bounce[self.window_glass] = 0.0
        self.fire_bounce_mask = bounce.astype(np.float32)

        yy_t, xx_t = np.mgrid[0:64, 0:74].astype(np.float32)
        self._fire_noise_tile = fbm(np.sin(xx_t * (2.0 * math.pi / 74.0)) * 2.5 + xx_t * 0.14, np.sin(yy_t * (2.0 * math.pi / 64.0)) * 2.5 + yy_t * 0.16, 2)
        fy_sub, fx_sub = YY[150:208, 22:96], XX[150:208, 22:96]
        nx_f = (fx_sub - 58.0) / 30.0
        self._fire_arch = np.maximum(0.0, 1.0 - (nx_f ** 2))
        self._fire_ember = np.exp(-(((fx_sub - 58.5) / 30.5) ** 4 + ((fy_sub - 204.2) / 3.4) ** 2))

        # Preallocated per-frame work buffers for zero GC pressure
        self._alb_work = self.alb.copy()
        self._dep_work = self.dep.copy()
        self._grid_half = np.zeros((H2, W2, 3), dtype=np.float32)
        self._grid_quarter = np.zeros((H4, W4, 3), dtype=np.float32)
        self._hero_quarter = np.zeros((H4, W4, 3), dtype=np.float32)
        self._up_mid_half = np.zeros((H2, W2, 3), dtype=np.float32)
        self._diffuse_full = np.zeros((H, W, 3), dtype=np.float32)
        self._bloom_full = np.zeros((H, W, 3), dtype=np.float32)
        self._hdr = np.zeros((H, W, 3), dtype=np.float32)
        self._bright = np.zeros((H, W, 3), dtype=np.float32)
        self._tight_bloom = np.zeros((H, W, 3), dtype=np.float32)
        self._ldr = np.zeros((H, W, 3), dtype=np.float32)

        # Interactive & ambient special-feature state
        self.theme_idx: int = 0
        self.pattern_idx: int = 0
        self.fire_mode_idx: int = 0
        self.aurora_enabled: bool = True
        self.blizzard_enabled: bool = False
        self.dimmer_enabled: bool = False
        self.fireflies_enabled: bool = True
        self.fire_flare: float = 0.0
        self.cat_purr: float = 0.0
        self.shooting_star: dict | None = None
        self.next_shooting_star_s: float = 6.8
        self.santa_flight: float = -1.0  # -1 = inactive; [0..3.4] = active window crossing
        self._auto_santa_done: bool = False
        self.sparks: List[List[float]] = []  # [x, y, vx, vy, age, life, r, g, b]
        self.fireworks: List[List[float]] = []  # [x, y, vx, vy, age, life, r, g, b]

        self.snowflakes = self._init_snow(220)
        self.dust_motes = self._init_dust_motes(28)
        self.fireflies = self._init_fireflies(28)
        self._frost_crystals = [
            (172.0 + (rng.uniform(-1, 1)) * ((3 + 55 * (yf ** 0.9)) * 0.85), 44.0 + yf * 153.0, rng.uniform(0, 6.28))
            for rng in (random.Random(1226),)
            for yf in [0.10 + (k / 11.0) * 0.84 for k in range(12)]
        ]
        self._build_greeting_overlay()
        self._prepare_light_arrays()

    # ------------------------------------------------------------------
    # Painting Primitives
    # ------------------------------------------------------------------
    def paint(
        self,
        mask: np.ndarray,
        color: np.ndarray,
        z: float | np.ndarray,
        refl: float = 1.0,
        emis: np.ndarray | None = None,
    ) -> None:
        """Depth-buffered paint onto albedo (and optional self-emission)."""
        z_arr = np.broadcast_to(np.asarray(z, dtype=np.float32), (H, W))
        col_arr = np.asarray(color, dtype=np.float32)
        if col_arr.ndim == 1:
            col_arr = np.broadcast_to(col_arr[None, None, :], (H, W, 3))
        m = mask & (z_arr >= self.dep)
        if not np.any(m):
            return
        self.dep[m] = z_arr[m]
        self.alb[m] = col_arr[m]
        self.refl[m] = refl
        if emis is not None:
            e_arr = np.asarray(emis, dtype=np.float32)
            if e_arr.ndim == 1:
                e_arr = np.broadcast_to(e_arr[None, None, :], (H, W, 3))
            self.emis_base[m] = e_arr[m]
        else:
            self.emis_base[m] = 0.0

    def dot(
        self,
        x: float,
        y: float,
        color: np.ndarray,
        z: float = 0.5,
        radius: float = 0.85,
    ) -> None:
        """Paint a small circle onto the room grid."""
        m = ((XX - x) ** 2 + (YY - y) ** 2) <= radius * radius
        self.paint(m, color, z)

    def add_light(
        self,
        x: float,
        y: float,
        col: Tuple[float, float, float] | np.ndarray,
        radius: float,
        group: str,
        kind: str = "bulb",
        phase: float | None = None,
        order_key: float | None = None,
        hero: bool = False,
        power: float = 1.0,
    ) -> None:
        """Register a light emitter for sequenced illumination."""
        if phase is None:
            phase = (x * 0.37 + y * 0.61) % 6.28318
        self.lights.append(
            {
                "x": float(x),
                "y": float(y),
                "col": np.asarray(col, dtype=np.float32),
                "radius": float(radius),
                "group": group,
                "kind": kind,
                "phase": float(phase),
                "order_key": float(y * 0.01 + x * 0.001) if order_key is None else float(order_key),
                "hero": hero,
                "power": float(power),
                "t_on": 0.0,
            }
        )

    def candle(
        self,
        cx: float,
        base_y: float,
        h: float,
        half_w: float,
        z: float,
        group: str,
        flicker_phase: float = 0.0,
        flame_col: Tuple[float, float, float] = (1.45, 1.04, 0.38),
        hero: bool = True,
        power: float = 2.4,
    ) -> None:
        """Draw a cylindrical wax candle with dark wick and registered flame."""
        top_y = base_y - h
        m = rect(cx - half_w, top_y, cx + half_w + 0.5, base_y)
        shade = 0.72 + 0.22 * (1.0 - np.abs(XX - cx) / max(half_w + 0.5, 1.0))
        shade *= 0.85 + 0.15 * smooth((YY - top_y) / max(h, 1.0))
        wax = rgb(0.84, 0.76, 0.60)[None, None, :] * shade[:, :, None]
        self.paint(m, wax, z)
        self.dot(cx, top_y - 1.0, rgb(0.15, 0.12, 0.10), z + 0.01, radius=0.75)
        self.add_light(
            cx,
            top_y - 2.3,
            flame_col,
            radius=22.0,
            group=group,
            kind="flame",
            phase=flicker_phase,
            order_key=cx,
            hero=hero,
            power=power,
        )

    def lantern(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        z: float,
        group: str,
        phase: float = 0.0,
    ) -> None:
        """Draw a wrought-iron glass lantern housing an illuminated pillar candle."""
        black = rgb(0.06, 0.06, 0.065)
        cx = 0.5 * (x0 + x1)

        glass = rect(x0 + 1, y0 + 6, x1, y1 - 3)
        m_vis = glass & (z >= self.dep)
        self.alb[m_vis] *= 0.68
        self.dep[m_vis] = z

        ch = max(4.5, (y1 - y0) * 0.42)
        hw = max(1.4, (x1 - x0) * 0.15)
        self.candle(cx, y1 - 3, ch, hw, z + 0.01, group, flicker_phase=phase, hero=True, power=4.2)

        struts = (
            rect(x0, y0 + 5, x0 + 1.5, y1)
            | rect(x1 - 1.0, y0 + 5, x1 + 0.5, y1)
            | rect(cx - 0.5, y0 + 6, cx + 0.5, y1 - 2)
        )
        bars = rect(x0 - 0.5, y1 - 3, x1 + 1.0, y1) | rect(x0 - 0.5, y0 + 5, x1 + 1.0, y0 + 7)
        roof = poly([(x0 - 1.0, y0 + 6.0), (cx, y0), (x1 + 1.5, y0 + 6.0)])
        ring = (np.abs(np.hypot(XX - cx, YY - (y0 - 1.5)) - 2.0) < 0.85) & (YY <= y0 + 1.0)
        self.paint(struts | bars | roof | ring, black, z + 0.02)

    def ornament(self, cx: float, cy: float, r: float, col: np.ndarray, z: float) -> None:
        """Draw a glossy spherical tree bauble with upper-left specular glint."""
        dx = XX - cx
        dy = YY - cy
        ball = (dx * dx + dy * dy) <= r * r
        grad = 0.56 + 0.52 * np.clip(1.0 - np.hypot(dx + 0.35 * r, dy + 0.35 * r) / (1.4 * r), 0.0, 1.0)
        self.paint(ball, col[None, None, :] * grad[:, :, None], z)
        spec = ((dx + 0.32 * r) ** 2 + (dy + 0.35 * r) ** 2) <= (0.28 * r) ** 2
        self.paint(spec & ball, col * 0.4 + rgb(0.75, 0.72, 0.65), z + 0.005)

    def red_bow(self, cx: float, cy: float, scale: float, z: float) -> None:
        """Draw a crisp velvet crimson Christmas ribbon bow."""
        c_dark = rgb(0.45, 0.04, 0.05)
        c_mid = rgb(0.72, 0.07, 0.08)
        s = scale
        left_loop = poly([(cx, cy), (cx - 4.4 * s, cy - 2.6 * s), (cx - 4.6 * s, cy + 1.7 * s)])
        right_loop = poly([(cx, cy), (cx + 4.4 * s, cy - 2.6 * s), (cx + 4.6 * s, cy + 1.7 * s)])
        tail_l = poly([(cx - 0.6 * s, cy), (cx - 3.2 * s, cy + 5.5 * s), (cx - 1.2 * s, cy + 5.8 * s)])
        tail_r = poly([(cx + 0.6 * s, cy), (cx + 3.2 * s, cy + 5.5 * s), (cx + 1.2 * s, cy + 5.8 * s)])
        knot = ((XX - cx) ** 2 + (YY - cy) ** 2) <= (1.45 * s) ** 2
        self.paint(tail_l | tail_r, c_dark, z)
        self.paint(left_loop | right_loop, c_mid, z + 0.005)
        self.paint(knot, rgb(0.86, 0.13, 0.13), z + 0.01)

    # ------------------------------------------------------------------
    # Architectural Shell & Room Elements
    # ------------------------------------------------------------------
    def _build_walls_and_floor(self) -> None:
        wall_grad = 0.96 - 0.08 * smooth((YY - 180.0) / 80.0)
        plaster = rgb(0.56, 0.46, 0.34)[None, None, :] * (
            (0.94 + 0.09 * FBM_PLASTER) * wall_grad
        )[:, :, None]
        self.paint(YY >= 0, plaster, 0.0)

        ceil_col = rgb(0.62, 0.54, 0.43)[None, None, :] * (0.96 + 0.05 * FBM_PLASTER)[:, :, None]
        self.paint(YY < 9, ceil_col, 0.1)

        beam_tex = 0.85 + 0.20 * fbm(XX * 0.20, YY * 1.0, 2)
        beam_col = rgb(0.32, 0.18, 0.10)[None, None, :] * beam_tex[:, :, None]
        self.paint(rect(118, 6, W, 14), beam_col, 0.15)
        self.paint(rect(118, 13, W, 15), rgb(0.18, 0.10, 0.06), 0.14)

        self.paint(rect(120, 215, W, 224), rgb(0.24, 0.15, 0.09), 0.08)

        slope_coord = XX * 0.72 + (YY - 224.0) * 1.08
        plank_idx = np.floor(slope_coord / 7.5)
        seam_d = slope_coord % 7.5
        cross_coord = (YY - 224.0) - XX * 0.42 + hash2(plank_idx, plank_idx * 2.3) * 40.0
        plank_seg = np.floor(cross_coord / 44.0)
        joint_d = cross_coord % 44.0
        seam = (seam_d < 0.95) | (joint_d < 0.85)
        tone = 0.82 + 0.28 * hash2(plank_idx + 5.0, plank_seg + 13.0)
        grain = 0.90 + 0.18 * fbm(slope_coord * 0.14, YY * 0.35, 2)
        wood_col = rgb(0.34, 0.20, 0.10)[None, None, :] * (tone * grain)[:, :, None]
        wood_col[seam] *= 0.45
        self.paint(YY >= 224, wood_col, 0.04)

    def _build_window_and_curtain(self) -> None:
        x0, x1, y0, y1 = 207, W + 4, 28, 178

        casing = rect(x0 - 4, y0 - 4, W, y1 + 4)
        self.paint(casing, rgb(0.22, 0.14, 0.09), 0.05)
        self.paint(rect(x0 - 6, y1, W, y1 + 5), rgb(0.29, 0.18, 0.11), 0.075)

        glass = rect(x0, y0, x1, y1)
        self.window_glass = glass
        sky_t = np.clip((YY - y0) / (y1 - y0), 0.0, 1.0)
        sky = (
            rgb(0.018, 0.038, 0.100)[None, None, :] * (1.0 - sky_t)[:, :, None]
            + rgb(0.070, 0.118, 0.225)[None, None, :] * sky_t[:, :, None]
        )
        sky += rgb(0.04, 0.065, 0.12)[None, None, :] * np.exp(
            -(((XX - 224.0) ** 2 + (YY - 58.0) ** 2) / 1400.0)
        )[:, :, None]
        stars = (CELL_HASH > 0.990) & glass & (YY < 115)
        sky[stars] += rgb(0.22, 0.28, 0.40)

        snow_hill = glass & (YY >= 146 + 4.0 * np.sin(XX * 0.11))
        outdoor_fg = snow_hill.copy()
        sky[snow_hill] = rgb(0.32, 0.42, 0.56)
        for px, py_top, ph in [(213, 108, 46), (221, 118, 38), (231, 100, 56), (238, 120, 36)]:
            f = np.clip((YY - py_top) / ph, 0.0, 1.0)
            pw = 1.0 + 9.0 * f * (0.72 + 0.28 * ((f * 4.5) % 1.0))
            tree_m = glass & (YY >= py_top) & (YY < py_top + ph) & (np.abs(XX - px) < pw)
            outdoor_fg |= tree_m
            sky[tree_m] = rgb(0.025, 0.055, 0.065)
            snow_cap = tree_m & (((f * 4.5) % 1.0) < 0.28) & (CELL_HASH > 0.38)
            sky[snow_cap] = rgb(0.38, 0.48, 0.64)

        self.paint(glass, sky, 0.06, emis=sky * 0.72)

        # Delicate frost corner crystals on upper/lower edges of window panes
        mullion_col = rgb(0.18, 0.11, 0.075)
        mullions = (
            rect(x0, y0, x0 + 2, y1)
            | rect(223, y0, 225, y1)
            | rect(x0, 77, x1, 79)
            | rect(x0, 127, x1, 129)
            | rect(x0, y0, x1, y0 + 2)
            | rect(x0, y1 - 2, x1, y1)
        )
        self.paint(mullions, mullion_col, 0.085)
        self.window_pane_open = glass & (~mullions)
        self.window_sky_only = self.window_pane_open & (~outdoor_fg)

        # Curtain rod & pleated sheer linen drapes behind the tree
        self.paint(rect(173, 12, W, 15), rgb(0.16, 0.11, 0.08), 0.145)
        curtain_x1 = 210.0 + 2.0 * np.sin(YY * 0.05)
        curtain_x0 = 177.0 + 2.5 * np.sin(YY * 0.04 + 1.2)
        curtain_m = (YY >= 14) & (YY < 194) & (XX >= curtain_x0) & (XX < curtain_x1)
        pleat = 0.76 + 0.20 * np.sin((XX - 177.0) * 0.72)
        shade_y = 0.90 + 0.10 * smooth((194.0 - YY) / 140.0)
        linen = rgb(0.72, 0.66, 0.57)[None, None, :] * (pleat * shade_y)[:, :, None]
        self.paint(curtain_m, linen, 0.14)

    def _build_fireplace(self) -> None:
        right_edge = 123.0 + 3.0 * np.sin(YY * 0.23) + 2.5 * (fbm(XX * 0.35, YY * 0.28, 2) - 0.5)
        chimney_m = (XX >= 0) & (XX < right_edge) & (YY >= 0) & (YY < 208)

        sx = XX / 15.5
        sy = YY / 10.0
        stagger = np.where((np.floor(sy) % 2) == 1, 0.45, 0.0)
        cx_i = np.floor(sx + stagger)
        cy_i = np.floor(sy)

        best_d2 = np.full((H, W), 999.0, dtype=np.float32)
        sec_d2 = np.full((H, W), 999.0, dtype=np.float32)
        best_id = np.zeros((H, W), dtype=np.float32)
        px = sx + stagger + 0.17 * (FBM_MED - 0.5)
        py = sy + 0.17 * (FBM_PLASTER - 0.5)
        for dy_cell in (-1, 0, 1):
            for dx_cell in (-1, 0, 1):
                nx = cx_i + dx_cell
                ny = cy_i + dy_cell
                jx = nx + 0.22 + 0.56 * hash2(nx + 3.1, ny + 7.7)
                jy = ny + 0.22 + 0.56 * hash2(nx + 13.4, ny + 2.9)
                d2 = (px - jx) ** 2 + (py - jy) ** 2
                closer = d2 < best_d2
                sec_d2 = np.where(closer, best_d2, np.minimum(sec_d2, d2))
                best_d2 = np.where(closer, d2, best_d2)
                cid = hash2(nx + 19.3, ny + 41.7)
                best_id = np.where(closer, cid, best_id)

        mortar = (np.sqrt(sec_d2) - np.sqrt(best_d2)) < 0.13
        stone_tone = 0.76 + 0.42 * best_id
        grain = 0.88 + 0.22 * FBM_FINE
        warmth = 0.90 + 0.18 * hash2(best_id * 50.0, best_id * 17.0)
        stone_rgb = np.stack(
            [0.42 * stone_tone * warmth, 0.36 * stone_tone, 0.30 * stone_tone], axis=-1
        ) * grain[:, :, None]
        stone_rgb[mortar] = rgb(0.13, 0.10, 0.08)
        self.paint(chimney_m, stone_rgb, 0.12)

        fb = rect(22, 132, 96, 207)
        self.firebox_interior = fb
        brick_row = np.floor(YY / 5.0)
        brick_x = (XX + (brick_row % 2) * 5.0) % 10.0
        brick_seam = ((YY % 5.0) < 0.85) | (brick_x < 0.85)
        brick_var = 0.76 + 0.34 * hash2(brick_row, np.floor((XX + (brick_row % 2) * 5.0) / 10.0))
        soot = 0.32 + 0.54 * smooth((YY - 130.0) / 76.0)
        soot *= 0.68 + 0.32 * (1.0 - np.abs(XX - 59.0) / 40.0)
        brick_col = rgb(0.26, 0.12, 0.08)[None, None, :] * (brick_var * soot)[:, :, None]
        brick_col[brick_seam] = rgb(0.05, 0.035, 0.035)
        self.paint(fb, brick_col, 0.13)

        grate = (
            rect(32, 201, 86, 203)
            | rect(36, 196, 38, 207)
            | rect(48, 196, 50, 207)
            | rect(70, 196, 72, 207)
            | rect(80, 196, 82, 207)
        )
        log1 = poly([(33, 202), (36, 193), (72, 192), (74, 200)])
        log2 = poly([(52, 203), (54, 193), (86, 195), (84, 204)])
        log3 = poly([(40, 204), (44, 197), (78, 198), (76, 205)])
        bark = 0.74 + 0.34 * FBM_FINE
        self.paint(log1 | log2 | log3, rgb(0.16, 0.09, 0.05)[None, None, :] * bark[:, :, None], 0.16)
        self.paint(grate, rgb(0.06, 0.06, 0.07), 0.17)

        hearth = rect(15, 207, 137, 224)
        hsx = XX / 11.0
        hsy = YY / 6.0
        hmortar = ((hsx + (np.floor(hsy) % 2) * 0.5) % 1.0 < 0.10) | ((hsy % 1.0) < 0.14)
        htone = 0.80 + 0.32 * hash2(np.floor(hsx), np.floor(hsy))
        hearth_col = rgb(0.40, 0.33, 0.27)[None, None, :] * (htone * (0.90 + 0.16 * FBM_FINE))[:, :, None]
        hearth_col[YY >= 219] *= 0.72
        hearth_col[hmortar] = rgb(0.13, 0.10, 0.08)
        self.paint(hearth, hearth_col, 0.20)

        mantel_top = rect(0, 104, 128, 111)
        mantel_trim = rect(0, 111, 125, 116)
        bracket_l = poly([(8, 116), (20, 116), (17, 127), (8, 123)])
        bracket_r = poly([(104, 116), (116, 116), (116, 123), (107, 127)])
        mgrain = 0.88 + 0.20 * fbm(XX * 0.16, YY * 0.65, 2)
        wood_m = rgb(0.29, 0.15, 0.08)[None, None, :] * mgrain[:, :, None]
        self.paint(mantel_top, wood_m, 0.22)
        self.paint(mantel_trim | bracket_l | bracket_r, wood_m * 0.80, 0.215)

    def _build_furniture_and_rug(self) -> None:
        du = (XX - 156.0) / 116.0
        dv = (YY - 294.0) / 64.0
        rad = np.hypot(du, dv)
        rug_m = (rad <= 1.0) & (YY >= 229)
        melange = 0.80 + 0.24 * FBM_FINE + 0.10 * (CELL_HASH - 0.5)
        rim = (rad >= 0.945) & (rad <= 1.0)
        rug_col = rgb(0.38, 0.32, 0.26)[None, None, :] * melange[:, :, None]
        rug_col[rim] = rgb(0.24, 0.19, 0.14) * (0.90 + 0.15 * (CELL_HASH[rim, None] - 0.5))
        self.paint(rug_m, rug_col, 0.09)

        fy = np.clip((YY - 208.0) / 58.0, 0.0, 1.0)
        pouf_edge = 17.0 + 10.5 * np.sin(fy * math.pi * 0.78) + 2.2 * (FBM_MED - 0.5)
        chair_m = (XX >= 0) & (XX < pouf_edge) & (YY >= 211) & (YY < 270)
        edge_sh = 0.58 + 0.40 * smooth((pouf_edge - XX) / 10.0)
        knit_tex = (0.76 + 0.28 * FBM_FINE + 0.16 * (CELL_HASH - 0.5)) * edge_sh
        self.paint(chair_m, rgb(0.24, 0.20, 0.17)[None, None, :] * knit_tex[:, :, None], 0.26)

        plaid_m = poly([(0, 255), (30, 260), (45, 290), (0, 290)])
        u = (XX * 0.72 + YY * 0.68) % 13.0
        v = (-XX * 0.68 + YY * 0.72 + 300.0) % 13.0
        stripe_r = (u < 5.5) | (v < 5.5)
        stripe_g = ((u >= 7.5) & (u < 11.0)) | ((v >= 7.5) & (v < 11.0))
        gold_thread = (np.abs(u - 6.5) < 0.65) | (np.abs(v - 6.5) < 0.65)
        plaid = np.full((H, W, 3), rgb(0.06, 0.15, 0.08), dtype=np.float32)
        plaid[stripe_r] = rgb(0.42, 0.06, 0.07)
        plaid[stripe_r & stripe_g] = rgb(0.18, 0.08, 0.06)
        plaid[gold_thread] = rgb(0.55, 0.42, 0.16)
        shade = 0.68 + 0.24 * smooth((46.0 - XX) / 46.0)
        self.paint(plaid_m, plaid * shade[:, :, None], 0.45)

    def _build_wreath(self) -> None:
        cx, cy = 60.0, 47.0
        r = np.hypot(XX - cx, YY - cy)
        ang = np.arctan2(YY - cy, XX - cx)
        edge = 3.5 * (fbm(np.cos(ang) * 4.0 + 9.0, np.sin(ang) * 4.0 + 9.0, 3) - 0.5)
        ring = (r > 13.0 + edge) & (r < 31.0 + edge * 1.4)

        needles = rgb(0.04, 0.14, 0.065)[None, None, :] + (
            rgb(0.10, 0.20, 0.09)[None, None, :] * smooth((FBM_FINE - 0.25) / 0.48)[:, :, None]
        )
        inner_sh = 0.72 + 0.30 * smooth((r - 13.0) / 8.0)
        self.paint(ring, needles * inner_sh[:, :, None], 0.20)

        for i in range(18):
            a = i * (2.0 * math.pi / 18.0) + 0.15
            rr = 21.0 + 3.4 * math.sin(i * 2.3)
            bx, by = cx + rr * math.cos(a), cy + rr * math.sin(a)
            self.dot(bx, by, rgb(0.64, 0.05, 0.06), 0.21, radius=1.25)
            if i % 3 == 0:
                self.dot(bx + 1.5, by + 1.0, rgb(0.68, 0.06, 0.07), 0.21, radius=1.0)
        for i in range(7):
            a = i * (2.0 * math.pi / 7.0) + 0.55
            px, py = cx + 21.0 * math.cos(a), cy + 21.0 * math.sin(a)
            self.dot(px, py, rgb(0.32, 0.18, 0.09), 0.208, radius=2.1)

        bow_l = poly([(60, 17), (47, 10), (44, 21), (59, 20)])
        bow_r = poly([(60, 17), (73, 10), (76, 21), (61, 20)])
        knot = ((XX - 60.0) ** 2 + (YY - 17.5) ** 2) <= 4.0**2
        tail_l = poly([(59, 19), (53, 55), (57, 56), (61, 20)])
        tail_r = poly([(61, 19), (67, 55), (63, 56), (59, 20)])
        self.paint(tail_l | tail_r, rgb(0.55, 0.045, 0.055), 0.215)
        self.paint(bow_l | bow_r, rgb(0.70, 0.065, 0.075), 0.222)
        self.paint(knot, rgb(0.84, 0.11, 0.11), 0.226)

        for i in range(40):
            t_ang = i * (2.0 * math.pi / 40.0) - math.pi / 2.0
            rr = 22.0 + 4.4 * math.sin(i * 3.1)
            lx = cx + rr * math.cos(t_ang)
            ly = cy + rr * math.sin(t_ang)
            self.add_light(
                lx,
                ly,
                (1.32, 1.04, 0.54),
                radius=11.0,
                group="wreath",
                kind="bulb",
                order_key=i,
                hero=(i % 4 == 0),
                power=1.15,
            )

    def _build_garland_and_stockings(self) -> None:
        top = 103.5 + 2.0 * np.sin(XX * 0.21)
        bottom = 117.5 + 3.0 * np.sin(XX * 0.13 + 1.0)
        main_m = (XX < 134) & (YY >= top - 1.5 * (FBM_FINE - 0.5)) & (YY <= bottom + 2.0 * (FBM_FINE - 0.5))

        spill_x = 128.0 + 3.0 * np.sin(YY * 0.22)
        spill_w = 6.5 - 0.12 * np.maximum(YY - 110.0, 0.0)
        spill_m = (YY >= 106) & (YY < 142) & (np.abs(XX - spill_x) < spill_w + 1.5 * (FBM_FINE - 0.5))

        g_mask = main_m | spill_m
        g_col = rgb(0.035, 0.13, 0.06)[None, None, :] + (
            rgb(0.09, 0.19, 0.08)[None, None, :] * smooth((FBM_FINE - 0.25) / 0.5)[:, :, None]
        )
        self.paint(g_mask, g_col, 0.28)

        for gx in range(8, 128, 11):
            gy = 111.0 + 2.0 * math.sin(gx * 0.19)
            self.dot(gx, gy, rgb(0.64, 0.055, 0.065), 0.285, radius=1.2)
            if gx % 22 == 8:
                self.dot(gx + 5, gy + 1.2, rgb(0.32, 0.18, 0.09), 0.284, radius=1.9)

        g_idx = 0
        for gx in np.linspace(4, 130, 36):
            gy = 109.5 + 2.4 * math.sin(gx * 0.21) + 2.2 * math.cos(gx * 0.49)
            self.add_light(
                gx,
                gy,
                (1.18, 0.94, 0.50),
                radius=9.5,
                group="garland",
                kind="bulb",
                order_key=g_idx,
                power=0.85,
            )
            g_idx += 1
        for gy in np.linspace(116, 139, 7):
            gx = 128.0 + 2.0 * math.sin(gy * 0.25)
            self.add_light(
                gx,
                gy,
                (1.18, 0.94, 0.50),
                radius=9.5,
                group="garland",
                kind="bulb",
                order_key=g_idx,
                power=0.85,
            )
            g_idx += 1

        self.stockings_specs = [
            self._make_stocking_patch(anchor_x=34, anchor_y=113, phase=0.0, dir_toe=-1.0, has_candy=True),
            self._make_stocking_patch(anchor_x=61, anchor_y=113, phase=2.1, dir_toe=-1.0, has_candy=False),
        ]

    def _make_stocking_patch(
        self, anchor_x: int, anchor_y: int, phase: float, dir_toe: float, has_candy: bool = False
    ) -> dict:
        pw, ph = 38, 52
        px0 = anchor_x - 19
        py0 = anchor_y - 4
        yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
        lx = xx - 19.0
        ly = yy - 4.0

        col = np.zeros((ph, pw, 3), dtype=np.float32)
        alpha = np.zeros((ph, pw), dtype=bool)

        leg = (ly >= 6.0) & (ly < 34.0) & (np.abs(lx) < 5.6)
        ankle_center_x = 4.2 * dir_toe
        foot = (((lx - ankle_center_x) / 9.2) ** 2 + ((ly - 35.0) / 5.8) ** 2) <= 1.0
        heel = ((lx - 1.5 * dir_toe) ** 2 + (ly - 34.0) ** 2) <= 5.5**2
        sock = leg | foot | heel
        knit = 0.85 + 0.14 * np.sin(lx * 2.1) * np.sin(ly * 1.9) + 0.12 * (
            1.0 - np.abs(lx) / 9.0
        )
        col[sock] = rgb(0.64, 0.07, 0.08)[None, :] * knit[sock, None]
        alpha |= sock

        sf_cx, sf_cy = 0.0, 20.0
        sf_m = (
            (np.abs(lx - sf_cx) < 0.7) & (np.abs(ly - sf_cy) < 3.6)
            | (np.abs(ly - sf_cy) < 0.7) & (np.abs(lx - sf_cx) < 3.6)
            | ((np.abs((lx - sf_cx) - (ly - sf_cy)) < 0.75) & (np.hypot(lx - sf_cx, ly - sf_cy) < 3.2))
            | ((np.abs((lx - sf_cx) + (ly - sf_cy)) < 0.75) & (np.hypot(lx - sf_cx, ly - sf_cy) < 3.2))
        )
        col[sf_m & sock] = rgb(0.92, 0.89, 0.83)

        for dx, dy in [(2.0, 32.0), (-2.5, 34.5), (-7.5, 35.5), (-4.5, 31.5), (2.5, 36.5)]:
            dm = ((lx + dx * dir_toe) ** 2 + (ly - dy) ** 2) <= 0.85
            col[dm & sock] = rgb(0.92, 0.89, 0.83)

        cuff = (ly >= 0.0) & (ly < 8.5 + 1.1 * np.sin(lx * 0.9)) & (np.abs(lx) < 7.2)
        fluff = 0.86 + 0.15 * np.cos(lx * 1.4) + 0.10 * np.sin(ly * 1.7)
        col[cuff] = rgb(0.90, 0.83, 0.72)[None, :] * fluff[cuff, None]
        alpha |= cuff

        # Candy cane peeking sideways below the garland along left stocking cuff
        if has_candy:
            hook = (ly < 7.5) & (np.abs(np.hypot(lx - 7.8, ly - 7.2) - 2.2) < 0.95)
            stem = (np.abs(lx - 5.6) < 0.95) & (ly >= 7.0) & (ly <= 14.5)
            candy = hook | stem
            stripe = ((lx + ly * 1.1) % 2.2) < 1.1
            col[candy] = np.where(stripe[candy, None], rgb(0.92, 0.14, 0.14), rgb(0.96, 0.95, 0.92))
            alpha |= candy

        return {
            "x0": px0,
            "y0": py0,
            "pw": pw,
            "ph": ph,
            "pin": (4.0, 19.0),
            "col": col,
            "alpha": alpha.astype(np.float32),
            "phase": phase,
            "z": 0.255,
        }

    def _build_lanterns_and_candles(self) -> None:
        self.lantern(9, 58, 29, 104, 0.28, "lanterns", phase=0.2)
        self.lantern(105, 73, 123, 104, 0.28, "lanterns", phase=1.7)
        self.lantern(110, 182, 124, 214, 0.32, "lanterns", phase=3.1)

        self.candle(35.0, 104.0, 22.0, 2.2, 0.28, "candles", flicker_phase=0.8, power=3.2)
        self.candle(43.0, 104.0, 15.0, 2.0, 0.28, "candles", flicker_phase=2.4, power=2.6)

        deer = (
            poly([(76, 98), (85, 96), (87, 104), (84, 104), (83, 100), (79, 100), (78, 104), (75, 104)])
            | poly([(84, 96), (86, 89), (89, 89), (86, 97)])
        )
        self.paint(deer, rgb(0.58, 0.44, 0.30), 0.276)

        cone = poly([(94, 104), (99, 82), (104, 104)])
        self.paint(cone, rgb(0.28, 0.21, 0.10), 0.275)
        for k, (kx, ky) in enumerate([(99, 84), (97, 90), (101, 91), (96, 97), (100, 96), (102, 101)]):
            self.add_light(
                kx,
                ky,
                (1.25, 0.96, 0.42),
                radius=7.0,
                group="candles",
                kind="bulb",
                order_key=90 + k,
                power=0.85,
            )

        self.candle(178.0, 223.0, 7.5, 1.5, 0.35, "candles", flicker_phase=4.1, power=2.0)

    def _build_main_tree_and_presents(self) -> None:
        cx, top, base = 172.0, 44.0, 197.0
        tiers = 7.0

        self.paint(rect(167, 194, 177, 211), rgb(0.20, 0.11, 0.06), 0.16)

        in_y = (YY >= top) & (YY < base)
        f = np.clip((YY - top) / (base - top), 0.0, 1.0)
        frac = (f * tiers) % 1.0
        hw = 3.0 + 55.0 * (f ** 0.9)
        hw = (
            hw * (0.80 + 0.20 * frac)
            + 6.0 * (FBM_MED - 0.5)
            + 3.0 * (CELL_HASH - 0.5)
        )
        dist_x = np.abs(XX - cx)
        scallop = 1.8 * np.sin(dist_x * 0.85 + np.floor(f * tiers) * 1.9) * smooth((frac - 0.55) / 0.45)
        tree_m = in_y & (dist_x < hw + scallop)

        roundness = np.clip(dist_x / np.maximum(hw, 1.0), 0.0, 1.0)
        needles = rgb(0.020, 0.088, 0.042)[None, None, :] + (
            rgb(0.065, 0.165, 0.070)[None, None, :] * smooth((FBM_FINE - 0.22) / 0.52)[:, :, None]
        )
        tier_shade = 0.70 + 0.32 * frac - 0.14 * roundness
        z_tree = 0.25 - 0.08 * roundness
        self.paint(tree_m, needles * tier_shade[:, :, None], z_tree)

        rng = np.random.default_rng(20251225)
        red_b = rgb(0.68, 0.07, 0.08)
        gold_b = rgb(0.78, 0.58, 0.16)
        cream_b = rgb(0.86, 0.82, 0.74)

        for idx in range(34):
            yf = 0.12 + 0.82 * (idx / 34.0) + rng.uniform(-0.02, 0.02)
            yf = float(np.clip(yf, 0.08, 0.95))
            yy = top + yf * (base - top)
            max_hw = (3.0 + 55.0 * (yf ** 0.9)) * 0.78
            xx = cx + rng.uniform(-max_hw, max_hw)
            bcol = red_b if idx % 3 != 1 else gold_b
            self.ornament(xx, yy, rng.uniform(2.0, 2.9), bcol, 0.258)

        for bx, by, sc in [
            (172, 62, 0.85),
            (160, 86, 0.95),
            (184, 88, 0.95),
            (151, 114, 1.05),
            (174, 118, 1.0),
            (196, 122, 1.0),
            (142, 146, 1.1),
            (166, 152, 1.05),
            (195, 149, 1.05),
            (156, 178, 1.1),
            (186, 177, 1.1),
        ]:
            self.red_bow(bx, by, sc, 0.262)

        for sx, sy in [(166, 76), (181, 102), (160, 134), (188, 162), (138, 172), (206, 168)]:
            sm = (
                ((np.abs(XX - sx) < 0.7) & (np.abs(YY - sy) < 3.0))
                | ((np.abs(YY - sy) < 0.7) & (np.abs(XX - sx) < 3.0))
                | ((np.abs((XX - sx) - (YY - sy)) < 0.75) & (np.hypot(XX - sx, YY - sy) < 2.6))
                | ((np.abs((XX - sx) + (YY - sy)) < 0.75) & (np.hypot(XX - sx, YY - sy) < 2.6))
            )
            self.paint(sm, cream_b, 0.261)

        light_order = 0
        strands = 6
        for s_idx in range(strands):
            f_start = 0.05 + s_idx * 0.145
            f_end = min(0.96, f_start + 0.17)
            n_bulbs = 12 + s_idx * 4
            for k in range(n_bulbs):
                u = k / max(n_bulbs - 1, 1)
                f_val = f_start + (f_end - f_start) * u + 0.025 * math.sin(u * math.pi)
                span = (3.0 + 55.0 * (f_val ** 0.9)) * 0.90
                direction = 1.0 if s_idx % 2 == 0 else -1.0
                lx = cx + direction * (-span + 2.0 * span * u)
                ly = top + f_val * (base - top) + 2.4 * math.sin(u * math.pi)
                warm = (1.28, 1.05, 0.56) if (k + s_idx) % 4 != 0 else (1.35, 0.85, 0.36)
                self.add_light(
                    lx,
                    ly,
                    warm,
                    radius=10.0,
                    group="tree lights",
                    kind="bulb",
                    order_key=light_order,
                    power=0.65,
                )
                light_order += 1

        for k in range(36):
            yf = 0.12 + 0.82 * (k / 35.0)
            yy = top + yf * (base - top)
            max_hw = (3.0 + 55.0 * (yf ** 0.9)) * 0.72
            lx = cx + math.sin(k * 2.35) * max_hw
            self.add_light(
                lx,
                yy,
                (1.24, 1.02, 0.52),
                radius=9.5,
                group="tree lights",
                kind="bulb",
                order_key=light_order,
                power=0.55,
            )
            light_order += 1

        star_cx, star_cy = 172.0, 36.5
        star_pts = []
        for i in range(10):
            ang = -math.pi / 2.0 + i * (math.pi / 5.0)
            rr = 8.4 if i % 2 == 0 else 3.6
            star_pts.append((star_cx + rr * math.cos(ang), star_cy + rr * math.sin(ang)))
        star_m = poly(star_pts)
        self.paint(star_m, rgb(0.95, 0.78, 0.24), 0.27)
        self._star_mask = star_m
        self.add_light(
            star_cx,
            star_cy,
            (1.90, 1.48, 0.62),
            radius=32.0,
            group="the star",
            kind="star",
            order_key=0.0,
            hero=True,
            power=3.8,
        )

        self._gift_box(124, 198, 140, 214, rgb(0.16, 0.34, 0.20), rgb(0.80, 0.64, 0.22), 0.27)
        self._gift_box(137, 193, 159, 217, rgb(0.64, 0.08, 0.10), rgb(0.90, 0.85, 0.72), 0.29)
        self._gift_box(143, 182, 157, 194, rgb(0.82, 0.77, 0.67), rgb(0.66, 0.08, 0.09), 0.295)
        self._gift_box(159, 196, 185, 220, rgb(0.86, 0.81, 0.72), rgb(0.68, 0.08, 0.09), 0.31)
        self._gift_box(184, 192, 207, 217, rgb(0.62, 0.08, 0.10), rgb(0.82, 0.66, 0.24), 0.30)
        self._gift_box(204, 198, 224, 218, rgb(0.84, 0.79, 0.70), rgb(0.64, 0.08, 0.10), 0.285)
        self._gift_box(170, 208, 192, 223, rgb(0.56, 0.08, 0.09), rgb(0.86, 0.80, 0.66), 0.33)

    def _gift_box(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        box_col: np.ndarray,
        rib_col: np.ndarray,
        z: float,
    ) -> None:
        box = rect(x0, y0, x1, y1)
        shade = 0.86 + 0.16 * smooth((y1 - YY) / max(y1 - y0, 1.0)) - 0.10 * smooth(
            (XX - x0) / max(x1 - x0, 1.0)
        )
        self.paint(box, box_col[None, None, :] * shade[:, :, None], z)
        self.paint(rect(x0, y0 + 3, x1, y0 + 4.5), box_col * 0.56, z + 0.002)
        mx = 0.5 * (x0 + x1)
        my = 0.5 * (y0 + y1)
        rib = (rect(mx - 1.2, y0, mx + 1.2, y1) | rect(x0, my - 1.0, x1, my + 1.0)) & box
        self.paint(rib, rib_col, z + 0.005)
        bow = ((np.abs(XX - (mx - 1.8)) < 1.6) & (np.abs(YY - (y0 - 1.0)) < 1.4)) | (
            (np.abs(XX - (mx + 1.8)) < 1.6) & (np.abs(YY - (y0 - 1.0)) < 1.4)
        )
        self.paint(bow, rib_col * 1.05, z + 0.008)

    def _build_little_tree(self) -> None:
        cx, top, base = 12.0, 154.0, 210.0
        in_y = (YY >= top) & (YY < base)
        f = np.clip((YY - top) / (base - top), 0.0, 1.0)
        hw = 1.0 + 14.5 * f * (0.80 + 0.20 * ((f * 5.0) % 1.0)) + 2.6 * (FBM_MED - 0.5)
        m_tree = in_y & (np.abs(XX - cx) < hw)
        needles = rgb(0.022, 0.095, 0.045)[None, None, :] + (
            rgb(0.075, 0.18, 0.075)[None, None, :] * smooth((FBM_FINE - 0.25) / 0.5)[:, :, None]
        )
        self.paint(m_tree, needles, 0.30)

        self.paint(rect(6, 209, 19, 218), rgb(0.40, 0.23, 0.13), 0.31)
        for idx in range(18):
            yf = 0.08 + 0.84 * (idx / 17.0)
            yy = top + yf * (base - top)
            max_hw = max(1.0, (1.0 + 13.0 * yf) * 0.72)
            lx = cx + math.sin(idx * 2.1) * max_hw
            col = (1.18, 0.34, 0.18) if idx % 3 == 0 else (1.22, 0.92, 0.40)
            self.add_light(
                lx,
                yy,
                col,
                radius=8.5,
                group="little trees",
                kind="bulb",
                order_key=idx,
                power=0.80,
            )

    def _build_festive_lights(self) -> None:
        xs = [118, 146, 174, 202, 230, 246]
        r_idx = 0
        for a, b in zip(xs[:-1], xs[1:]):
            n_seg = 11
            for k in range(n_seg):
                u = (k + 0.5) / n_seg
                lx = a + (b - a) * u
                ly = 14.0 + 7.4 * math.sin(u * math.pi)
                if lx < W:
                    self.dot(lx, ly - 0.8, rgb(0.10, 0.08, 0.07), 0.24, radius=0.65)
                    col = (1.24, 0.22, 0.12) if (k % 2 == 0) else (1.28, 0.88, 0.38)
                    self.add_light(
                        lx,
                        ly,
                        col,
                        radius=10.5,
                        group="red lights",
                        kind="bulb",
                        order_key=r_idx,
                        power=0.75,
                    )
                    r_idx += 1

        strands = ((211, 96), (217, 124), (223, 104), (230, 130), (236, 98))
        s_idx = 0
        for k, (sx_base, length) in enumerate(strands):
            end_y = min(172, 13 + length)
            ys = np.arange(14.0, float(end_y), 0.7)
            for yw in ys:
                xw = sx_base + 0.6 * math.sin(yw * 0.07 + k)
                self.dot(xw, yw, rgb(0.28, 0.25, 0.18), 0.145, radius=0.55)
            for yb in np.arange(26.0, float(end_y - 6.0), 15.0):
                xb = sx_base + 0.6 * math.sin(yb * 0.07 + k)
                self.add_light(
                    xb,
                    yb,
                    (1.26, 1.02, 0.46),
                    radius=9.0,
                    group="hanging stars",
                    kind="bulb",
                    order_key=s_idx,
                    power=0.70,
                )
                s_idx += 1
            tip_x = sx_base + 0.6 * math.sin(end_y * 0.07 + k)
            tip_pts = []
            for i in range(10):
                ang = -math.pi / 2.0 + i * (math.pi / 5.0)
                rr = 2.9 if i % 2 == 0 else 1.2
                tip_pts.append((tip_x + rr * math.cos(ang), end_y + rr * math.sin(ang)))
            self.paint(poly(tip_pts), rgb(0.92, 0.75, 0.26), 0.15)
            self.add_light(
                tip_x,
                end_y,
                (1.48, 1.18, 0.50),
                radius=13.0,
                group="hanging stars",
                kind="star",
                order_key=s_idx,
                hero=True,
                power=1.10,
            )
            s_idx += 1

    def _build_sleeping_cat_and_mug(self) -> None:
        """Paint a cozy steaming cocoa mug on the hearth and a sleeping tabby cat on the rug."""
        # Steaming festive red cocoa mug sitting cleanly on hearth flagstone beside lantern
        mug_body = rect(101, 205, 107, 212)
        mug_handle = (np.abs(np.hypot(XX - 107.2, YY - 208.5) - 1.8) < 0.75) & (XX >= 106.5)
        self.paint(mug_body, rgb(0.72, 0.10, 0.11), 0.34)
        self.paint(rect(101, 204, 107, 205.5), rgb(0.94, 0.90, 0.84), 0.345)
        self.paint(mug_handle, rgb(0.82, 0.18, 0.16), 0.335)

        # Cozy sleeping ginger tabby cat curled on the hearth rug (centered ~121, 240)
        cat_cx, cat_cy = 121.0, 240.0
        # Soft drop shadow underneath curled body
        sh_m = (((XX - cat_cx) / 10.5) ** 2 + ((YY - (cat_cy + 1.5)) / 5.2) ** 2) <= 1.0
        m_sh = sh_m & (0.29 >= self.dep)
        self.alb[m_sh] *= 0.62

        # Curled body + head + pointed tabby ears + wrapped tail
        body_m = (((XX - (cat_cx + 1.2)) / 8.5) ** 2 + ((YY - cat_cy) / 4.8) ** 2) <= 1.0
        head_m = (((XX - (cat_cx - 5.2)) / 4.2) ** 2 + ((YY - (cat_cy - 1.4)) / 3.6) ** 2) <= 1.0
        ear_l = poly([(112, 237), (113, 233), (115, 236)])
        ear_r = poly([(116, 236), (118, 232), (119, 236)])
        tail_m = (
            (np.abs(np.hypot(XX - (cat_cx + 2.5), YY - (cat_cy + 1.2)) - 5.4) < 1.35)
            & (YY >= cat_cy - 1.0)
            & (XX >= cat_cx - 2.0)
        )
        cat_m = body_m | head_m | ear_l | ear_r | tail_m

        fur_base = rgb(0.76, 0.44, 0.19)
        stripes = 0.78 + 0.24 * np.sin((XX - cat_cx) * 0.95 + (YY - cat_cy) * 0.5)
        shade = 0.78 + 0.28 * smooth((cat_cy + 3.0 - YY) / 7.0)
        fur_col = fur_base[None, None, :] * (stripes * shade)[:, :, None]
        # Creamy chest bib / paw tips & cute dark closed sleepy eyes
        bib = (((XX - (cat_cx - 5.4)) / 2.2) ** 2 + ((YY - (cat_cy + 0.8)) / 1.4) ** 2) <= 1.0
        fur_col[bib] = rgb(0.92, 0.85, 0.74)
        self.paint(cat_m, fur_col, 0.305)
        self.dot(cat_cx - 6.6, cat_cy - 1.2, rgb(0.16, 0.08, 0.05), 0.31, radius=0.6)
        self.dot(cat_cx - 4.4, cat_cy - 1.1, rgb(0.16, 0.08, 0.05), 0.31, radius=0.6)
        self.dot(cat_cx - 5.6, cat_cy - 0.3, rgb(0.84, 0.46, 0.46), 0.31, radius=0.55)

        self._cat_hit_center = (cat_cx, cat_cy)

    def _build_greeting_overlay(self) -> None:
        """Precompute per-character serif bitmap cutouts for the animated greeting."""
        from PIL import ImageFont

        font_m = font_c = None
        for fname in ("georgiab.ttf", "timesbd.ttf", "cambriab.ttf", "arialbd.ttf"):
            try:
                fpath = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", fname)
                if os.path.exists(fpath):
                    font_m = ImageFont.truetype(fpath, 12)
                    font_c = ImageFont.truetype(fpath, 14)
                    break
            except Exception:
                pass

        self._greet_glyphs: List[dict] = []
        cx_center = 144
        lines = [
            ("M E R R Y", 249, font_m, 1),
            ("CHRISTMAS", 264, font_c, 2),
        ]
        for idx_line, (text, y_top, fnt, fallback_s) in enumerate(lines):
            if fnt is not None:
                # Render entire tracked string on scratch RGBA image cleanly, clip per glyph
                tmp = Image.new("L", (W, 30), 0)
                dr = ImageDraw.Draw(tmp)
                bbox = dr.textbbox((0, 0), text, font=fnt)
                tw = bbox[2] - bbox[0]
                x_cursor = cx_center - tw // 2 - bbox[0]
                # Walk each non-space character cleanly using cumulative advance
                prev_sub = ""
                for ch in text:
                    cur_sub = prev_sub + ch
                    if ch != " ":
                        sb = dr.textbbox((0, 0), prev_sub, font=fnt) if prev_sub else (0, 0, 0, 0)
                        adv = (sb[2] - sb[0]) if prev_sub else 0
                        g_img = Image.new("L", (24, 24), 0)
                        ImageDraw.Draw(g_img).text((2, 2), ch, fill=255, font=fnt)
                        arr = np.asarray(g_img, dtype=np.float32) / 255.0
                        nz_y, nz_x = np.nonzero(arr > 0.12)
                        if len(nz_y) > 0:
                            r0, r1 = int(nz_y.min()), int(nz_y.max()) + 1
                            c0, c1 = int(nz_x.min()), int(nz_x.max()) + 1
                            cut = np.clip(arr[r0:r1, c0:c1] * 1.15, 0.0, 1.0)
                            gx = x_cursor + adv + (c0 - 2)
                            gy = y_top + (r0 - 2)
                            self._greet_glyphs.append(
                                {
                                    "x0": int(gx),
                                    "y0": int(gy),
                                    "mask": cut,
                                    "idx": len(self._greet_glyphs),
                                    "line": idx_line,
                                }
                            )
                    prev_sub = cur_sub
            else:
                # Crisp procedural 5x7 fallback
                chars = [c for c in text if c != " "]
                step_x = 6 * fallback_s + 2
                tot_w = len(chars) * step_x - 2
                x0_base = cx_center - tot_w // 2
                for k, ch in enumerate(chars):
                    pat = _FONT_5X7.get(ch)
                    if not pat:
                        continue
                    arr = np.zeros((7 * fallback_s, 5 * fallback_s), dtype=np.float32)
                    for rr, row_s in enumerate(pat):
                        for cc, sym in enumerate(row_s):
                            if sym == "#":
                                arr[rr * fallback_s : (rr + 1) * fallback_s, cc * fallback_s : (cc + 1) * fallback_s] = 1.0
                    self._greet_glyphs.append(
                        {
                            "x0": x0_base + k * step_x,
                            "y0": y_top,
                            "mask": arr,
                            "idx": len(self._greet_glyphs),
                            "line": idx_line,
                        }
                    )

    # ------------------------------------------------------------------
    # Choreography Assignment & Pre-indexing
    # ------------------------------------------------------------------
    def _assign_choreography(self) -> None:
        by_group: Dict[str, List[dict]] = {}
        for lt in self.lights:
            by_group.setdefault(lt["group"], []).append(lt)

        for grp, (t0, t1) in GROUP_WINDOWS.items():
            items = sorted(by_group.get(grp, []), key=lambda item: item["order_key"])
            n = len(items)
            if n == 0:
                continue
            span = max(0.05, (t1 - t0) * 0.85)
            for idx, lt in enumerate(items):
                frac = idx / max(n - 1, 1) if n > 1 else 0.0
                lt["t_on"] = t0 + span * frac

    def _prepare_light_arrays(self) -> None:
        n = len(self.lights)
        self.lt_xi = np.array([int(np.clip(round(lt["x"]), 0, W - 1)) for lt in self.lights], dtype=np.int32)
        self.lt_yi = np.array([int(np.clip(round(lt["y"]), 0, H - 1)) for lt in self.lights], dtype=np.int32)
        self.lt_xi2 = np.clip(self.lt_xi // 2, 0, W2 - 1)
        self.lt_yi2 = np.clip(self.lt_yi // 2, 0, H2 - 1)
        self.lt_xi4 = np.clip(self.lt_xi // 4, 0, W4 - 1)
        self.lt_yi4 = np.clip(self.lt_yi // 4, 0, H4 - 1)

        base_cols = np.array([lt["col"] for lt in self.lights], dtype=np.float32)
        self.lt_col_gold = base_cols

        # Precompute Festival Multicolor, Winter Frost, and Candy Cane palette variants
        fest_cols = base_cols.copy()
        frost_cols = base_cols.copy()
        candy_cols = base_cols.copy()
        for i, lt in enumerate(self.lights):
            grp = lt["group"]
            if lt["kind"] == "bulb" and grp in ("tree lights", "garland", "wreath", "little trees", "red lights"):
                fest_cols[i] = FESTIVAL_COLORS[(i * 7 + (1 if grp == "red lights" else 0)) % len(FESTIVAL_COLORS)]
                frost_cols[i] = np.array([0.82, 1.18, 1.52], dtype=np.float32) if i % 3 == 0 else np.array([1.28, 1.32, 1.40], dtype=np.float32)
                candy_cols[i] = np.array([1.65, 0.20, 0.22], dtype=np.float32) if i % 2 == 0 else np.array([1.52, 1.48, 1.42], dtype=np.float32)
            elif lt["kind"] == "star":
                frost_cols[i] = np.array([1.45, 1.58, 1.85], dtype=np.float32)
                candy_cols[i] = np.array([1.75, 0.35, 0.35], dtype=np.float32)
        self.lt_palettes = (self.lt_col_gold, fest_cols, frost_cols, candy_cols)
        self.lt_order_norm = np.array([lt["order_key"] for lt in self.lights], dtype=np.float32)

        self.lt_power = np.array([lt["power"] for lt in self.lights], dtype=np.float32)
        self.lt_ton = np.array([lt["t_on"] for lt in self.lights], dtype=np.float32)
        self.lt_phase = np.array([lt["phase"] for lt in self.lights], dtype=np.float32)
        self.lt_is_flame = np.array([lt["kind"] == "flame" for lt in self.lights], dtype=bool)
        self.lt_is_star = np.array([lt["kind"] == "star" for lt in self.lights], dtype=bool)
        self.hero_indices = np.array([i for i, lt in enumerate(self.lights) if lt["hero"]], dtype=np.int32)
        self.lt_count = n

    # ------------------------------------------------------------------
    # Dynamic Particles & Animations
    # ------------------------------------------------------------------
    def _init_snow(self, count: int) -> List[Tuple[float, float, float, float, float, bool]]:
        rng = np.random.default_rng(1224)
        flakes = []
        for idx in range(count):
            x0 = float(rng.uniform(207.0, 240.0))
            y0 = float(rng.uniform(28.0, 178.0))
            vy = float(rng.uniform(8.5, 23.0))
            vx = float(rng.uniform(-4.5, -1.2))
            phase = float(rng.uniform(0.0, 6.283))
            foreground = idx < 42
            flakes.append((x0, y0, vy, vx, phase, foreground))
        return flakes

    def _init_dust_motes(self, count: int) -> List[Tuple[float, float, float, float]]:
        rng = np.random.default_rng(2026)
        return [
            (
                float(rng.uniform(22.0, 204.0)),
                float(rng.uniform(45.0, 225.0)),
                float(rng.uniform(1.8, 4.2)),
                float(rng.uniform(0.0, 6.283)),
            )
            for _ in range(count)
        ]

    def _init_fireflies(self, count: int) -> List[Tuple[float, float, float, float, float]]:
        rng = np.random.default_rng(1225)
        return [
            (
                float(rng.uniform(35.0, 200.0)),
                float(rng.uniform(45.0, 215.0)),
                float(rng.uniform(10.0, 26.0)),
                float(rng.uniform(0.45, 0.95)),
                float(rng.uniform(0.0, 6.283)),
            )
            for _ in range(count)
        ]

    def trigger_window_firework(self) -> None:
        """Spawn a dazzling multi-color firework burst inside the winter night window sky."""
        rng = np.random.default_rng()
        cx = float(rng.uniform(212.0, 236.0))
        cy = float(rng.uniform(40.0, 88.0))
        palette = (
            (1.75, 0.35, 0.35),
            (0.45, 1.65, 0.65),
            (0.45, 1.15, 1.85),
            (1.75, 1.40, 0.45),
            (1.65, 0.55, 1.70),
        )
        col = palette[int(rng.integers(0, len(palette)))]
        for k in range(22):
            ang = k * (2.0 * math.pi / 22.0) + rng.uniform(-0.12, 0.12)
            spd = rng.uniform(10.0, 22.0)
            self.fireworks.append(
                [cx, cy, math.cos(ang) * spd, math.sin(ang) * spd, 0.0, rng.uniform(0.7, 1.25), col[0], col[1], col[2]]
            )
        if len(self.fireworks) > 150:
            self.fireworks = self.fireworks[-150:]

    def spawn_spark_burst(
        self, gx: float, gy: float, count: int = 20, flame_style: bool = False
    ) -> None:
        """Spawn interactive sparkles / embers at grid coordinates (gx, gy)."""
        rng = np.random.default_rng()
        for _ in range(count):
            if flame_style:
                ang = rng.uniform(-math.pi * 0.85, -math.pi * 0.15)
                spd = rng.uniform(14.0, 38.0)
                col = (1.55, rng.uniform(0.45, 0.95), 0.15)
                life = rng.uniform(0.65, 1.35)
            else:
                ang = rng.uniform(0.0, 2.0 * math.pi)
                spd = rng.uniform(8.0, 26.0)
                if self.theme_idx == 1:
                    col = tuple(float(c) for c in FESTIVAL_COLORS[int(rng.integers(0, len(FESTIVAL_COLORS)))])
                elif self.theme_idx == 2:
                    col = (0.95, 1.35, 1.65)
                else:
                    col = (1.55, rng.uniform(1.0, 1.4), 0.50)
                life = rng.uniform(0.60, 1.15)
            self.sparks.append(
                [gx, gy, math.cos(ang) * spd, math.sin(ang) * spd, 0.0, life, col[0], col[1], col[2]]
            )
        if len(self.sparks) > 220:
            self.sparks = self.sparks[-220:]

    def trigger_shooting_star(self) -> None:
        """Launch a shooting star across the night sky window pane."""
        self.shooting_star = {
            "x0": 238.0,
            "y0": 32.0 + float((time.perf_counter() * 17.0) % 28.0),
            "vx": -28.0,
            "vy": 13.0,
            "age": 0.0,
            "life": 0.85,
        }

    def trigger_santa_flight(self) -> None:
        """Launch Santa's sleigh and reindeer silhouette gliding across the winter window sky."""
        self.santa_flight = 0.0

    def handle_click(self, gx: float, gy: float) -> Tuple[str, str]:
        """Handle mouse click on (240x290) canvas; returns (toast_tag, sfx_name)."""
        if 205 <= gx <= W and 26 <= gy <= 180:
            self.trigger_shooting_star()
            return "Shooting Star!", "sleigh"
        if 20 <= gx <= 98 and 132 <= gy <= 212:
            self.fire_flare = 1.0
            self.spawn_spark_burst(gx, gy, count=26, flame_style=True)
            return "Fire Stoked!", "fire"
        cat_cx, cat_cy = self._cat_hit_center
        if (gx - cat_cx) ** 2 + (gy - cat_cy) ** 2 <= 14.0**2:
            self.cat_purr = 1.0
            self.spawn_spark_burst(cat_cx - 4.0, cat_cy - 5.0, count=8, flame_style=False)
            return "Purr ~", "purr"
        if 122 <= gx <= 228 and 182 <= gy <= 224:
            self.spawn_spark_burst(gx, gy, count=24, flame_style=False)
            return "Presents!", "sparkle"
        self.spawn_spark_burst(gx, gy, count=20, flame_style=False)
        return "Sparkle!", "sparkle"

    def step_effects(self, dt: float, anim_t: float = 0.0) -> None:
        """Advance interactive particles, shooting stars, Santa flight, and decays."""
        if self.fire_flare > 0.0:
            self.fire_flare = max(0.0, self.fire_flare - dt * 0.45)
        if self.cat_purr > 0.0:
            self.cat_purr = max(0.0, self.cat_purr - dt * 0.70)

        if anim_t < 1.0:
            self._auto_santa_done = False
        elif anim_t >= 16.8 and not self._auto_santa_done and self.santa_flight < 0.0:
            self._auto_santa_done = True
            self.trigger_santa_flight()

        if self.santa_flight >= 0.0:
            self.santa_flight += dt
            if self.santa_flight > 3.6:
                self.santa_flight = -1.0

        self.next_shooting_star_s -= dt
        if self.next_shooting_star_s <= 0.0:
            self.trigger_shooting_star()
            self.next_shooting_star_s = 9.5

        if self.shooting_star is not None:
            self.shooting_star["age"] += dt
            if self.shooting_star["age"] >= self.shooting_star["life"]:
                self.shooting_star = None

        alive = []
        for sp in self.sparks:
            sp[4] += dt
            if sp[4] < sp[5]:
                sp[0] += sp[2] * dt
                sp[1] += sp[3] * dt
                sp[2] *= 1.0 - min(0.8, 1.5 * dt)
                sp[3] += 18.0 * dt if sp[7] < 0.9 else -6.0 * dt
                alive.append(sp)
        self.sparks = alive

        fw_alive = []
        for fw in self.fireworks:
            fw[4] += dt
            if fw[4] < fw[5]:
                fw[0] += fw[2] * dt
                fw[1] += fw[3] * dt
                fw[2] *= 1.0 - min(0.8, 1.8 * dt)
                fw[3] = fw[3] * (1.0 - min(0.8, 1.8 * dt)) + 14.0 * dt
                fw_alive.append(fw)
        self.fireworks = fw_alive

    def _compose_stockings(self, t: float, alb: np.ndarray) -> None:
        """Fast bounding-box restore & affine sway for stockings only (~15x less copy)."""
        sy0, sy1, sx0, sx1 = self._stock_box
        alb[sy0:sy1, sx0:sx1] = self._stock_bg_alb
        sub_dep = self._dep_work[sy0:sy1, sx0:sx1]
        sub_dep[:] = self._stock_bg_dep

        for spec in self.stockings_specs:
            angle = 0.035 * math.sin(t * 1.3 + spec["phase"]) + 0.015 * math.sin(t * 2.9 + spec["phase"] * 0.5)
            c, s = math.cos(angle), math.sin(angle)
            pr, pc = spec["pin"]
            mat = np.array([[c, -s], [s, c]], dtype=np.float32)
            offset = np.array([pr, pc], dtype=np.float32) - mat @ np.array([pr, pc], dtype=np.float32)

            alpha_w = affine_transform(
                spec["alpha"], mat, offset=offset, order=1, mode="constant", cval=0.0
            )
            m = alpha_w > 0.45
            if not np.any(m):
                continue

            col_w = np.empty_like(spec["col"])
            for ch in range(3):
                col_w[:, :, ch] = affine_transform(
                    spec["col"][:, :, ch], mat, offset=offset, order=1, mode="constant", cval=0.0
                )

            x0, y0, pw, ph = spec["x0"], spec["y0"], spec["pw"], spec["ph"]
            dst_dep = self._dep_work[y0 : y0 + ph, x0 : x0 + pw]
            dst_alb = alb[y0 : y0 + ph, x0 : x0 + pw]
            vis = m & (spec["z"] >= dst_dep)
            dst_alb[vis] = col_w[vis]
            dst_dep[vis] = spec["z"]

    def _render_fire(self, t: float, hdr: np.ndarray, bounce_irrad: np.ndarray) -> None:
        """Render swirling roaring firebox flames over a blazing coal bed + sparks."""
        t_fire_start = GROUP_WINDOWS["the fire"][0]
        base_lvl = float(smooth((t - t_fire_start) / 0.85)) if t >= t_fire_start else 0.0
        fire_level = min(1.38, max(base_lvl, self.fire_flare * 1.15))
        if fire_level <= 0.01:
            return

        y0, y1, x0, x1 = 150, 208, 22, 96
        base = 204.2
        yy = YY[y0:y1, x0:x1]
        xx = XX[y0:y1, x0:x1]

        # Fast scrolling precomputed turbulence lookup (~0.15ms vs 3.1ms per-pixel trig)
        sy_off = int(t * 28.0) % 64
        sx_off = int(t * 4.5) % 74
        swirl = np.roll(self._fire_noise_tile, (sy_off, sx_off), axis=(0, 1))[:58, :74]
        base_arch = self._fire_arch
        turb_h = (
            18.5 * base_arch
            + 9.5 * np.maximum(0.0, np.sin(xx * 0.21 + t * 5.2))
            + 7.5 * np.maximum(0.0, np.cos(xx * 0.34 - t * 7.4 + 1.1))
            + 7.0 * (swirl - 0.32)
        ) * base_arch * fire_level
        fh = np.maximum(turb_h, 2.0)
        u = np.clip((base - yy) / fh, 0.0, 1.2)
        in_f = (yy <= base) & (u < 1.0)

        flame_density = np.where(
            in_f,
            np.clip((np.maximum(0.0, 1.0 - u) ** 0.55) * (0.65 + 0.72 * swirl), 0.0, 1.20),
            0.0,
        )

        ember_band = self._fire_ember * (0.98 + 0.12 * math.sin(t * 5.4))
        heat = np.clip(flame_density * 0.96 + ember_band * 1.32 * min(fire_level, 1.15), 0.0, 1.50)

        if self.fire_mode_idx == 1:
            # Mystic Cobalt Blue driftwood hearth fire
            c_low = rgb(0.08, 0.22, 0.98)
            c_mid = rgb(0.24, 0.72, 1.48)
            c_top = rgb(1.25, 1.62, 1.85)
            bounce_base = rgb(0.28, 0.65, 1.38)
        elif self.fire_mode_idx == 2:
            # Enchanted Emerald Magic hearth fire
            c_low = rgb(0.06, 0.85, 0.22)
            c_mid = rgb(0.28, 1.38, 0.55)
            c_top = rgb(1.30, 1.75, 1.20)
            bounce_base = rgb(0.25, 1.22, 0.48)
        elif self.fire_mode_idx == 3:
            # Phoenix Prism color-cycling magic fire
            ph = t * 1.4
            c_low = rgb(0.7 + 0.5 * math.sin(ph), 0.4 + 0.4 * math.sin(ph + 2.1), 0.5 + 0.5 * math.sin(ph + 4.2))
            c_mid = rgb(1.0 + 0.4 * math.sin(ph + 1.0), 0.9 + 0.4 * math.sin(ph + 3.1), 1.0 + 0.4 * math.sin(ph + 5.2))
            c_top = rgb(1.65, 1.60, 1.45)
            bounce_base = c_mid * 0.78
        else:
            c_low = rgb(0.95, 0.14, 0.02)
            c_mid = rgb(1.32, 0.62, 0.09)
            c_top = rgb(1.75, 1.56, 0.96)
            bounce_base = rgb(1.25, 0.52, 0.14)

        t1 = np.clip(heat * 1.72, 0.0, 1.0)[:, :, None]
        t2 = np.clip((heat - 0.56) * 1.75, 0.0, 1.0)[:, :, None]
        fire_rgb = (1.0 - t1) * c_low + t1 * c_mid
        fire_rgb = (1.0 - t2) * fire_rgb + t2 * c_top

        mask_f = heat > 0.06
        sub_hdr = hdr[y0:y1, x0:x1]
        blend = np.clip(heat * 1.45, 0.0, 1.0)[:, :, None]
        sub_hdr[mask_f] = sub_hdr[mask_f] * (1.0 - blend[mask_f]) + fire_rgb[mask_f] * blend[mask_f]

        for s in range(12):
            sp_phase = (t * (0.95 + 0.22 * (s % 3)) + s * 0.37) % 1.0
            sx = int(round(30 + s * 5.4 + 3.2 * math.sin(t * 4.2 + s)))
            sy = int(round(198 - sp_phase * 52.0))
            if y0 < sy < y1 and x0 < sx < x1 and fire_level > 0.35:
                hdr[sy, sx] += c_mid * ((1.0 - sp_phase) * min(fire_level, 1.2) * 1.15)

        flicker_room = 0.90 + 0.08 * math.sin(t * 7.3) + 0.04 * math.sin(t * 15.1)
        fire_bounce = bounce_base * (fire_level * flicker_room * 0.96)
        # Apply fire bounce only in rows y >= 108 where fire_bounce_mask > 0
        bounce_irrad[108:] += self.fire_bounce_mask[108:, :, None] * fire_bounce[None, None, :]

    def _render_window_extras(self, t: float, hdr: np.ndarray) -> None:
        """Render aurora borealis (if active), shooting stars, and 2-layer winter snow."""
        # Northern Lights Aurora Borealis in dark sky panes
        if self.aurora_enabled or self.theme_idx == 2:
            y0, y1, x0, x1 = 28, 134, 207, W
            sky_sub = self.window_sky_only[y0:y1, x0:x1]
            xx = XX[y0:y1, x0:x1]
            yy = YY[y0:y1, x0:x1]
            y_b1 = 54.0 + 12.0 * np.sin(xx * 0.12 + t * 0.9) + 4.0 * np.sin(xx * 0.24 - t * 0.55)
            d1 = yy - y_b1
            band1 = np.where(d1 < 0.0, np.exp(-((d1 / 17.0) ** 2)), np.exp(-((d1 / 7.0) ** 2)))
            y_b2 = 76.0 + 10.0 * np.cos(xx * 0.095 - t * 0.7) + 4.0 * np.sin(xx * 0.21 + t * 0.85)
            d2 = yy - y_b2
            band2 = np.where(d2 < 0.0, np.exp(-((d2 / 16.0) ** 2)), np.exp(-((d2 / 8.0) ** 2)))
            band3 = np.exp(-(((yy - (44.0 + 8.0 * np.sin(xx * 0.15 - t * 0.6))) / 12.0) ** 2))
            shimmer = 0.58 + 0.42 * np.sin(xx * 0.42 + t * 2.5 + np.sin(yy * 0.07))
            aur = (
                band1[:, :, None] * shimmer[:, :, None] * rgb(0.09, 0.64, 0.36)[None, None, :]
                + band2[:, :, None] * shimmer[:, :, None] * rgb(0.18, 0.34, 0.62)[None, None, :]
                + band3[:, :, None] * shimmer[:, :, None] * rgb(0.34, 0.14, 0.48)[None, None, :]
            )
            sub_h = hdr[y0:y1, x0:x1]
            sub_h[sky_sub] += aur[sky_sub]

        # Shooting star diagonal trail across upper window panes
        if self.shooting_star is not None:
            st = self.shooting_star
            u = st["age"] / st["life"]
            fade = math.sin(u * math.pi)
            hx = st["x0"] + st["vx"] * st["age"]
            hy = st["y0"] + st["vy"] * st["age"]
            for seg in range(10):
                px = int(round(hx - st["vx"] * seg * 0.018))
                py = int(round(hy - st["vy"] * seg * 0.018))
                if 28 <= py < 178 and 207 <= px < W and self.window_pane_open[py, px]:
                    hdr[py, px] += rgb(1.25, 1.30, 1.48) * fade * ((1.0 - seg / 10.0) ** 1.6)

        # Santa's sleigh + reindeer team silhouette gliding cleanly through upper panes
        if self.santa_flight >= 0.0:
            u_s = min(1.0, self.santa_flight / 3.6)
            sx_sleigh = 242.0 - u_s * 39.0
            sy_sleigh = 47.0 - 4.0 * math.sin(u_s * math.pi)
            # Trailing stardust ribbon behind the sleigh
            for tr in range(1, 11):
                tx = int(round(sx_sleigh + tr * 1.4))
                ty = int(round(sy_sleigh + math.sin(tr * 0.9 + t * 8.0) * 0.9))
                if 28 <= ty < 126 and 207 <= tx < W and self.window_sky_only[ty, tx]:
                    hdr[ty, tx] += rgb(1.2, 0.95, 0.45) * (0.65 * (1.0 - tr / 11.0))
            # Compact sleigh body + 2 reindeer + glowing red Rudolph nose ahead
            for dx, dy in ((0, 0), (1, 0), (2, 0), (1, -1), (2, -1), (3, 0), (-3, 0), (-5, 0), (-8, -1), (-10, -1)):
                px, py = int(round(sx_sleigh + dx)), int(round(sy_sleigh + dy))
                if 28 <= py < 126 and 207 <= px < W and self.window_sky_only[py, px]:
                    hdr[py, px] = rgb(0.04, 0.04, 0.06)
            nx, ny = int(round(sx_sleigh - 11.0)), int(round(sy_sleigh - 1.0))
            if 28 <= ny < 126 and 207 <= nx < W and self.window_sky_only[ny, nx]:
                hdr[ny, nx] = rgb(1.65, 0.18, 0.16)

        # Outdoor night fireworks bursts strictly behind mullions/curtains in sky panes
        for fx, fy, _, _, age, life, cr, cg, cb in self.fireworks:
            ix, iy = int(round(fx)), int(round(fy))
            if 28 <= iy < 176 and 207 <= ix < W and self.window_sky_only[iy, ix]:
                fade = (1.0 - age / life) ** 1.2
                hdr[iy, ix] += np.array([cr, cg, cb], dtype=np.float32) * (fade * 1.45)

        # Crisp frosted ice corner glints on panes when frosty theme or blizzard is active
        if self.blizzard_enabled or self.theme_idx == 2:
            for fx, fy in ((210, 31), (221, 30), (226, 31), (238, 30), (210, 81), (226, 81), (210, 131)):
                if self.window_pane_open[fy, fx]:
                    hdr[fy, fx] += rgb(0.55, 0.72, 0.96) * (0.60 + 0.35 * math.sin(t * 3.1 + fx))

        # Dual-layer snowfall (calm vs swirling blizzard)
        win_w = 240.0 - 207.0
        win_h = 178.0 - 28.0
        speed_mul = 2.65 if self.blizzard_enabled else 1.0
        vx_bias = -14.5 if self.blizzard_enabled else 0.0
        for idx_s, (x0, y0, vy, vx, ph, is_fg) in enumerate(self.snowflakes):
            if not is_fg and not self.blizzard_enabled:
                continue
            if not self.blizzard_enabled and (idx_s & 1):
                continue
            sy = int(round(28.0 + ((y0 - 28.0 + t * vy * speed_mul) % win_h)))
            sx = int(round(207.0 + ((x0 - 207.0 + t * (vx + vx_bias) + 2.8 * math.sin(t * 1.8 + ph)) % win_w)))
            if 0 <= sy < H and 0 <= sx < W and self.window_pane_open[sy, sx]:
                col = rgb(0.86, 0.94, 1.08) if is_fg else rgb(0.56, 0.64, 0.78)
                hdr[sy, sx] = np.maximum(hdr[sy, sx], col)
                if self.blizzard_enabled and is_fg and sx + 1 < W and sy > 28 and self.window_pane_open[sy - 1, sx + 1]:
                    hdr[sy - 1, sx + 1] += rgb(0.24, 0.30, 0.38)

    def _render_greeting(self, t: float, hdr: np.ndarray) -> None:
        """Render the sequential shimmering MERRY CHRISTMAS greeting over the lower hearth rug."""
        t_start = 15.95
        if t < t_start or not self._greet_glyphs:
            return
        # Gentle fade-out at end of loop (19.95..20.20s) for silent seamless wrap
        loop_fade = 1.0 if t < 19.90 else float(np.clip((LOOP - t) / 0.30, 0.0, 1.0))
        if loop_fade <= 0.01:
            return

        dim_mul = 0.55 if self.dimmer_enabled else 1.0
        sweep_x = 80.0 + ((t - t_start) * 62.0) % 148.0

        # Theme-coordinated radiant lettering colors
        for g in self._greet_glyphs:
            idx = g["idx"]
            t_on = t_start + idx * 0.105
            if t < t_on:
                continue
            u = min(1.0, (t - t_on) / 0.24)
            u_s = u * u * (3.0 - 2.0 * u)
            flash = 1.0 + 0.72 * math.sin(u * math.pi)
            y_slide = int(round((1.0 - u_s) * 2.0))

            x0 = g["x0"]
            y0 = g["y0"] + y_slide
            mask = g["mask"]
            gh, gw = mask.shape
            if x0 < 0 or x0 + gw >= W or y0 < 0 or y0 + gh + 1 >= H:
                continue

            # Soft golden sheen sweep + gentle beat shimmer
            sheen = 1.0 + 0.42 * math.exp(-(((x0 + gw * 0.5) - sweep_x) / 14.0) ** 2)
            alpha = mask * (u_s * loop_fade)

            if self.theme_idx == 1:
                col = FESTIVAL_COLORS[idx % len(FESTIVAL_COLORS)] * 0.92
            elif self.theme_idx == 2:
                col = rgb(1.05, 1.32, 1.62)
            elif self.theme_idx == 3:
                col = rgb(1.55, 0.24, 0.26) if (idx % 2 == 0) else rgb(1.48, 1.44, 1.36)
            else:
                col = rgb(1.45, 1.12, 0.44)

            glow = col * (flash * sheen * dim_mul)
            hdr[y0 : y0 + gh, x0 : x0 + gw] += alpha[:, :, None] * glow[None, None, :]

        # Delicate flanking twinkling diamond stars on MERRY row
        stars_u = smooth((t - (t_start + 0.35)) / 0.45) * loop_fade
        if stars_u > 0.02:
            st_col = rgb(1.18, 1.40, 1.68) if self.theme_idx == 2 else rgb(1.52, 1.24, 0.52)
            for k, (sx, sy) in enumerate(((102, 255), (186, 255))):
                tw = (0.65 + 0.35 * math.sin(t * 4.2 + k * 2.1)) * stars_u * dim_mul
                sc = st_col * tw
                hdr[sy, sx] += sc * 1.15
                for ox, oy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    hdr[sy + oy, sx + ox] += sc * 0.45

    def _render_ambient_extras(self, t: float, hdr: np.ndarray, fire_on: float) -> None:
        """Render mug steam, cat breathing + heart, ornament glints, fireflies & sparkles."""
        # Steaming hot cocoa wisps rising above hearth mug (x=104, y=202)
        if fire_on > 0.15 or t > 2.5:
            steam_lvl = 0.35 + 0.55 * fire_on
            for s in range(6):
                ph = (t * 0.65 + s * 0.17) % 1.0
                sx = int(round(104.0 + 1.8 * math.sin(t * 2.4 + ph * 6.0 + s)))
                sy = int(round(202.0 - ph * 16.0))
                if 0 <= sy < H and 0 <= sx < W:
                    hdr[sy, sx] += rgb(0.28, 0.24, 0.20) * ((1.0 - ph) * steam_lvl)

        # Gentle breathing highlight & tiny pixel heart floating above cat when petted
        breath = 0.5 + 0.5 * math.sin(t * 1.45)
        hdr[238, 121] += rgb(0.10, 0.05, 0.02) * breath
        hdr[238, 122] += rgb(0.10, 0.05, 0.02) * breath
        if self.cat_purr > 0.05:
            hy = int(round(233.0 - (1.0 - self.cat_purr) * 9.0))
            hx = 115
            heart_col = rgb(1.45, 0.32, 0.42) * self.cat_purr
            for dx, dy in ((-1, -1), (1, -1), (-2, 0), (-1, 0), (0, 0), (1, 0), (2, 0), (-1, 1), (0, 1), (1, 1), (0, 2)):
                px, py = hx + dx, hy + dy
                if 0 <= px < W and 0 <= py < H:
                    hdr[py, px] += heart_col

        # Enchanted glowing fireflies orbiting lazily around the tree & hearth (E key / Wish Finale)
        if self.fireflies_enabled:
            ff_col = rgb(0.85, 1.52, 1.88) if self.theme_idx == 2 else rgb(1.65, 1.38, 0.44)
            ff_fade = float(smooth((t - 1.2) / 2.2))
            for cx_f, cy_f, amp, spd, ph in self.fireflies:
                fx = int(round(cx_f + amp * math.sin(t * spd + ph)))
                fy = int(round(cy_f + amp * 0.55 * math.cos(t * spd * 1.3 + ph * 1.7)))
                pulse = (0.35 + 0.75 * ((0.5 + 0.5 * math.sin(t * 3.1 + ph * 3.0)) ** 2)) * ff_fade
                if pulse > 0.02 and 12 <= fx < W - 12 and 12 <= fy < H - 12:
                    hdr[fy, fx] += ff_col * (pulse * 1.55)
                    for ox, oy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        hdr[fy + oy, fx + ox] += ff_col * (pulse * 0.55)

        if self.theme_idx == 2:
            for cx_s, cy_s, ph_s in self._frost_crystals:
                spk = max(0.0, math.sin(t * 3.2 + ph_s) - 0.35) * 1.65
                if spk > 0.04:
                    ix, iy = int(round(cx_s)), int(round(cy_s))
                    if 1 <= ix < W - 1 and 1 <= iy < H - 1:
                        hdr[iy, ix] += rgb(0.85, 1.18, 1.52) * spk
                        for ox, oy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                            hdr[iy + oy, ix + ox] += rgb(0.32, 0.48, 0.68) * spk

        # Occasional metallic bauble star-glint across the Christmas tree when lit
        room_lit = float(smooth((t - 4.0) / 5.0))
        if room_lit > 0.25:
            for g_i, (gx, gy) in enumerate(((166, 92), (182, 118), (150, 142), (192, 162), (168, 174))):
                gl = max(0.0, math.sin(t * 2.5 + g_i * 1.9) - 0.72) * 3.5
                if gl > 0.05:
                    gc = rgb(1.1, 0.95, 0.65) * (gl * room_lit)
                    hdr[gy, gx] += gc
                    hdr[gy, gx - 1] += gc * 0.45
                    hdr[gy, gx + 1] += gc * 0.45
                    hdr[gy - 1, gx] += gc * 0.45
                    hdr[gy + 1, gx] += gc * 0.45

        # Animated "MERRY CHRISTMAS" greeting appearing smoothly after the finale lights up (t >= 16.0s)
        self._render_greeting(t, hdr)

        # Drifting luminous atmospheric dust motes around tree and fireplace once lit
        room_lit = float(smooth((t - 4.0) / 5.0))
        if room_lit > 0.05:
            for mx, my, spd, ph in self.dust_motes:
                dy = 45.0 + ((my - 45.0 - t * spd) % 175.0)
                dx = mx + 2.5 * math.sin(t * 0.8 + ph)
                ix, iy = int(round(dx)), int(round(dy))
                if 20 <= iy < H - 20 and 10 <= ix < 210:
                    tw = max(0.0, math.sin(t * 2.2 + ph)) * 0.35 * room_lit
                    if tw > 0.02:
                        hdr[iy, ix] += rgb(1.1, 0.88, 0.48) * tw

        # Interactive mouse sparkles & fireplace burst embers
        for sx, sy, _, _, age, life, cr, cg, cb in self.sparks:
            ix, iy = int(round(sx)), int(round(sy))
            if 0 <= ix < W and 0 <= iy < H:
                fade = 1.0 - (age / life)
                hdr[iy, ix] += np.array([cr, cg, cb], dtype=np.float32) * (fade * 1.45)

    # ------------------------------------------------------------------
    # Full HDR Frame Synthesis (240x290 -> float32 [0, 1])
    # ------------------------------------------------------------------
    def render_hdr(self, t_raw: float) -> np.ndarray:
        """Render the linear HDR 240x290x3 frame at loop timestamp t_raw."""
        t = float(t_raw % LOOP)

        # 1) Fast partial restore & sway of the two stockings
        alb = self._alb_work
        self._compose_stockings(t, alb)

        # 2) Vectorized bulb & flame intensities + 4 fairy-light dance patterns
        dt = t - self.lt_ton
        on_w = np.clip(dt / 0.16, 0.0, 1.0)
        flicker = np.ones(self.lt_count, dtype=np.float32)
        if np.any(self.lt_is_flame):
            fp = self.lt_phase[self.lt_is_flame]
            flicker[self.lt_is_flame] = 0.92 + 0.07 * np.sin(t * 8.4 + fp) + 0.04 * np.sin(t * 15.7 + fp * 1.7)
        beat_pulse = 1.0 + 0.055 * math.sin(2.0 * math.pi * (t / BEAT_SEC))
        if self.pattern_idx == 1:
            # Golden wave cascade sweeping down strands
            pat = 0.52 + 0.58 * np.sin(self.lt_yi * 0.09 - t * 3.8 + self.lt_xi * 0.03)
        elif self.pattern_idx == 2:
            # Firefly sparkle chase synchronized to tempo
            pat = 0.45 + 0.65 * np.maximum(0.0, np.sin(self.lt_phase * 2.5 + t * 5.6))
        elif self.pattern_idx == 3:
            # Slow cozy harmonic breathing wave
            pat = 0.60 + 0.42 * math.sin(t * 1.9 + self.lt_phase * 0.4)
        else:
            pat = 0.90 + 0.10 * np.sin(t * 2.8 + self.lt_phase * 2.1)
        bulb_mod = pat * beat_pulse * (0.28 if self.dimmer_enabled else 1.0)
        weights = on_w * np.where(self.lt_is_flame, flicker, bulb_mod)

        # Select active color theme palette
        lt_cols = self.lt_palettes[self.theme_idx]

        # 3) Fast multi-band Gaussian irradiance grids
        g_half = self._grid_half
        g_quarter = self._grid_quarter
        h_quarter = self._hero_quarter
        g_half.fill(0.0)
        g_quarter.fill(0.0)
        h_quarter.fill(0.0)

        active = weights > 0.005
        if np.any(active):
            idx = np.nonzero(active)[0]
            cols_w = lt_cols[idx] * (weights[idx] * self.lt_power[idx])[:, None]
            np.add.at(g_half, (self.lt_yi2[idx], self.lt_xi2[idx]), cols_w)
            np.add.at(g_quarter, (self.lt_yi4[idx], self.lt_xi4[idx]), cols_w)

            h_act = self.hero_indices[active[self.hero_indices]]
            if len(h_act) > 0:
                h_cols = lt_cols[h_act] * (weights[h_act] * self.lt_power[h_act])[:, None]
                np.add.at(h_quarter, (self.lt_yi4[h_act], self.lt_xi4[h_act]), h_cols)

        near_half = gaussian_filter(g_half, sigma=(1.9, 1.9, 0.0), mode="constant", truncate=2.5) * 0.78
        mid_q = gaussian_filter(g_quarter, sigma=(3.4, 3.4, 0.0), mode="constant", truncate=2.5) * 0.75
        hero_m = gaussian_filter(h_quarter, sigma=(4.5, 4.5, 0.0), mode="constant", truncate=2.5) * 3.8
        hero_f = (
            gaussian_filter(h_quarter * 2.2 + g_quarter * 0.25, sigma=(11.5, 11.5, 0.0), mode="constant", truncate=2.4)
            * 5.2
        )

        _upsample2x(mid_q + hero_m + hero_f, self._up_mid_half)
        self._up_mid_half += near_half
        _upsample2x(self._up_mid_half, self._diffuse_full)

        amb = self.frost_amb if self.theme_idx == 2 else self.night_amb
        diffuse = self._diffuse_full
        irrad = self._ldr  # reuse preallocated full-frame buffer for composite irradiance
        np.multiply(diffuse, 0.36, out=irrad)
        irrad += 1.0
        np.divide(diffuse, irrad, out=irrad)
        irrad += amb
        irrad *= self.vignette[:, :, None]

        # 4) Lit surfaces + self-luminous exterior window
        hdr = self._hdr
        np.multiply(alb, irrad, out=hdr)
        hdr += self.emis_base

        # Solid 5-point tree topper star & subtle 4-point diffraction cross rays
        star_on = float(np.clip((t - GROUP_WINDOWS["the star"][0]) / 0.25, 0.0, 1.0))
        if star_on > 0.0:
            star_tint = rgb(1.22, 1.32, 1.55) if self.theme_idx == 2 else rgb(1.25, 0.96, 0.30)
            star_glow = star_tint * (star_on * (0.94 + 0.08 * math.sin(2.0 * math.pi * (t / BEAT_SEC))))
            hdr[self._star_mask] += star_glow
            for k in range(1, 7):
                ray = star_glow * (0.35 * (1.0 - k / 7.0))
                hdr[36, 172 + k] += ray
                hdr[36, 172 - k] += ray
                if 36 - k >= 0:
                    hdr[36 - k, 172] += ray

        # 5) Dynamic firebox flames & warm hearth bounce (uses pre-vignetted fire_bounce_mask)
        fire_b = self._diffuse_full
        fire_b[108:].fill(0.0)
        self._render_fire(t, hdr, fire_b)
        hdr[108:] += alb[108:] * fire_b[108:]

        # 6) Crisp pinpoint emissive bulb cores & candle flames
        if np.any(active):
            idx = np.nonzero(active)[0]
            yi = self.lt_yi[idx]
            xi = self.lt_xi[idx]
            ecols = lt_cols[idx] * weights[idx, None]

            hdr[yi, xi] += ecols * 1.45

            flame_mask = self.lt_is_flame[idx]
            if np.any(flame_mask):
                fi = idx[flame_mask]
                fy, fx = self.lt_yi[fi], self.lt_xi[fi]
                fc = lt_cols[fi] * weights[fi, None]
                hdr[np.maximum(fy - 1, 0), fx] += fc * 1.10
                hdr[np.minimum(fy + 1, H - 1), fx] += rgb(1.05, 0.62, 0.16)[None, :] * weights[fi, None] * 0.95
                hdr[fy, np.maximum(fx - 1, 0)] += fc * 0.55
                hdr[fy, np.minimum(fx + 1, W - 1)] += fc * 0.55

            star_mask = self.lt_is_star[idx]
            if np.any(star_mask):
                si = idx[star_mask]
                sy, sx = self.lt_yi[si], self.lt_xi[si]
                sc = lt_cols[si] * weights[si, None]
                for ox, oy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    hdr[np.clip(sy + oy, 0, H - 1), np.clip(sx + ox, 0, W - 1)] += sc * 0.60

        # 7) Window aurora, shooting stars, snow & interior atmospheric sparkles
        self._render_window_extras(t, hdr)
        fire_prog = float(smooth((t - GROUP_WINDOWS["the fire"][0]) / 0.85)) if t >= GROUP_WINDOWS["the fire"][0] else 0.0
        self._render_ambient_extras(t, hdr, fire_prog)

        # 8) Fast volumetric bloom at 2x resolution + truncated tight sparkle halo
        bright = np.maximum(hdr - 0.58, 0.0, out=self._bright)
        b_small = gaussian_filter(bright[::2, ::2], sigma=(4.0, 4.0, 0.0), mode="constant", truncate=2.4) * 0.22
        _upsample2x(b_small, self._bloom_full)
        hdr += self._bloom_full
        gaussian_filter(bright, sigma=(1.2, 1.2, 0.0), mode="constant", truncate=2.4, output=self._tight_bloom)
        hdr += self._tight_bloom * 0.24

        # Shoulder tone curve into [0, 1]
        np.multiply(hdr, 0.22, out=self._ldr)
        self._ldr += 1.0
        np.divide(hdr, self._ldr, out=self._ldr)
        return np.clip(self._ldr, 0.0, 1.0, out=self._ldr)


# ---------------------------------------------------------------------------
# Pure Christmas Music Synthesizer (Music Box, Celesta, Harp & Warm Strings)
# ---------------------------------------------------------------------------
def _midi_hz(midi: int) -> float:
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def _add_note(
    buf_l: np.ndarray,
    buf_r: np.ndarray,
    start_s: float,
    dur_s: float,
    midi: int,
    amp: float,
    pan: float = 0.0,
    instrument: str = "bell",
) -> None:
    """Mix a pure harmonic note into stereo float32 audio buffers (zero noise)."""
    i0 = max(0, int(start_s * SAMPLE_RATE))
    n = int((dur_s + 0.65) * SAMPLE_RATE)
    i1 = min(len(buf_l), i0 + n)
    if i1 <= i0:
        return
    m = i1 - i0
    t = np.arange(m, dtype=np.float32) / SAMPLE_RATE
    freq = _midi_hz(midi)

    if instrument == "bell":
        # Warm velvet Christmas chime / electric-celesta bell
        attack = np.minimum(t / 0.015, 1.0)
        decay = np.exp(-t * 2.6) * (1.0 - np.clip((t - dur_s) / 0.35, 0.0, 1.0))
        env = attack * decay
        sig = (
            0.74 * np.sin(2.0 * math.pi * freq * t)
            + 0.22 * np.sin(2.0 * math.pi * (freq * 2.0) * t) * np.exp(-t * 4.5)
            + 0.08 * np.sin(2.0 * math.pi * (freq * 3.0) * t) * np.exp(-t * 8.5)
        ) * env
    elif instrument == "celesta":
        attack = np.minimum(t / 0.010, 1.0)
        env = attack * np.exp(-t * 4.2)
        sig = (
            0.82 * np.sin(2.0 * math.pi * freq * t)
            + 0.22 * np.sin(2.0 * math.pi * (freq * 2.0) * t) * np.exp(-t * 8.0)
        ) * env
    elif instrument == "pad":
        # Soft warm orchestral string chord
        attack = np.minimum(t / 0.22, 1.0)
        rel = np.clip((dur_s + 0.45 - t) / 0.45, 0.0, 1.0)
        env = attack * rel
        p1 = np.sin(2.0 * math.pi * freq * 0.9985 * t)
        p2 = np.sin(2.0 * math.pi * freq * 1.0015 * t)
        p3 = 0.24 * np.sin(2.0 * math.pi * (freq * 2.0) * t)
        sig = 0.5 * (p1 + p2 + p3) * env
    else:
        # Warm gentle harp pluck accompaniment
        attack = np.minimum(t / 0.014, 1.0)
        env = attack * np.exp(-t * 2.3) * (1.0 - np.clip((t - dur_s - 0.25) / 0.25, 0.0, 1.0))
        sig = (
            0.80 * np.sin(2.0 * math.pi * freq * t)
            + 0.22 * np.sin(2.0 * math.pi * (freq * 2.0) * t) * np.exp(-t * 5.0)
        ) * env

    g_l = amp * math.cos((pan + 1.0) * math.pi / 4.0)
    g_r = amp * math.sin((pan + 1.0) * math.pi / 4.0)
    buf_l[i0:i1] += sig * g_l
    buf_r[i0:i1] += sig * g_r


def synthesize_audio() -> np.ndarray:
    """Synthesize pure melodic 20.2s D-major Christmas music without drums or noise."""
    total_samples = int(round(LOOP * SAMPLE_RATE))
    buf_l = np.zeros(total_samples, dtype=np.float32)
    buf_r = np.zeros(total_samples, dtype=np.float32)

    beat = BEAT_SEC

    # Lush Dmaj7 -> Bm7 -> Em7 -> A7 chord progression with rolling harp accompaniment
    chords = [
        (0, 4, [50, 57, 62, 66], [54, 57, 61, 66]),
        (4, 8, [50, 57, 62, 66], [50, 54, 57, 61]),
        (12, 8, [47, 54, 59, 62], [47, 50, 54, 57]),
        (20, 8, [40, 47, 52, 55], [47, 52, 55, 59]),
        (28, 8, [45, 52, 57, 61], [49, 52, 55, 57]),
    ]
    for b0, dur_b, harp_notes, pad_notes in chords:
        for idx, pm in enumerate(pad_notes):
            pan = -0.40 + 0.80 * (idx / max(len(pad_notes) - 1, 1))
            _add_note(buf_l, buf_r, b0 * beat, dur_b * beat * 0.96, pm, 0.068, pan, "pad")
        # Flowing harp eighth-note arpeggios
        for step in range(int(dur_b * 2)):
            st = (b0 + step * 0.5) * beat
            hn = harp_notes[step % len(harp_notes)]
            pan = -0.25 + 0.50 * ((step % 4) / 3.0)
            _add_note(buf_l, buf_r, st, 0.75 * beat, hn, 0.095 if step % 4 == 0 else 0.065, pan, "harp")

        # Soft sparkling celesta overtones from chorus lift onwards
        if b0 >= 4:
            arp_notes = [n + 24 for n in pad_notes]
            for step in range(int(dur_b * 2)):
                note = arp_notes[step % len(arp_notes)]
                pan = 0.30 if step % 2 == 0 else -0.30
                _add_note(buf_l, buf_r, (b0 + step * 0.5) * beat, 0.50 * beat, note, 0.030, pan, "celesta")

    # Sweet crystal bell lead melody (all pitches in clean D-major concert pitch)
    melody: List[Tuple[float, float, int]] = [
        # Intro shimmer (beats 0..4)
        (0.0, 0.85, 81), (1.0, 0.85, 78), (2.0, 0.85, 74), (3.0, 0.85, 73),
        # Dmaj7: "Last Christmas, I gave you my heart"
        (4.0, 1.40, 78), (5.5, 0.90, 78), (6.5, 0.95, 76), (7.5, 1.35, 71),
        (9.0, 0.48, 78), (9.5, 0.48, 78), (10.0, 0.90, 79), (11.0, 1.25, 76),
        # Bm7: "But the very next day, you gave it away"
        (12.5, 0.48, 74), (13.0, 0.48, 74), (13.5, 0.95, 78), (14.5, 0.48, 78),
        (15.0, 0.90, 79), (16.0, 1.20, 76), (17.5, 0.48, 73), (18.0, 0.48, 74),
        (18.5, 0.90, 76), (19.5, 0.90, 78),
        # Em7: "This year, to save me from tears"
        (20.5, 1.45, 76), (22.0, 1.40, 74), (23.5, 0.48, 71), (24.0, 0.48, 76),
        (24.5, 0.48, 76), (25.0, 0.90, 78), (26.0, 1.50, 74),
        # A7: "I'll give it to someone special"
        (28.0, 0.48, 71), (28.5, 0.48, 73), (29.0, 0.95, 74), (30.0, 0.95, 73),
        (31.0, 0.95, 71), (32.0, 1.55, 69), (34.0, 0.90, 76), (35.0, 0.95, 74),
    ]
    for b_start, dur_b, note in melody:
        _add_note(buf_l, buf_r, b_start * beat, dur_b * beat, note, 0.165, -0.06, "bell")
        _add_note(buf_l, buf_r, b_start * beat + 0.015, dur_b * beat, note - 12, 0.055, 0.08, "bell")

    # Gentle concert-hall stereo tail (no drums, no crackle, no noise bursts)
    wet_l = buf_l.copy()
    wet_r = buf_r.copy()
    for delay_ms, g in ((72, 0.16), (121, 0.11), (188, 0.07)):
        d_samp = int(delay_ms * SAMPLE_RATE / 1000)
        wet_l += np.roll(buf_r, d_samp) * g
        wet_r += np.roll(buf_l, d_samp) * g

    stereo = np.stack([wet_l, wet_r], axis=-1)
    peak = float(np.max(np.abs(stereo)))
    if peak > 0.85:
        stereo = np.tanh(stereo / (peak * 0.95)) * 0.82
    fade_n = int(0.040 * SAMPLE_RATE)
    ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)[:, None]
    stereo[:fade_n] *= ramp
    stereo[-fade_n:] *= ramp[::-1]

    return np.ascontiguousarray((np.clip(stereo, -1.0, 1.0) * 32767.0).astype(np.int16))


# ---------------------------------------------------------------------------
# Fast 3x3 Dot-Matrix Surface Renderer
# ---------------------------------------------------------------------------
def build_dot_mask_surface() -> pygame.Surface:
    """Precompute an RGB uint8 (CANVAS_W, CANVAS_H) surface holding the 3x3 dot kernel."""
    dot_tile_hw = np.tile(DOT_KERNEL, (H, W))
    dot_u8_wh = np.round(dot_tile_hw.T * 255.0).astype(np.uint8)
    dot_rgb = np.repeat(dot_u8_wh[:, :, None], 3, axis=2)
    surf = pygame.surfarray.make_surface(dot_rgb)
    return surf.convert() if pygame.display.get_surface() is not None else surf


def render_dot_frame_array(hdr: np.ndarray) -> np.ndarray:
    """Render an offline exact float32->uint8 (CANVAS_H, CANVAS_W, 3) dot-matrix array."""
    dot_tile = np.tile(DOT_KERNEL, (H, W))[:, :, None]
    up = np.repeat(np.repeat(hdr, CELL, axis=0), CELL, axis=1)
    return np.round(np.clip(up * dot_tile, 0.0, 1.0) * 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Main Interactive Pygame Loop
# ---------------------------------------------------------------------------
def _compute_window_size() -> Tuple[int, int]:
    """Fit CANVAS_W x CANVAS_H cleanly on the desktop while preserving aspect ratio."""
    try:
        if sys.platform == "win32":
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass
    info = pygame.display.Info()
    dw, dh = info.current_w or 1920, info.current_h or 1080
    max_w = max(480, dw - 40)
    max_h = max(580, dh - 84)
    if CANVAS_W <= max_w and CANVAS_H <= max_h:
        return CANVAS_W, CANVAS_H
    scale = min(max_w / CANVAS_W, max_h / CANVAS_H)
    return int(round(CANVAS_W * scale)), int(round(CANVAS_H * scale))


def _draw_transient_badge(
    target: pygame.Surface,
    font: pygame.font.Font,
    lines: List[str],
    alpha: float,
) -> None:
    """Draw a tiny floating translucent badge on press (never shown unprompted)."""
    if alpha <= 0.02 or not lines:
        return
    pad_x, pad_y = 10, 6
    rendered = [font.render(txt, True, (245, 228, 192)) for txt in lines]
    bw = max(r.get_width() for r in rendered) + pad_x * 2
    bh = sum(r.get_height() for r in rendered) + pad_y * 2 + (len(rendered) - 1) * 3
    box = pygame.Surface((bw, bh), pygame.SRCALPHA)
    a_bg = int(175 * min(1.0, alpha))
    a_fg = int(245 * min(1.0, alpha))
    pygame.draw.rect(box, (14, 14, 20, a_bg), (0, 0, bw, bh), border_radius=7)
    pygame.draw.rect(box, (190, 145, 70, a_bg), (0, 0, bw, bh), width=1, border_radius=7)
    y = pad_y
    for r in rendered:
        r.set_alpha(a_fg)
        box.blit(r, (pad_x, y))
        y += r.get_height() + 3
    target.blit(box, (12, 12))


def main() -> None:
    """Run the interactive 240x290 3x3 dot-matrix Christmas fireplace animation."""
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    pygame.mixer.pre_init(SAMPLE_RATE, size=-16, channels=2, buffer=1024)
    pygame.init()
    pygame.display.set_caption("Christmas Fireplace Room")

    win_w, win_h = _compute_window_size()
    screen = pygame.display.set_mode((win_w, win_h), pygame.RESIZABLE)

    room = Room()

    low_surf = pygame.Surface((W, H)).convert()
    canvas_surf = pygame.Surface((CANVAS_W, CANVAS_H)).convert()
    dot_mask_surf = build_dot_mask_surface()
    toast_font = pygame.font.SysFont("consolas", 14)

    sound = None
    muted = False
    try:
        pcm = synthesize_audio()
        sound = pygame.sndarray.make_sound(pcm)
        sound.set_volume(0.85)
        sound.play(loops=-1)
    except Exception:
        sound = None

    clock = pygame.time.Clock()
    paused = False
    anim_t = 0.0
    toast_lines: List[str] = []
    toast_timer: float = 0.0
    last_drag_spawn: float = 0.0
    prev_wall = time.perf_counter()
    running = True

    def notify(lines: List[str], dur: float = 2.0) -> None:
        nonlocal toast_lines, toast_timer
        toast_lines = lines
        toast_timer = dur

    def play_sfx(_name: str) -> None:
        """Keep audio strictly pure Christmas music without separate SFX."""
        return

    while running:
        now = time.perf_counter()
        dt = min(now - prev_wall, 0.10)
        prev_wall = now

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                gx = (event.pos[0] / max(win_w, 1)) * W
                gy = (event.pos[1] / max(win_h, 1)) * H
                tag, sfx = room.handle_click(gx, gy)
                play_sfx(sfx)
                notify([tag], dur=1.1)
            elif event.type == pygame.MOUSEMOTION and event.buttons[0] and (now - last_drag_spawn) > 0.03:
                last_drag_spawn = now
                gx = (event.pos[0] / max(win_w, 1)) * W
                gy = (event.pos[1] / max(win_h, 1)) * H
                in_fire = 20 <= gx <= 98 and 132 <= gy <= 212
                room.spawn_spark_burst(gx, gy, count=5, flame_style=in_fire)
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                    if sound is not None:
                        if paused:
                            pygame.mixer.pause()
                        else:
                            pygame.mixer.unpause()
                elif event.key == pygame.K_r:
                    anim_t = 0.0
                    paused = False
                    if sound is not None:
                        sound.stop()
                        sound.play(loops=-1)
                    notify(["Replaying from dark"], dur=1.6)
                elif event.key == pygame.K_n:
                    anim_t = 16.2
                    notify(["Cozy Finale"], dur=1.4)
                elif event.key == pygame.K_m:
                    muted = not muted
                    if sound is not None:
                        sound.set_volume(0.0 if muted else 0.85)
                    notify(["Audio Muted" if muted else "Audio On"], dur=1.3)
                elif event.key == pygame.K_c:
                    room.theme_idx = (room.theme_idx + 1) % len(THEME_NAMES)
                    play_sfx("sparkle")
                    notify([f"Theme: {THEME_NAMES[room.theme_idx]}"], dur=1.8)
                elif event.key == pygame.K_i:
                    room.theme_idx = 0 if room.theme_idx == 2 else 2
                    play_sfx("sparkle")
                    notify(["Winter Frost On" if room.theme_idx == 2 else "Theme: Classic Gold"], dur=1.8)
                elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
                    room.theme_idx = event.key - pygame.K_1
                    play_sfx("sparkle")
                    notify([f"Theme: {THEME_NAMES[room.theme_idx]}"], dur=1.8)
                elif event.key == pygame.K_l:
                    room.pattern_idx = (room.pattern_idx + 1) % len(PATTERN_NAMES)
                    play_sfx("sparkle")
                    notify([f"Pattern: {PATTERN_NAMES[room.pattern_idx]}"], dur=1.8)
                elif event.key == pygame.K_b:
                    room.fire_mode_idx = (room.fire_mode_idx + 1) % len(FIRE_MODES)
                    play_sfx("magic")
                    notify([f"Hearth Fire: {FIRE_MODES[room.fire_mode_idx]}"], dur=1.8)
                elif event.key == pygame.K_e:
                    room.fireflies_enabled = not room.fireflies_enabled
                    play_sfx("magic")
                    notify(["Fireflies On" if room.fireflies_enabled else "Fireflies Off"], dur=1.6)
                elif event.key == pygame.K_k:
                    room.trigger_window_firework()
                    play_sfx("firework")
                    notify(["Window Firework!"], dur=1.5)
                elif event.key == pygame.K_f:
                    room.fire_flare = 1.0
                    room.spawn_spark_burst(58.0, 194.0, count=28, flame_style=True)
                    play_sfx("fire")
                    notify(["Fire Stoked!"], dur=1.3)
                elif event.key == pygame.K_s:
                    room.blizzard_enabled = not room.blizzard_enabled
                    notify(["Blizzard On" if room.blizzard_enabled else "Gentle Snow"], dur=1.5)
                elif event.key == pygame.K_a:
                    room.aurora_enabled = not room.aurora_enabled
                    notify(["Aurora On" if room.aurora_enabled else "Aurora Off"], dur=1.5)
                elif event.key == pygame.K_g:
                    room.trigger_santa_flight()
                    play_sfx("sleigh")
                    notify(["Santa Sleigh Flyby!"], dur=2.0)
                elif event.key == pygame.K_d:
                    room.dimmer_enabled = not room.dimmer_enabled
                    notify(["Midnight Dimmer On" if room.dimmer_enabled else "Full Glow"], dur=1.6)
                elif event.key == pygame.K_w:
                    anim_t = max(anim_t, 16.5)
                    room.aurora_enabled = True
                    room.fireflies_enabled = True
                    room.pattern_idx = 1
                    room.fire_flare = 1.0
                    room.trigger_santa_flight()
                    room.trigger_shooting_star()
                    room.trigger_window_firework()
                    room.spawn_spark_burst(172.0, 88.0, count=34, flame_style=False)
                    play_sfx("firework")
                    notify(["Christmas Eve Wish!"], dur=2.4)
                elif event.key in (pygame.K_h, pygame.K_SLASH):
                    notify(
                        [
                            "C / 1-4: Themes  |  I: Winter Frost  |  L: Light Pattern  |  B: Fire Color",
                            "A: Aurora  |  S: Blizzard  |  E: Fireflies  |  K: Window Fireworks",
                            "F: Stoke Fire  |  G: Santa Sleigh  |  D: Midnight Dimmer",
                            "W: Wish Finale  |  N/R: Finale/Replay  |  Drag/Click: Sparkle Magic",
                        ],
                        dur=5.0,
                    )
            elif event.type == pygame.VIDEORESIZE:
                win_w, win_h = max(240, event.w), max(290, event.h)
                screen = pygame.display.set_mode((win_w, win_h), pygame.RESIZABLE)

        if not paused:
            anim_t = (anim_t + dt) % LOOP
            room.step_effects(dt, anim_t)
        if toast_timer > 0.0:
            toast_timer = max(0.0, toast_timer - dt)

        hdr = room.render_hdr(anim_t)
        u8_wh = np.ascontiguousarray((hdr * 255.0).astype(np.uint8).transpose(1, 0, 2))
        pygame.surfarray.blit_array(low_surf, u8_wh)

        pygame.transform.scale(low_surf, (CANVAS_W, CANVAS_H), canvas_surf)
        canvas_surf.blit(dot_mask_surf, (0, 0), special_flags=pygame.BLEND_RGB_MULT)

        if win_w == CANVAS_W and win_h == CANVAS_H:
            screen.blit(canvas_surf, (0, 0))
        else:
            pygame.transform.smoothscale(canvas_surf, (win_w, win_h), screen)

        if toast_timer > 0.0:
            _draw_transient_badge(screen, toast_font, toast_lines, min(1.0, toast_timer * 2.0))

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    main()
