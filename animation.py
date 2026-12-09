import colorsys
import math
import time
import tkinter
import turtle
from functools import lru_cache

import numpy as np

LAYERS = [8, 12, 16, 16, 12, 8, 4]
NL = len(LAYERS)
NT = NL - 1
CLASS_NAMES = ["Class A", "Class B", "Class C", "Class D"]
INPUT_COLORS = ["#6fd3e8", "#e07fc4", "#e6c26a", "#9a8cf0", "#6fd3e8", "#e6c26a", "#e07fc4", "#7a9cf0"]
LAYER_COLORS = ["#6fd3e8", "#7ab4ee", "#8f9cf0", "#b08cf0", "#e07fc4", "#e6a87a", "#e6c26a"]
WIN_COLOR = "#8ae6b4"
BG = "#04061a"
PANEL = "#171a47"
FONT = "Segoe UI"
MONO = "Consolas"
MAX_FLOWS = 80
SPEED = 0.70

T_IDLE = 0.8
T_INPUT = 1.6
T_STEP = 2.0
T_TRAVEL = 1.35
T_HOLD = 3.5
T_FADE = 1.2
PARTICLE_TIME = 0.8
GLOW_DECAY = 1.0
START = T_IDLE + T_INPUT
OUT_DONE = START + NT * T_STEP
CYCLE = OUT_DONE + T_HOLD + T_FADE

SHORT = ["Input"] + ["Hidden %d" % i for i in range(1, NL - 1)] + ["Output"]
STATUS = [
    "Propagating: %s → %s (%s)" % (SHORT[k], SHORT[k + 1], "Softmax" if k == NT - 1 else "ReLU")
    for k in range(NT)
]


@lru_cache(maxsize=None)
def hex_to_rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def clamp(v):
    if v < 0.0:
        return 0.0
    if v > 1.0:
        return 1.0
    return v


def ramp(t, a, b):
    return clamp((t - a) / (b - a))


def mix(c1, c2, a):
    a = clamp(a)
    r1, g1, b1 = hex_to_rgb(c1)
    r2, g2, b2 = hex_to_rgb(c2)
    return "#%02x%02x%02x" % (
        int(r1 + (r2 - r1) * a),
        int(g1 + (g2 - g1) * a),
        int(b1 + (b2 - b1) * a),
    )


def pastel(r, g, b):
    h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
    s = min(0.6, max(0.36, s))
    v = max(0.9, v)
    r2, g2, b2 = colorsys.hsv_to_rgb(h, s, v)
    return "#%02x%02x%02x" % (int(r2 * 255), int(g2 * 255), int(b2 * 255))


weight_rng = np.random.default_rng(11)
input_rng = np.random.default_rng()
WEIGHTS = [
    weight_rng.normal(0, math.sqrt(2.0 / LAYERS[i]), (LAYERS[i], LAYERS[i + 1]))
    for i in range(NT)
]
WEIGHTS[-1] = WEIGHTS[-1] * 1.5
BIASES = [weight_rng.uniform(0.02, 0.15, LAYERS[i + 1]) for i in range(NT)]
PARAMS = sum(w.size for w in WEIGHTS) + sum(b.size for b in BIASES)


def forward(x):
    acts = [x]
    a = x
    for i in range(NT):
        z = a @ WEIGHTS[i] + BIASES[i]
        if i < NT - 1:
            a = np.maximum(0.0, z)
        else:
            e = np.exp(z - z.max())
            a = e / e.sum()
        acts.append(a)
    return acts


def blend(prev_cols, mag):
    rgb = np.array([hex_to_rgb(c) for c in prev_cols], dtype=float)
    out = []
    for j in range(mag.shape[1]):
        wgt = mag[:, j]
        tot = float(wgt.sum())
        if tot <= 1e-12:
            wgt = np.ones_like(wgt)
            tot = float(wgt.sum())
        c = (wgt[:, None] * rgb).sum(axis=0) / tot
        out.append(pastel(c[0], c[1], c[2]))
    return out


def layer_colors(acts):
    cols = [list(INPUT_COLORS)]
    for k in range(NT):
        mag = np.abs(WEIGHTS[k])
        if acts is not None:
            mag = mag * acts[k][:, None]
        cols.append(blend(cols[k], mag ** 2))
    return cols


def build_flows(acts):
    flows = []
    for k in range(NT):
        strength = np.abs(WEIGHTS[k] * acts[k][:, None])
        peak = float(strength.max())
        items = []
        if peak > 0:
            order = np.argsort(strength, axis=None)[::-1][:MAX_FLOWS]
            for flat in order:
                i, j = divmod(int(flat), LAYERS[k + 1])
                sn = float(strength[i, j]) / peak
                if sn < 0.1:
                    break
                items.append((i, j, sn))
        flows.append(items)
    return flows


def new_sample():
    while True:
        x = input_rng.uniform(0.05, 1.0, LAYERS[0])
        acts = forward(x)
        if all(np.count_nonzero(acts[l]) >= 3 for l in range(1, NL - 1)):
            return acts, build_flows(acts), layer_colors(acts)


screen = turtle.Screen()
screen.setup(0.94, 0.9)
screen.bgcolor(BG)
screen.title("Inside a Neural Network")
screen.tracer(0, 0)
screen.update()

W = max(900, screen.window_width() - 30)
H = max(600, screen.window_height() - 70)
S = H / 820.0
U = H / 100.0

X0 = -0.37 * W
X1 = 0.31 * W
LAYER_X = [X0 + (X1 - X0) * i / (NL - 1) for i in range(NL)]
SP = min(3.45 * U, (X1 - X0) / (NL - 1) * 0.26)
R = SP * 0.40
TOPY = (max(LAYERS) - 1) * SP / 2 + R * 1.2
VAL_FONT = max(6, int(R * 0.55))


def fs(n):
    return max(6, int(round(n * S)))


POS = []
for _L, _n in enumerate(LAYERS):
    _top = (_n - 1) * SP / 2
    POS.append([(LAYER_X[_L], _top - j * SP) for j in range(_n)])

ALL = []
for _L in range(NL):
    for _j, (_x, _y) in enumerate(POS[_L]):
        ALL.append((_L, _j, _x, _y))
OUT_OFFSET = len(ALL) - LAYERS[-1]

bit_rng = np.random.default_rng(3)
BITS = ["".join(bit_rng.choice(["0", "1"], 260)) for _ in range(LAYERS[0])]

static_pen = turtle.Turtle()
static_pen.hideturtle()
static_pen.speed(0)
static_pen.penup()
static_pen.setundobuffer(None)

pen = turtle.Turtle()
pen.hideturtle()
pen.speed(0)
pen.penup()
pen.setundobuffer(None)


def dot(t, size, color):
    t.dot(max(1, int(round(size))), color)


def seg(t, x0, y0, x1, y1, color, width):
    t.color(color)
    t.pensize(width)
    t.goto(x0, y0)
    t.pendown()
    t.goto(x1, y1)
    t.penup()


def ring(t, x, y, r, color, width):
    t.color(color)
    t.pensize(width)
    t.goto(x, y - r)
    t.pendown()
    t.circle(r, steps=22)
    t.penup()


def curve_pts(x0, y0, x1, y1, n):
    pts = []
    for q in range(n + 1):
        t = q / n
        s = t * t * t * (t * (6 * t - 15) + 10)
        pts.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * s))
    return pts


CURVES = {}


def get_curve(k, i, j):
    key = (k, i, j)
    pts = CURVES.get(key)
    if pts is None:
        x0, y0 = POS[k][i]
        x1, y1 = POS[k + 1][j]
        pts = curve_pts(x0, y0, x1, y1, 8)
        CURVES[key] = pts
    return pts


def point_at(pts, prog):
    n = len(pts) - 1
    f = clamp(prog) * n
    m = min(int(f), n - 1)
    fr = f - m
    xa, ya = pts[m]
    xb, yb = pts[m + 1]
    return xa + (xb - xa) * fr, ya + (yb - ya) * fr


def poly(t, pts, prog, color, width):
    n = len(pts) - 1
    f = prog * n
    m = int(f)
    t.color(color)
    t.pensize(width)
    t.goto(pts[0][0], pts[0][1])
    t.pendown()
    for q in range(1, m + 1):
        t.goto(pts[q][0], pts[q][1])
    if m < n:
        xa, ya = pts[m]
        xb, yb = pts[m + 1]
        fr = f - m
        t.goto(xa + (xb - xa) * fr, ya + (yb - ya) * fr)
    t.penup()


def draw_static():
    steps = 56
    rmax = 0.66 * W
    for n in range(steps, 0, -1):
        a = ((1 - n / steps) ** 1.6) * 0.95
        static_pen.goto(0, 0)
        dot(static_pen, 2 * rmax * n / steps, mix(BG, PANEL, a))

    deco = np.random.default_rng(5)
    palette = ["#6fd3e8", "#e07fc4", "#e6c26a", "#9a8cf0"]
    for _ in range(190):
        x = deco.uniform(-W / 2, W / 2)
        y = deco.uniform(-H / 2, H / 2)
        static_pen.goto(x, y)
        dot(static_pen, int(deco.integers(1, 4)), mix(BG, palette[int(deco.integers(0, 4))], deco.uniform(0.12, 0.38)))

    for L in range(NL):
        seg(static_pen, LAYER_X[L], TOPY, LAYER_X[L], -TOPY, mix(BG, LAYER_COLORS[L], 0.07), 1)

    static_cols = layer_colors(None)
    for k in range(NT):
        wmax = float(np.abs(WEIGHTS[k]).max())
        for i in range(LAYERS[k]):
            x0, y0 = POS[k][i]
            for j in range(LAYERS[k + 1]):
                x1, y1 = POS[k + 1][j]
                a = 0.16 + 0.34 * min(1.0, abs(float(WEIGHTS[k][i, j])) / wmax)
                col = mix(BG, mix(static_cols[k][i], static_cols[k + 1][j], 0.5), a)
                poly(static_pen, curve_pts(x0, y0, x1, y1, 14), 1.0, col, 1)

    title = "Inside a Neural Network"
    title_font = (FONT, fs(36), "bold")
    for off, a in ((7, 0.05), (5, 0.08), (4, 0.13), (3, 0.2), (2, 0.3), (1, 0.45)):
        for dx, dy, tint in (
            (-off, 0, "#6fd3e8"),
            (off, 0, "#e07fc4"),
            (0, off, "#9a8cf0"),
            (0, -off, "#e6c26a"),
            (-off, off, "#6fd3e8"),
            (off, -off, "#e07fc4"),
            (off, off, "#9a8cf0"),
            (-off, -off, "#e6c26a"),
        ):
            static_pen.goto(dx, 40 * U + dy)
            static_pen.color(mix(BG, tint, a))
            static_pen.write(title, align="center", font=title_font)
    static_pen.goto(0, 40 * U)
    static_pen.color("#f4f2ff")
    static_pen.write(title, align="center", font=title_font)

    static_pen.goto(0, 35 * U)
    static_pen.color("#e6c26a")
    static_pen.write("Visualizing Forward Propagation", align="center", font=(FONT, fs(16), "normal"))
    seg(static_pen, -0.12 * W, 32.5 * U, -0.04 * W, 32.5 * U, mix(BG, "#6fd3e8", 0.7), 2)
    seg(static_pen, -0.04 * W, 32.5 * U, 0.04 * W, 32.5 * U, mix(BG, "#e07fc4", 0.75), 2)
    seg(static_pen, 0.04 * W, 32.5 * U, 0.12 * W, 32.5 * U, mix(BG, "#e6c26a", 0.75), 2)

    for L in range(NL):
        static_pen.goto(LAYER_X[L], -31.5 * U)
        static_pen.color(mix(BG, LAYER_COLORS[L], 0.9))
        static_pen.write(SHORT[L].upper(), align="center", font=(FONT, fs(11), "bold"))
        tag = "Softmax" if L == NL - 1 else ("ReLU" if L > 0 else "features")
        static_pen.goto(LAYER_X[L], -34.2 * U)
        static_pen.color(mix(BG, "#a8b4d8", 0.7))
        static_pen.write("%d neurons · %s" % (LAYERS[L], tag), align="center", font=(FONT, fs(9), "normal"))

    static_pen.goto(-W / 2 + 3 * U, -48.2 * U)
    static_pen.color(mix(BG, "#9aa8e0", 0.6))
    static_pen.write("a = ReLU(W·x + b)     p = softmax(z)", align="left", font=(FONT, fs(9), "normal"))
    static_pen.goto(W / 2 - 3 * U, -48.2 * U)
    static_pen.write("%s trainable parameters" % format(PARAMS, ","), align="right", font=(FONT, fs(9), "normal"))


def neuron_state(T, acts, fade, winner):
    state = []
    for L in range(NL):
        a = acts[L]
        peak = float(a.max())
        peak = peak if peak > 0 else 1.0
        for j in range(LAYERS[L]):
            v = float(a[j])
            if L == 0:
                s = T_IDLE + j * 0.15
                dur = 0.45
                base = 0.5 + 0.5 * v
            else:
                s = START + (L - 1) * T_STEP + T_TRAVEL + j * 0.02
                dur = 0.35
                if L == NL - 1:
                    base = 0.3 + 0.7 * v / peak
                else:
                    base = 0.4 + 0.6 * v / peak if v > 0 else 0.2
            appear = ramp(T, s, s + dur)
            level = appear * base * fade
            win = L == NL - 1 and j == winner and T >= OUT_DONE
            if win:
                level = (0.9 + 0.1 * math.sin(T * 7)) * fade
            state.append((appear * fade, level, T - s, win))
    return state


def collect(T, flows, cols, fade):
    lines = []
    parts = []
    for k in range(NT):
        s = START + k * T_STEP
        if T < s:
            break
        for (i, j, sn) in flows[k]:
            a0 = s + i * 0.012 + j * 0.02
            a1 = a0 + PARTICLE_TIME
            if T < a0:
                continue
            if T < a1:
                prog = (T - a0) / PARTICLE_TIME
                glow = 1.0
            else:
                prog = 1.0
                glow = 1.0 - (T - a1) / GLOW_DECAY
                if glow <= 0:
                    continue
            col = mix(cols[k][i], cols[k + 1][j], 0.5)
            bright = glow * (0.35 + 0.65 * sn) * fade
            pts = get_curve(k, i, j)
            lines.append((pts, prog, col, bright))
            if prog < 1.0:
                parts.append((pts, prog, col))
    return lines, parts


def status_text(T):
    if T < T_IDLE:
        return "Network idle"
    if T < START:
        return "Encoding input features"
    if T < OUT_DONE:
        return STATUS[min(NT - 1, int((T - START) // T_STEP))]
    if T < OUT_DONE + T_HOLD:
        return "Prediction complete"
    return "Resetting"


def render(T, sample):
    acts, flows, cols = sample
    pen.clear()
    fade = 1.0 - ramp(T, OUT_DONE + T_HOLD, CYCLE)
    winner = int(np.argmax(acts[NL - 1]))
    state = neuron_state(T, acts, fade, winner)
    flat = [cols[L][j] for (L, j, x, y) in ALL]

    for k in range(NT):
        a = START + k * T_STEP
        if a <= T <= a + T_TRAVEL:
            p = ramp(T, a, a + T_TRAVEL)
            x = LAYER_X[k] + (LAYER_X[k + 1] - LAYER_X[k]) * p
            col = LAYER_COLORS[k + 1]
            for d, al in ((-3, 0.04), (-2, 0.07), (-1, 0.12), (0, 0.2), (1, 0.12), (2, 0.07), (3, 0.04)):
                seg(pen, x + d * SP * 0.35, TOPY, x + d * SP * 0.35, -TOPY, mix(BG, col, al * fade), 2)

    for k in range(6, 0, -1):
        for idx, (L, j, x, y) in enumerate(ALL):
            level = state[idx][1]
            if level <= 0.03:
                continue
            boost = 1.4 if state[idx][3] else 1.0
            pen.goto(x, y)
            dot(pen, 2 * R + k * R * 0.55, mix(BG, flat[idx], 0.05 * level * (7 - k) * boost))

    lines, parts = collect(T, flows, cols, fade)
    wide = max(3, int(R * 0.35))
    for (pts, prog, col, bright) in lines:
        if bright > 0.4:
            poly(pen, pts, prog, mix(BG, col, 0.18 * bright), wide)
    for (pts, prog, col, bright) in lines:
        poly(pen, pts, prog, mix(BG, col, 0.9 * bright), 2)

    for (pts, prog, col) in parts:
        for tr in (2, 1):
            pp = prog - tr * 0.05
            if pp > 0:
                px, py = point_at(pts, pp)
                pen.goto(px, py)
                dot(pen, R * 0.4, mix(BG, col, 0.4 / tr))
        px, py = point_at(pts, prog)
        pen.goto(px, py)
        dot(pen, R * 0.95, mix(BG, col, 0.2 * fade))
        dot(pen, R * 0.55, mix(BG, col, 0.55 * fade))
        dot(pen, R * 0.26, mix(col, "#ffffff", 0.85))

    for idx, (L, j, x, y) in enumerate(ALL):
        appear, level, age, win = state[idx]
        col = flat[idx]
        pen.goto(x, y)
        dot(pen, 2 * R + 4, mix("#1c2147", col, level))
        dot(pen, 2 * R, mix("#080b1f", col, 0.12 + 0.5 * level))
        if appear > 0.5:
            pen.goto(x, y - VAL_FONT * 0.85)
            pen.color(mix("#7080a8", "#ffffff", level))
            pen.write("%.2f" % float(acts[L][j]), align="center", font=(FONT, VAL_FONT, "bold"))

    for idx, (L, j, x, y) in enumerate(ALL):
        appear, level, age, win = state[idx]
        if 0 < age < 0.9 and appear > 0.05:
            p = age / 0.9
            ring(pen, x, y, R * (1.15 + 1.5 * p), mix(BG, flat[idx], 0.8 * (1 - p) * fade), 2)
        if win:
            for off in (0.0, 0.5):
                f = (T * 0.9 + off) % 1.0
                ring(pen, x, y, R * (1.2 + 2.0 * f), mix(BG, WIN_COLOR, 0.75 * (1 - f) * fade), 2)

    shift = int(T * 7)
    for i, (x, y) in enumerate(POS[0]):
        o = (shift + i * 11) % 200
        level = state[i][1]
        pen.goto(x - R - 14, y - fs(8) * 0.9)
        pen.color(mix(BG, INPUT_COLORS[i], (0.22 + 0.6 * level) * (1.0 if fade > 0 else 0)))
        pen.write(" ".join(BITS[i][o:o + 12]), align="right", font=(MONO, fs(8), "normal"))

    for j, (x, y) in enumerate(POS[NL - 1]):
        appear = state[OUT_OFFSET + j][0]
        is_win = j == winner and T >= OUT_DONE
        pen.goto(x + R + 16, y - fs(12) * 0.85)
        pen.color(mix(BG, WIN_COLOR if is_win else flat[OUT_OFFSET + j], appear * (0.95 if is_win else 0.6)))
        pen.write(
            "%s  %.1f%%" % (CLASS_NAMES[j], float(acts[NL - 1][j]) * 100),
            align="left",
            font=(FONT, fs(12), "bold" if is_win else "normal"),
        )

    pen.goto(0, -39.5 * U)
    pen.color(mix(BG, "#b4c4f0", 0.8 * fade))
    pen.write(status_text(T), align="center", font=(FONT, fs(11), "italic"))

    vis = ramp(T, OUT_DONE, OUT_DONE + 0.6) * fade
    if vis > 0:
        conf = float(acts[NL - 1][winner])
        pen.goto(0, -45 * U)
        pen.color(mix(BG, WIN_COLOR, vis))
        pen.write(
            "PREDICTION:  %s     |     CONFIDENCE:  %.1f%%" % (CLASS_NAMES[winner], conf * 100),
            align="center",
            font=(FONT, fs(18), "bold"),
        )
        bar = 0.12 * W
        seg(pen, -bar, -48.2 * U, bar, -48.2 * U, mix(BG, "#222b5a", vis), 6)
        seg(pen, -bar, -48.2 * U, -bar + 2 * bar * conf, -48.2 * U, mix(BG, WIN_COLOR, vis), 6)


state = {"idx": -1, "sample": None}
t_start = time.perf_counter()


def frame():
    try:
        now = (time.perf_counter() - t_start) * SPEED
        idx = int(now // CYCLE)
        T = now - idx * CYCLE
        if idx != state["idx"]:
            state["idx"] = idx
            state["sample"] = new_sample()
        render(T, state["sample"])
        screen.update()
        screen.ontimer(frame, 10)
    except (turtle.Terminator, tkinter.TclError):
        return


draw_static()
screen.update()
screen.ontimer(frame, 10)
screen.mainloop()