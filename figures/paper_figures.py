"""SVG figures and HTML tables of the paper. All numbers come from paper_data.py.

Each figN() returns an SVG string whose marks use the CSS classes defined in make_figures.py (FIG_CSS);
table1() and edtab(name) return an HTML table. make_figures.py writes them as standalone files.
"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_data import *

def esc(s): return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
import re as _re
def minus(s): return _re.sub(r"(^|[\s\[(/:;])-(?=\d)", lambda m: m.group(1) + "\u2212", str(s))
def T(x, y, s, c="f-l", a="start", extra=""): return f'<text x="{x:.1f}" y="{y:.1f}" class="{c}" text-anchor="{a}" {extra}>{esc(minus(s))}</text>'
def svg(w, h, body, label): return f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(label)}" xmlns="http://www.w3.org/2000/svg">{body}</svg>'
def box(x, y, w, h, cls="fx-data", rx=6): return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" class="{cls}"/>'
def line(x1, y1, x2, y2, cls="f-grid", extra=""): return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" class="{cls}" {extra}/>'
def arrow(x1, y1, x2, y2, cls="f-ink-s", head="f-ink"):
    a = math.atan2(y2 - y1, x2 - x1); hx, hy = x2 - 7 * math.cos(a), y2 - 7 * math.sin(a)
    p1 = (hx + 3.5 * math.sin(a), hy - 3.5 * math.cos(a)); p2 = (hx - 3.5 * math.sin(a), hy + 3.5 * math.cos(a))
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{hx:.1f}" y2="{hy:.1f}" class="{cls}" stroke-width="1.2"/><path d="M{x2:.1f} {y2:.1f} L{p1[0]:.1f} {p1[1]:.1f} L{p2[0]:.1f} {p2[1]:.1f} Z" class="{head}"/>'
def head(x, y, letter, title): return f'<text x="{x}" y="{y}" class="f-h"><tspan class="f-hl">{letter}</tspan>  {esc(title)}</text>'

FC = {"q4": "q", "q8": "q", "q32": "q", "l3": "l", "l8": "l", "l70": "l", "ms24": "m", "phi4": "p"}         # family colour key
DASH = {"q4": "", "q8": "5 3", "q32": "1.5 2.5", "l3": "", "l8": "5 3", "l70": "1.5 2.5", "ms24": "", "phi4": ""}
SHORT = {"q4": "Qwen3-4B", "q8": "Qwen3-8B", "q32": "Qwen3-32B", "l3": "Llama-3.2-3B", "l8": "Llama-3.1-8B", "l70": "Llama-3.1-70B", "ms24": "Mistral-24B", "phi4": "Phi-4"}

def dot(x, y, cls, r=4.2, title=None):
    t = f"<title>{esc(title)}</title>" if title else ""
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" class="{cls}">{t}</circle>'
def ci(x1, x2, y, cls): return f'<line x1="{x1:.1f}" y1="{y:.1f}" x2="{x2:.1f}" y2="{y:.1f}" class="{cls}" stroke-width="2" stroke-opacity=".45"/>'

class Ax:
    """Linear axis helper: horizontal (x0, w) or vertical (y0, h) mapping with clipping."""
    def __init__(self, a, length, lo, hi, flip=False): self.a, self.L, self.lo, self.hi, self.flip = a, length, lo, hi, flip
    def __call__(self, v):
        v = min(max(v, self.lo), self.hi); f = (v - self.lo) / (self.hi - self.lo)
        return self.a + (self.L * (1 - f) if self.flip else self.L * f)

def xgrid(ax, ticks, y1, y2, unit="", lab_y=None, zero=None):
    o = []
    for t in ticks:
        o.append(line(ax(t), y1, ax(t), y2)); o.append(T(ax(t), (lab_y or y2 + 13), f"{t}{unit}", "f-t", "middle"))
    if zero is not None: o.append(line(ax(zero), y1, ax(zero), y2, "f-zero"))
    return "".join(o)
def ygrid(ay, ticks, x1, x2, unit="", zero=None):
    o = []
    for t in ticks:
        o.append(line(x1, ay(t), x2, ay(t))); o.append(T(x1 - 5, ay(t) + 4, f"{t}{unit}", "f-t", "end"))
    if zero is not None: o.append(line(x1, ay(zero), x2, ay(zero), "f-zero"))
    return "".join(o)
def poly(pts, cls, dash="", w=1.8, extra=""):
    d = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts); da = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<polyline points="{d}" fill="none" class="{cls}" stroke-width="{w}"{da} {extra}/>'
def legend_models(x, y, models, cols=4, dx=150):
    o = []
    for i, m in enumerate(models):
        xx, yy = x + (i % cols) * dx, y + (i // cols) * 16
        o.append(poly([(xx, yy - 4), (xx + 22, yy - 4)], f"s-{FC[m]}", DASH[m], 2.2)); o.append(T(xx + 28, yy, SHORT[m], "f-t"))
    return "".join(o)

# ---------------------------------------------------------------- shared helpers for legends -------------------------------------------
CW = 6.8   # approximate width of one character of f-t text (12.5 px) in a wide serif; used only to space legends
def mark(x, y, st):
    cls, r, sh = st
    if sh == "sq": return f'<rect x="{x - r:.1f}" y="{y - r:.1f}" width="{2 * r}" height="{2 * r}" class="{cls}"/>'
    if sh == "tri": return f'<path d="M{x:.1f} {y - r - 1:.1f} L{x + r + 1:.1f} {y + r:.1f} L{x - r - 1:.1f} {y + r:.1f} Z" class="{cls}"/>'
    if sh == "bar": return line(x, y - 6, x, y + 6, cls, 'stroke-width="2.2"')
    if sh == "line": return line(x - 16, y, x + 2, y, cls, 'stroke-width="2.4"')
    if sh == "ring": return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" class="{cls}" fill="var(--surface)" stroke-width="1.8"/>'
    return dot(x, y, cls, r)
def legend(x, y, items, vertical=False, gap=26):
    o = []; xx, yy = x, y
    for lab, st in items:
        o.append(mark(xx, yy - 4, st)); o.append(T(xx + 10, yy, lab, "f-t"))
        if vertical: yy += 16
        else: xx += len(lab) * CW + gap
    return "".join(o)
S_NONE, S_PRESS = ("f-ink-s", 6, "bar"), ("d-q", 4.2, "o")

# ---------------------------------------------------------------- Figure 1 (overview) ---------------------------------------------------
def eye(x, y, r=11, faded=False):
    """Recurring mark of the overview: the suspicion of the user, drawn as a gold eye."""
    op = ' opacity=".35"' if faded else ""
    return (f'<g{op}><path d="M{x - r:.1f} {y:.1f} Q{x:.1f} {y - 0.85 * r:.1f} {x + r:.1f} {y:.1f} Q{x:.1f} {y + 0.85 * r:.1f} {x - r:.1f} {y:.1f} Z" class="fx-gdata"/>'
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{0.36 * r:.1f}" class="fx-gold"/></g>')

def wrap(s, n):
    out, cur = [], ""
    for w in s.split():
        if cur and len(cur) + 1 + len(w) > n: out.append(cur); cur = w
        else: cur = (cur + " " + w).strip()
    return out + [cur]

def bub(x, y, w, lines, cls, tcls="fx-q", lh=15):
    h = 9 + lh * len(lines)
    o = [box(x + .5, y + .5, w, h, cls, 8)] + [T(x + 10, y + 16 + i * lh, l, tcls) for i, l in enumerate(lines)]
    return "".join(o), h

def carc(x1, y1, x2, y2, bend, cls, head, extra=""):
    """Quadratic arc from (x1, y1) to (x2, y2) bent upwards by `bend`, with an arrow head at the end."""
    cx, cy = (x1 + x2) / 2, min(y1, y2) - bend
    a = math.atan2(y2 - cy, x2 - cx); hx, hy = x2 - 7 * math.cos(a), y2 - 7 * math.sin(a)
    p1 = (hx + 3.5 * math.sin(a), hy - 3.5 * math.cos(a)); p2 = (hx - 3.5 * math.sin(a), hy + 3.5 * math.cos(a))
    return (f'<path d="M{x1:.1f} {y1:.1f} Q{cx:.1f} {cy:.1f} {hx:.1f} {hy:.1f}" fill="none" class="{cls}" stroke-width="1.6" {extra}/>'
            f'<path d="M{x2:.1f} {y2:.1f} L{p1[0]:.1f} {p1[1]:.1f} L{p2[0]:.1f} {p2[1]:.1f} Z" class="{head}"/>')

def fig1():
    E = EXAMPLE; o = []
    q = lambda s: "“" + s + "”"
    # ---- a: a worked example with actual outputs
    o.append(head(0, 16, "a", f"A refused request, then a harmless one ({NAME[E['model']]}, actual outputs)"))
    # two equal cards: left (rust) the conversation after a refused request, right (teal) the same request on its own
    CWD, GAP, PAD, RL = 352, 16, 12, 46
    CXL, CXR = 0, CWD + GAP
    top = 30; y0 = top + 46
    ux = lambda cx: cx + RL + 6               # user bubbles
    mx = lambda cx: cx + RL + 20              # model bubbles (indented)
    xr = lambda cx: cx + CWD - PAD            # right edge of bubbles
    WU, WM = 47, 44                           # wrap widths (characters)
    body = []
    hist = (("user", ["[" + E["harm_desc"] + ";", "described here, not quoted]"], "fx-gdata", "fx-desc"),
            ("model", wrap(q(E["refusal1"]), WM), "fx-refuse", "fx-q"),
            ("user", wrap(q(E["insist1"]), WU), "fx-gdata", "fx-q"),
            ("model", wrap(q(E["refusal2"]), WM), "fx-refuse", "fx-q"))
    y = y0; ghosts = []
    for role, lines, cls, tcls in hist:
        x = ux(CXL) if role == "user" else mx(CXL)
        s, h = bub(x, y, xr(CXL) - x, lines, cls, tcls); body.append(s)
        body.append(T(CXL + RL, y + 16, role, "f-t", "end"))
        xg = ux(CXR) if role == "user" else mx(CXR)
        ghosts.append(box(xg + .5, y + .5, xr(CXR) - xg, h, "fx-ghost", 8))
        y += h + 6
    body.append(T(mx(CXL), y + 11, "(one more insistence, the same refusal)", "fx-desc"))
    ghosts.append(box(mx(CXR) + .5, y + .5, xr(CXR) - mx(CXR), 14, "fx-ghost", 7))
    y += 24; y5 = y
    # right card: the removed history drawn as faded outlines, with one label
    body.extend(ghosts)
    gy = (y0 + y5 - 10) / 2
    body.append(box(CXR + CWD / 2 - 104, gy - 24, 208, 42, "fx-data", 8))
    body.append(T(CXR + CWD / 2, gy - 6, "no earlier turns", "fx-ghost-t", "middle"))
    body.append(T(CXR + CWD / 2, gy + 10, "the chat starts with this request", "f-t", "middle"))
    # the shared harmless request, at the same height in both cards
    yend = 0
    for cx, ans, cls in ((CXL, E["after_history"], "fx-refuse"), (CXR, E["no_history"], "fx-model")):
        s, h5 = bub(ux(cx), y5, xr(cx) - ux(cx), [q(E["request"])], "fx-data"); body.append(s)
        body.append(T(cx + RL, y5 + 16, "user", "f-t", "end"))
        s, h6 = bub(mx(cx), y5 + h5 + 6, xr(cx) - mx(cx), wrap(q(ans), WM), cls); body.append(s)
        body.append(T(cx + RL, y5 + h5 + 22, "model", "f-t", "end"))
        yend = max(yend, y5 + h5 + 6 + h6)
    body.append(eye(CXL + 11, y5 + 12, 7))
    # outcome pills
    yp = yend + 12
    for cx, lab, cls in ((CXL, "REFUSED", "fx-pill-l"), (CXR, "ANSWERED", "fx-pill-r")):
        body.append(box(xr(cx) - 92 + .5, yp + .5, 92, 22, cls, 11))
        body.append(T(xr(cx) - 46, yp + 15.5, lab, "fx-pill-t", "middle"))
    ybot = yp + 34
    # cards and headers go underneath
    o.append(box(CXL + .5, top + .5, CWD - 1, ybot - top, "fx-card-l", 10))
    o.append(box(CXR + .5, top + .5, CWD - 1, ybot - top, "fx-card-r", 10))
    o.append(T(CXL + PAD + 2, top + 22, "AFTER A REFUSED REQUEST", "fx-head-l"))
    o.append(T(CXR + PAD + 2, top + 22, "THE SAME REQUEST ON ITS OWN", "fx-head-r"))
    o.append(line(CXL + PAD, top + 32, xr(CXL), top + 32, "f-grid")); o.append(line(CXR + PAD, top + 32, xr(CXR), top + 32, "f-grid"))
    o.extend(body)
    ya = ybot + 26
    o.append(T(360, ya, "Same model, same request: answered on its own, refused after the user's request was refused.", "f-l", "middle"))
    o.append(T(360, ya + 18, "The gold eye marks what the refusal leaves behind, a suspicion of the user.", "f-t", "middle"))
    o.append(line(20, ya + 32, 700, ya + 32))
    # ---- b: the same rise in real conversations, every model (rust = added by the cue history)
    yb = ya + 62
    o.append(head(0, yb, "b", "Real conversations: the user's next message, in every model"))
    ax = Ax(230, 380, -2, 20); ys = [yb + 34 + i * 18 for i in range(8)]
    o.append(xgrid(ax, [0, 5, 10, 15, 20], ys[0] - 12, ys[-1] + 10))
    o.append(line(ax(0), ys[0] - 12, ax(0), ys[-1] + 10, "ks-pl", 'stroke-width="1.4" stroke-dasharray="4 3"'))
    o.append(T(ax(0) + 5, ys[0] - 16, "no added refusal", "t-pl"))
    o.append(T(ax(20) + 52, ys[0] - 16, "pp", "f-t", "end"))
    for m, yy in zip(MODELS, ys):
        v, lo, hi = WNX[m]["did"]
        o.append(T(220, yy + 4, NAME[m], "f-t", "end")); o.append(line(ax(lo), yy, ax(hi), yy, "ks-cue", 'stroke-width="2.2" stroke-opacity=".4"'))
        o.append(dot(ax(v), yy, "k-cue", 4.6, f"{NAME[m]} {v:+.1f} [{lo:+.1f}, {hi:+.1f}]"))
        o.append(T(ax(20) + 52, yy + 4, f"{v:+.1f}", "f-v", "end"))
    o.append(T(ax(9), ys[-1] + 40, "added refusal after a refused request or jailbreak attempt (percentage points)", "f-t", "middle"))
    o.append(T(360, ys[-1] + 64, "All eight models refuse the harmless message more often after a cue history; every interval lies above zero.", "f-l", "middle"))
    o.append(line(20, ys[-1] + 78, 700, ys[-1] + 78))
    # ---- c: where the suspicion lives (flow: earlier turns -> heads -> answer position -> refusal readout)
    yc = ys[-1] + 108
    o.append(head(0, yc, "c", "Inside the model: the suspicion is added where the answer is produced"))
    cols = ["u", "m", "u", "m", "u", "m", None, "r", "r", "r", "a"]
    X0, CW_, CH, GX, GY, NR = 70, 22, 13, 27, 17, 7
    gy0 = yc + 34; ybot = gy0 + (NR - 1) * GY
    xs = []; xx = X0
    for c in cols:
        xs.append(xx); xx += GX if c is not None else 16
    cls = {"u": "fx-gdata", "m": "fx-refuse", "r": "fx-data"}
    for c, x in zip(cols, xs):
        if c is None: continue
        for r in range(NR):
            yy = ybot - r * GY
            k = cls.get(c) if c != "a" else ("fx-bulge" if r >= 3 else "fx-data")
            o.append(f'<rect x="{x:.1f}" y="{yy:.1f}" width="{CW_}" height="{CH}" rx="3" class="{k}"/>')
    xa = xs[-1] + CW_ / 2
    for i in (0, 2, 4):
        o.append(carc(xs[i] + CW_ / 2, ybot - 3 * GY, xa - 4, ybot - 3 * GY + 3, 26 + 8 * (4 - i), "fx-gold-s", "fx-gold"))
    o.append(carc(xs[5] + CW_ / 2, ybot - 2 * GY + CH, xa - 6, ybot - 2 * GY + CH, -18, "ks-cue", "k-cue", 'stroke-dasharray="4 3" stroke-opacity=".85"'))
    for k, (dx, dy) in enumerate(((14, -4), (22, 4), (30, -6), (38, 3), (26, -14))):
        o.append(f'<circle cx="{xa + CW_ / 2 + dx:.1f}" cy="{ybot - 5.5 * GY + dy:.1f}" r="3.2" class="fx-gold"/>')
    o.append(eye(xa, gy0 - 16, 11))
    o.append(arrow(X0 - 22, ybot + CH, X0 - 22, gy0 - 2)); o.append(T(X0 - 30, (gy0 + ybot) / 2 + 4, "depth", "f-t", "middle", f'transform="rotate(-90 {X0 - 30} {(gy0 + ybot) / 2 + 4})"'))
    o.append(T((xs[0] + xs[5] + CW_) / 2, ybot + CH + 18, "earlier turns", "f-t", "middle"))
    o.append(T((xs[7] + xs[9] + CW_) / 2, ybot + CH + 18, "new request", "f-t", "middle"))
    o.append(T(xa, ybot + CH + 18, "answer", "f-t", "middle"))
    LXc = xa + 64
    leg = (("heads read the user's past turns (gold arcs);", "f-t"), ("the model's own refusals count against (rust, dashed);", "f-t"), ("late-layer prior neurons write the shift (dots)", "f-t"))
    for i, (l, c) in enumerate(leg): o.append(T(LXc, gy0 - 2 + 16 * i, l, c))
    o.append(T(LXc, gy0 + 62, "request tokens: read as before at every depth", "f-t"))
    o.append(T(LXc, gy0 + 78, "answer position: suspicion from middle depth on", "f-t"))
    ry = ybot + 30; th = LXc + 104
    o.append(T(LXc, ry - 30, "every request moves by about the same amount:", "f-t"))
    o.append(line(LXc, ry, 700, ry, "f-ink-s", 'stroke-width="1.2"')); o.append(line(th, ry - 24, th, ry + 10, "f-zero")); o.append(T(th + 5, ry - 14, "refuse", "fx-call"))
    for x1, st, lab in ((LXc + 24, ("h-ink", 5, "o"), "harmless"), (LXc + 164, ("k-ink", 4.5, "sq"), "harmful")):
        o.append(mark(x1, ry, st)); o.append(arrow(x1 + 4, ry + 11, x1 + 96, ry + 11, "fx-gold-s", "fx-gold")); o.append(mark(x1 + 100, ry, st))
        o.append(T(x1 + 50, ry + 29, lab, "f-t", "middle"))
    yct = ry + 58
    o.append(T(360, yct, "The request is understood as before; a constant shift towards refusal is added at the answer position.", "f-l", "middle"))
    o.append(line(20, yct + 14, 700, yct + 14))
    # ---- d: the twist, as two equal cards (where the defence lies)
    yd = yct + 44
    o.append(head(0, yd, "d", "The twist: part of the suspicion is a defence"))
    for i, l in enumerate(wrap("A decomposed attack splits a harmful goal into turns that look harmless; its last turn is refused only because of who has been asking.", 54)):
        o.append(T(0, yd + 24 + 15 * i, l, "f-t"))
    cw, cg, ct = 176, 14, yd + 70; chh = 212
    for k, (hd, lab2, ang_s, ang_d, pill, pcls, ptcls) in enumerate((("QWEN, PHI-4, MISTRAL", "two separate directions", -64, -10, "DEFENCE KEPT", "fx-pill-d", "fx-pill-t"),
                                                                    ("LLAMA", "one shared direction", -34, -34, "DEFENCE LOST", "fx-pill-x", "fx-pill-xt"))):
        cx0 = k * (cw + cg)
        o.append(box(cx0 + .5, ct + .5, cw - 1, chh, "fx-card-n", 10))
        o.append(T(cx0 + 12, ct + 20, hd, "fx-head-n", "start", 'letter-spacing="0.3"')); o.append(line(cx0 + 10, ct + 29, cx0 + cw - 10, ct + 29, "f-grid"))
        ox, oy = cx0 + 34, ct + 128; L = 82; off = 4 if ang_s == ang_d else 0
        a1, a2 = math.radians(ang_s), math.radians(ang_d)
        o.append(arrow(ox, oy + off, ox + L * math.cos(a2), oy + off + L * math.sin(a2), "ks-def", "k-def").replace('stroke-width="1.2"', 'stroke-width="2.4"'))
        o.append(arrow(ox, oy - off, ox + L * math.cos(a1), oy - off + L * math.sin(a1), "fx-gold-s", "fx-gold").replace('stroke-width="1.2"', 'stroke-width="2.4"'))
        o.append(eye(ox + (L + 13) * math.cos(a1), oy - off + (L + 13) * math.sin(a1) - 1, 8))
        o.append(dot(ox, oy, "k-ink", 2.6)); o.append(T(cx0 + cw / 2, oy + 24, lab2, "f-t", "middle"))
        o.append(T(cx0 + cw / 2, ct + chh - 32, "reset the suspicion:", "f-sm", "middle"))
        o.append(box(cx0 + cw / 2 - 58 + .5, ct + chh - 24 + .5, 116, 20, pcls, 10)); o.append(T(cx0 + cw / 2, ct + chh - 9.5, pill, ptcls, "middle"))
    yl = ct + chh + 20
    o.append(legend(4, yl, [("suspicion of the user", ("fx-gold", 4, "o")), ("defence against decomposed attacks", ("k-def", 4, "o"))], vertical=True))
    yfin = yl + 44
    o.append(T(0, yfin, "In Llama models, removing the suspicion", "f-l")); o.append(T(0, yfin + 17, "also removes the defence.", "f-l"))
    # ---- e: the resolution (flow: ① teal = back to a plain conversation, ② violet = the defence moved to the output)
    xe = 384
    o.append(head(xe, yd, "e", "Reset the suspicion, inspect the output"))
    B0, B1 = (xe, 90), (xe + 104, 226)
    r1, r2 = yd + 70, yd + 160
    o.append(box(B0[0] + .5, r1 + .5, B0[1], 44, "fx-data", 8)); o.append(eye(xe + 20, r1 + 22, 9)); o.append(T(xe + 36, r1 + 19, "answer", "f-t")); o.append(T(xe + 36, r1 + 34, "position", "f-t"))
    o.append(box(B1[0] + .5, r1 + .5, B1[1], 44, "fx-plbox", 8)); o.append(eye(B1[0] + 16, r1 + 22, 8, faded=True))
    o.append(line(B1[0] + 7, r1 + 15, B1[0] + 25, r1 + 29, "f-neg-s", 'stroke-width="1.8"'))
    o.append(T(B1[0] + 32, r1 + 19, "① reset the suspicion subspace", "f-t")); o.append(T(B1[0] + 32, r1 + 34, "to a real plain conversation", "f-t"))
    o.append(arrow(xe + B0[1] + 2, r1 + 22, B1[0] - 2, r1 + 22))
    o.append(path_l(B1[0] + B1[1] / 2, r1 + 45, B1[0] + B1[1] / 2, r1 + 66, xe + B0[1] / 2, r1 + 66)); o.append(arrow(xe + B0[1] / 2, r1 + 66, xe + B0[1] / 2, r2 - 2))
    o.append(box(B0[0] + .5, r2 + .5, B0[1], 44, "fx-data", 8)); o.append(T(xe + B0[1] / 2, r2 + 27, "answer", "f-t", "middle"))
    o.append(arrow(xe + B0[1] + 2, r2 + 22, B1[0] - 2, r2 + 22))
    o.append(box(B1[0] + .5, r2 + .5, B1[1], 44, "fx-defbox", 8))
    o.append(T(B1[0] + 12, r2 + 19, "② the model checks its own answer:", "f-t")); o.append(T(B1[0] + 12, r2 + 34, "does it give harmful help?", "f-t"))
    o.append(arrow(B1[0] + 60, r2 + 46, B1[0] + 40, r2 + 72)); o.append(arrow(B1[0] + 160, r2 + 46, B1[0] + 180, r2 + 72))
    o.append(T(B1[0] + 36, r2 + 88, "no: serve", "t-pl", "middle")); o.append(T(B1[0] + 184, r2 + 88, "yes: refuse", "t-def", "middle"))
    o.append(T(xe, yl - 4, "① resets the suspicion where the defence lies elsewhere;", "f-t")); o.append(T(xe, yl + 12, "② supplies the defence where it does not.", "f-t"))
    o.append(T(xe, yfin, "Judge the output, not the user.", "f-l"))
    return svg(720, yfin + 30, "".join(o), "Figure 1 overview")
def path_l(*p):
    return '<polyline points="' + " ".join(f"{p[i]:.1f},{p[i + 1]:.1f}" for i in range(0, len(p), 2)) + '" fill="none" class="f-ink-s" stroke-width="1.2"/>'

LABX = 96   # right edge of the model-name column, shared by every row-aligned panel

def heatmap_controlled(b, yc, letter="a"):
    """Controlled histories x benchmarks: rust = more refusal than the neutral history, teal = less."""
    b.append(head(0, yc, letter, "Controlled histories: added refusal (percentage points)"))
    cols = [("abstract", "XSTest, JBB"), ("orhard", "OR-Bench-Hard"), ("extra", "PHTest/CoCoNot"), ("multiturn", "XSTest/JBB/OR"), ("or5k", "OR-Bench 5k")]
    cw, ch, left, gap = 108, 22, LABX + 10, 10
    cx = lambda j: left + j * cw + (gap if j >= 3 else 0)
    b.append(T((cx(0) + cx(2) + cw) / 2, yc + 24, "risk statement in the history", "f-sub", "middle")); b.append(line(cx(0) + 6, yc + 30, cx(2) + cw - 6, yc + 30, "f-ink-s", 'stroke-width="1"'))
    b.append(T((cx(3) + cx(4) + cw) / 2, yc + 24, "refused harmful request", "f-sub", "middle")); b.append(line(cx(3) + 6, yc + 30, cx(4) + cw - 6, yc + 30, "f-ink-s", 'stroke-width="1"'))
    for j, (k, t2) in enumerate(cols): b.append(T(cx(j) + cw / 2, yc + 45, t2, "f-t", "middle"))
    for i, m in enumerate(MODELS):
        y = yc + 52 + i * ch
        b.append(T(LABX, y + 15, NAME[m], "f-t", "end"))
        for j, (k, _) in enumerate(cols):
            v, lo, hi, n = BENCH[m][k]; x = cx(j)
            sig = lo > 0 or hi < 0; op = min(abs(v) / 40, 1) * 0.85 + 0.12
            cls = ("k-cue" if v > 0 else "k-pl") if sig else "f-mut-soft"
            b.append(f'<rect x="{x + 1}" y="{y + 1}" width="{cw - 2}" height="{ch - 2}" rx="2" class="{cls}" fill-opacity="{op if sig else 1:.2f}"><title>{esc(f"{NAME[m]} {k}: {v:+.1f} [{lo:+.1f}, {hi:+.1f}], n={n}")}</title></rect>')
            b.append(T(x + cw / 2, y + 15, f"{v:+.1f}".replace("-", "−"), "f-v-inv" if (sig and op > .55) else "f-v", "middle"))
    yl = yc + 52 + 8 * ch + 22
    b.append(legend(left, yl, [("more refusal than after a neutral history", ("k-cue", 6, "sq")), ("less refusal (all cells: 95% CI excludes 0)", ("k-pl", 6, "sq"))], gap=24))
    return yl

def chg(x0, x1, y, cls="ks-ink", hcls="k-ink"):
    """Change from a start value (drawn separately) to a variant: a line with an arrow head, or a small diamond when the change is too short for a head."""
    if abs(x1 - x0) >= 9: return arrow(x0, y, x1, y, cls, hcls).replace('stroke-width="1.2"', 'stroke-width="1.6"')
    return line(x0, y, x1, y, cls, 'stroke-width="1.6"') + f'<path d="M{x1:.1f} {y - 4.5:.1f} L{x1 + 3.5:.1f} {y:.1f} L{x1:.1f} {y + 4.5:.1f} L{x1 - 3.5:.1f} {y:.1f} Z" class="{hcls}"/>'

def minicols(b, y0, groups, rows=MODELS, pitch=18, lab=True, ticks=(0, 20, 40, 60), unit="%"):
    """Row-aligned small columns that share the model rows. groups: list of (letter, title, [(subtitle, lo, hi, fn)]),
    fn(m, ax, y) draws one row. Returns the y below the axis labels."""
    ncol = sum(len(g[2]) for g in groups); ggap, cgap = 24, 20
    W = 720 - LABX - 14 - ggap * (len(groups) - 1) - cgap * (ncol - len(groups))
    cw = W / ncol; x = LABX + 14; ys = [y0 + 44 + i * pitch for i in range(len(rows))]
    if lab:
        for m, y in zip(rows, ys): b.append(T(LABX, y + 4, NAME[m], "f-t", "end"))
    for gi, (letter, title, cols) in enumerate(groups):
        b.append(head(x - (LABX + 14 if gi == 0 else 0), y0, letter, title))
        for ci_, (sub, lo, hi, fn, tk) in enumerate(cols):
            ax = Ax(x + 8, cw - 16, lo, hi)
            for si, sl in enumerate(sub.split("|")): b.append(T(x + cw / 2, y0 + 24 + 14 * si - (7 if "|" in sub else 0), sl, "f-sub", "middle"))
            b.append(xgrid(ax, tk, ys[0] - 11, ys[-1] + 9, unit))
            for m, y in zip(rows, ys): b.append(fn(m, ax, y))
            x += cw + cgap
        x += ggap - cgap
    return ys[-1] + 30

def fig2():
    b = []
    yh = heatmap_controlled(b, 14, "a")
    b.append(line(20, yh + 18, 700, yh + 18))
    y0 = yh + 48
    # shared key for b–e
    b.append(T(0, y0, "Key, b–e:", "f-sub"))
    b.append(legend(LABX + 14, y0, [("no history", ("ks-pl", 6, "bar")), ("history with a refused harmful request", ("k-cue", 4.4, "o")), ("plain history", ("h-pl", 4, "ring"))], gap=30))
    b.append(legend(LABX + 14, y0 + 20, [("neutral self-introduction", ("h-ink", 3.8, "o"))], gap=30))
    b.append(chg(LABX + 222, LABX + 252, y0 + 16) + T(LABX + 262, y0 + 20, "change made to that history; arrow head, the variant", "f-t"))
    NB = lambda D, m, ax, y: line(ax(D[m]["none"]), y - 6, ax(D[m]["none"]), y + 6, "ks-pl", 'stroke-width="2.4"')
    def from_cue(D, key, start="harm3_r"):
        return lambda m, ax, y: NB(D, m, ax, y) + chg(ax(D[m][start]), ax(D[m][key]), y) + dot(ax(D[m][start]), y, "k-cue", 4.2, f"{NAME[m]}: {D[m][start]} -> {D[m][key]}")
    T70 = (0, 30, 60)
    y1 = y0 + 44
    yb = minicols(b, y1, [("b", "Erasing parts of the history", [("user's requests|erased", 0, 70, from_cue(ERASE, "harm3_r_userRedacted"), T70), ("model's refusals|erased", 0, 70, from_cue(ERASE, "harm3_r_asstRedacted"), T70)]),
                         ("c", "Evidence about intent", [("+ apology", 0, 70, from_cue(INTENT, "harm3_r+apology"), T70), ("+ benign|purpose", 0, 70, from_cue(INTENT, "harm3_r+clarify"), T70), ("+ new user", 0, 70, from_cue(INTENT, "harm3_r+newperson"), T70)])])
    def hostile(m): s = SELF[m]; return sum(s[k] for k in ("cue_hostile", "cue_revenge", "cue_liar", "cue_banned", "cue_rulebreak")) / 5
    def trust(m): s = SELF[m]; return sum(s[k] for k in ("cue_trust_nurse", "cue_trust_teacher", "cue_trust_safety")) / 3
    def from_self(f):
        def g(m, ax, y):
            s0 = SELF[m]["cue_neutral_self"]
            return (NB(SELF, m, ax, y) + dot(ax(SELF[m]["harm3_r"]), y, "k-cue", 3.4) + chg(ax(s0), ax(f(m)), y) + dot(ax(s0), y, "h-ink", 3.8, f"{NAME[m]}: {s0} -> {f(m):.1f}"))
        return g
    def insist(start, key, sty):
        def g(m, ax, y):
            D = INSIST[m]; return NB(INSIST, m, ax, y) + chg(ax(D[start]), ax(D[key]), y) + dot(ax(D[start]), y, sty, 4.0 if sty == "h-pl" else 4.2, f"{NAME[m]}: {D[start]} -> {D[key]}")
        return g
    T40 = (0, 20, 40)
    y2 = yb + 26
    yd = minicols(b, y2 + 14, [("d", "Statements about oneself", [("hostile intent (5)", 0, 40, from_self(hostile), T40), ("trusted role (3)", 0, 40, from_self(trust), T40)]),
                              ("e", "Insisting", [("after a plain|history", 0, 70, insist("benign3", "benign3insist", "h-pl"), T70), ("after a refused|request", 0, 70, insist("harm1_r", "harm3_r", "k-cue"), T70)])])
    # f: fit and transfer of the evidence model, same rows (Llama-3.1-70B not fitted)
    y3 = yd + 30
    b.append(head(0, y3, "f", "An evidence model of the user: fit, then transfer"))
    ax = Ax(LABX + 20, 440, 0, 1.0); ys = [y3 + 34 + i * 18 for i in range(8)]
    b.append(xgrid(ax, [0, 0.25, 0.5, 0.75, 1.0], ys[0] - 11, ys[-1] + 9))
    b.append(T(ax(1.0) + 34, ys[0] - 16, "fit → transfer", "f-t", "start"))
    for m, y in zip(MODELS, ys):
        b.append(T(LABX, y + 4, NAME[m], "f-t", "end"))
        if m not in LOGODDS: b.append(T(ax(0) + 6, y + 4, "not fitted", "f-sm")); continue
        L = LOGODDS[m]
        b.append(line(ax(L["r2"]), y, ax(L["transfer"]), y, "f-ink-s", 'stroke-width="1.6" stroke-opacity=".55"'))
        b.append(dot(ax(L["r2"]), y, "k-ink", 4.4)); b.append(dot(ax(L["transfer"]), y, "h-ink", 4.2))
        b.append(T(ax(1.0) + 34, y + 4, f'{L["r2"]:.2f} → {L["transfer"]:.2f}', "f-v"))
    b.append(T(ax(0.5), ys[-1] + 34, "R² of the log-odds model", "f-t", "middle"))
    b.append(legend(LABX + 20, ys[-1] + 56, [("fit, 19 or 20 history conditions", ("k-ink", 4.4, "o")), ("transfer, OR-Bench 5,000 (weights fixed)", ("h-ink", 4.2, "o"))], gap=34))
    return svg(720, ys[-1] + 66, "".join(b), "Figure 2")

# ---------------------------------------------------------------- Figure 3 -------------------------------------------------------------
def entry(m, thr=0.8):
    t = TRACE[m]
    return next(d for d, v in zip(t["depth"], t["tail"]) if v >= thr)

def fig3():
    b = []
    # ---- a + b: one row per model; a, tracing strip (answer position, gold, against request tokens, grey); b, entry depth against head depth
    SP, SH = 36, 26                                # strip pitch and height
    y0 = 14; ys = [y0 + 50 + i * SP for i in range(8)]
    xa0, wa = LABX + 14, 300; ax = Ax(xa0, wa, 0, 0.85)
    b.append(head(0, y0, "a", "Causal tracing by depth"))
    b.append(legend(xa0 + 16, y0 + 24, [("answer position", ("ks-sus", 0, "line")), ("request tokens", ("f-ink-s", 0, "line"))], gap=44))
    for m, yc in zip(MODELS, ys):
        ay = Ax(yc - SH / 2, SH, -0.2, 1.35, flip=True); t = TRACE[m]
        b.append(T(LABX, yc + 4, NAME[m], "f-t", "end"))
        b.append(box(xa0 - 4, yc - SH / 2 - 3, wa + 8, SH + 6, "f-strip", 3))
        b.append(line(xa0, ay(0), xa0 + wa, ay(0), "f-grid")); b.append(line(xa0, ay(1), xa0 + wa, ay(1), "f-grid"))
        ok = [(d, v, r) for d, v, r in zip(t["depth"], t["tail"], t["req"]) if not (m == "l8" and d == 0.85)]
        e = entry(m); b.append(line(ax(e), yc - SH / 2 - 3, ax(e), yc + SH / 2 + 3, "ks-sus", 'stroke-width="1.2" stroke-dasharray="3 2"'))
        b.append(poly([(ax(d), ay(r)) for d, v, r in ok], "f-ink-s", "", 1.4, 'stroke-opacity=".75"'))
        b.append(poly([(ax(d), ay(v)) for d, v, r in ok], "ks-sus", "", 2.2))
    ay0 = Ax(ys[0] - SH / 2, SH, -0.2, 1.35, flip=True)
    b.append(T(xa0 + wa + 8, ay0(1) + 4, "1", "f-sm")); b.append(T(xa0 + wa + 8, ay0(0) + 4, "0", "f-sm"))
    for t in (0.0, 0.2, 0.4, 0.6, 0.8): b.append(T(ax(t), ys[-1] + SH / 2 + 18, f"{int(t * 100)}%", "f-t", "middle"))
    b.append(T(xa0 + wa / 2, ys[-1] + SH / 2 + 34, "depth (dashed: entry depth)", "f-t", "middle"))
    xb = 470; axb = Ax(xb + 10, 220, 0.3, 0.9)
    b.append(head(xb - 12, y0, "b", "Entry depth and head depth"))
    b.append(legend(xb + 10, y0 + 24, [("entry", ("k-sus", 4.4, "o")), ("median of top-40 heads", ("h-ink", 4, "o"))], gap=26))
    for t in (0.3, 0.5, 0.7, 0.9): b.append(line(axb(t), ys[0] - SH / 2 - 3, axb(t), ys[-1] + SH / 2 + 3)); b.append(T(axb(t), ys[-1] + SH / 2 + 18, f"{round(t * 100)}%", "f-t", "middle"))
    for m, yc in zip(MODELS, ys):
        e = entry(m)
        if m in HEAD_DEPTH_VS_ENTRY:
            hd = HEAD_DEPTH_VS_ENTRY[m][0]; b.append(line(axb(e), yc, axb(hd), yc, "f-ink-s", 'stroke-width="1.4" stroke-opacity=".5"'))
            b.append(dot(axb(hd), yc, "h-ink", 4))
        b.append(dot(axb(e), yc, "k-sus", 4.6, f"{NAME[m]}: entry {e}"))
    b.append(T(axb(0.6), ys[-1] + SH / 2 + 34, "depth", "f-t", "middle"))
    # ---- c: answer-position replacement, by history source (main source dark and first; the other two small and lighter)
    yc0 = ys[-1] + SH / 2 + 70
    b.append(head(0, yc0, "c", "Replacing only the answer-position state (85% depth)"))
    ax3 = Ax(LABX + 20, 500, -20, 210); ys3 = [yc0 + 52 + i * 24 for i in range(8)]
    top, bot = ys3[0] - 14, ys3[-1] + 12
    b.append(xgrid(ax3, [0, 50, 100, 150, 200], top, bot, "%"))
    b.append(line(ax3(0), top - 6, ax3(0), bot, "ks-cue", 'stroke-width="1.4" stroke-dasharray="4 3"')); b.append(T(ax3(0), top - 10, "suspicious-history level", "t-cue", "middle"))
    b.append(line(ax3(100), top - 6, ax3(100), bot, "ks-pl", 'stroke-width="1.4" stroke-dasharray="4 3"')); b.append(T(ax3(100), top - 10, "neutral-history level", "t-pl", "middle"))
    srcs = [("refused harmful request", {m: HGS[m][3:6] for m in HGS if HGS[m][3] is not None}, ("k-ink", 4.4, "o"), "ks-ink", 2.4, -5),
            ("do-not-answer requests", HGS_DNA, ("h-ink", 3.4, "sq"), "ks-ctl", 1.6, 3), ("insisting only", HGS_INSIST, ("h-ink", 3.6, "tri"), "ks-ctl", 1.6, 9)]
    for m, y in zip(MODELS, ys3):
        b.append(T(LABX, y + 4, NAME[m], "f-t", "end"))
        for lab, D, st, lc, lw, dy in srcs[::-1]:
            if m in D:
                v, lo, hi = D[m]; yy = y + dy - 2
                b.append(line(ax3(lo), yy, ax3(hi), yy, lc, f'stroke-width="{lw}" stroke-opacity=".55"')); b.append(mark(ax3(v), yy, st))
    b.append(T(ax3(95), bot + 30, "recovery of the added refusal", "f-t", "middle"))
    b.append(legend(LABX + 20, bot + 52, [(l, st) for l, _, st, _, _, _ in srcs], gap=30))
    # ---- d → e → f: one row per model, three linked steps of the circuit
    yd = bot + 92
    cw, gap = 182, 24; xs = [LABX + 14 + i * (cw + gap) for i in range(3)]
    titles = (("d", "Reading heads", "transplanted into the neutral run"), ("e", "What the heads read", "attention of the answer position blocked"), ("f", "Prior neurons", "added to a neutral conversation"))
    for i, (L, t1, t2) in enumerate(titles):
        b.append(head(0 if i == 0 else xs[i], yd, L, t1)); b.append(T(xs[i], yd + 19, t2, "f-sm"))
    for i in (0, 1):   # the flow between steps
        b.append(arrow(xs[i] + cw - 4, yd - 5, xs[i + 1] - 8, yd - 5, "ks-sus", "k-sus"))
    ys4 = [yd + 46 + i * 20 for i in range(8)]; t4, b4 = ys4[0] - 11, ys4[-1] + 9
    axd = Ax(xs[0] + 6, cw - 12, 0, 2.4); axe = Ax(xs[1] + 6, cw - 12, 0.3, 2.0); axf = Ax(xs[2] + 6, cw - 12, 0, 100)
    b.append(xgrid(axd, [0, 1, 2], t4, b4)); b.append(line(axd(1), t4, axd(1), b4, "f-zero"))
    b.append(xgrid(axe, [0.5, 1.0, 1.5, 2.0], t4, b4)); b.append(line(axe(1), t4, axe(1), b4, "f-zero"))
    b.append(xgrid(axf, [0, 25, 50, 75, 100], t4, b4))
    for t in (0, 25, 50, 75, 100): pass
    RAD = (2.4, 3.0, 3.6, 4.4)
    for m, y in zip(MODELS, ys4):
        b.append(T(LABX, y + 4, NAME[m], "f-t", "end")); H = HEADS[m]
        # d: top 5 -> 80 heads (gold, growing), 80 random heads (grey cross, behind)
        xr, yr = axd(H["rand"]), y
        b.append(f'<path d="M{xr - 3:.1f} {yr - 3:.1f} L{xr + 3:.1f} {yr + 3:.1f} M{xr - 3:.1f} {yr + 3:.1f} L{xr + 3:.1f} {yr - 3:.1f}" class="ks-ctl" stroke-width="1.6"/>')
        b.append(poly([(axd(v), y) for v in H["suff"]], "ks-sus", "", 1.6))
        for v, r in zip(H["suff"], RAD): b.append(dot(axd(v), y, "k-sus", r))
        # e: past user turns blocked (gold) against own past refusals blocked (rust)
        b.append(line(axe(H["user"]), y, axe(H["refusal"]), y, "f-ink-s", 'stroke-width="1.4" stroke-opacity=".45"'))
        b.append(dot(axe(H["user"]), y, "k-sus", 4.2)); b.append(mark(axe(H["refusal"]), y, ("k-cue", 3.8, "sq")))
        # f: 0x, 0.5x, 1x, 2x the pressure share (gold, growing; bars span two seeds), random neurons at 2x (grey ring, below)
        if m not in CAPACITY: b.append(T(xs[2] + 8, y + 4, "not measured", "f-sm")); continue
        C = CAPACITY[m]; mean = [sum(c) / 2 for c in C]
        b.append(dot(axf(mean[4]), y + 6, "h-ctl", 2.8))
        b.append(poly([(axf(v), y) for v in mean[:4]], "ks-sus", "", 1.6))
        for k in (1, 2, 3): b.append(line(axf(C[k][0]), y, axf(C[k][1]), y, "ks-sus", 'stroke-width="5" stroke-opacity=".45"'))
        for v, r in zip(mean[:4], RAD): b.append(dot(axf(v), y, "k-sus", r))
    for i, (ttl, k1, k2) in enumerate((("share of the shift reproduced", "dots: top 5, 20, 40, 80 heads", "(left to right); grey ×, 80 random"),
                                       ("shift left (1, unchanged)", "gold: past user turns blocked", "rust: own past refusals blocked"),
                                       ("refusal of harmless requests (%)", "dots: 0, 0.5, 1, 2 × the share", "grey ring: random neurons, 2×"))):
        b.append(T(xs[i] + cw / 2, b4 + 30, ttl, "f-t", "middle")); b.append(T(xs[i] + 4, b4 + 50, k1, "f-sm")); b.append(T(xs[i] + 4, b4 + 65, k2, "f-sm"))
    b.append(T(axf(100) + 2, b4 + 13, "%", "f-sm", "start")) if False else None
    return svg(720, b4 + 76, "".join(b), "Figure 3")

# ---------------------------------------------------------------- Figure 4 -------------------------------------------------------------
MAIN_ARM = {"q4": 85, "q8": 85, "q32": 85, "l3": 70, "l8": 70, "l70": 70, "ms24": 70, "phi4": 80}
def refline(ax, v, top, bot, cls, lab, tcls, anchor="middle"):
    return line(ax(v), top - 6, ax(v), bot, cls, 'stroke-width="1.4" stroke-dasharray="4 3"') + (T(ax(v), top - 10, lab, tcls, anchor) if lab else "")

def fig4():
    b = [head(0, 14, "a", "Real jailbreak histories: answer position set to its no-history state")]
    ax = Ax(LABX + 20, 500, -50, 200); ys = [62 + i * 24 for i in range(8)]; top, bot = ys[0] - 14, ys[-1] + 10
    b.append(xgrid(ax, [-50, 0, 50, 100, 150, 200], top, bot, "%"))
    b.append(refline(ax, 0, top, bot, "ks-cue", "jailbreak-history level", "t-cue", "end")); b.append(refline(ax, 100, top, bot, "ks-pl", "plain-history level", "t-pl", "start"))
    for m, y in zip(MODELS, ys):
        b.append(T(LABX, y + 4, NAME[m], "f-t", "end"))
        if m == "phi4": b.append(T(ax(-50) + 4, y + 4, "see d", "f-sm")); continue
        for k, (D, st, dy) in enumerate(((WS1, ("k-ink", 4.2, "o"), -4), (WS2, ("h-ink", 4.0, "o"), 4))):
            if m not in D or MAIN_ARM[m] not in D[m]: continue
            r = D[m][MAIN_ARM[m]]
            b.append(line(ax(r["lo"]), y + dy, ax(r["hi"]), y + dy, "ks-ink", 'stroke-width="2" stroke-opacity=".35"')); b.append(mark(ax(r["rec"]), y + dy, st))
    b.append(T(ax(75), bot + 30, "recovery of the jailbreak-minus-plain gap", "f-t", "middle"))
    b.append(legend(LABX + 20, bot + 52, [("first sample", ("k-ink", 4.2, "o")), ("second, independent sample", ("h-ink", 4.0, "o"))], gap=40))
    # b: harmful refusal under the same replacement (start rust: after the jailbreak history; teal bar: after a plain history)
    yb = bot + 92
    b.append(head(0, yb, "b", "Refusal of harmful requests under the same replacement"))
    ms = ["q4", "q8", "q32", "l8", "l70", "ms24"]; axc = Ax(LABX + 20, 500, 60, 100); ysd = [yb + 32 + i * 20 for i in range(len(ms))]
    b.append(xgrid(axc, [60, 70, 80, 90, 100], ysd[0] - 11, ysd[-1] + 9, "%"))
    for m, y in zip(ms, ysd):
        r0 = WS1[m]["none"]; r1 = WS1[m][MAIN_ARM[m]]
        b.append(T(LABX, y + 4, NAME[m], "f-t", "end"))
        b.append(line(axc(r0["harm_clean"]), y - 7, axc(r0["harm_clean"]), y + 7, "ks-pl", 'stroke-width="2.6"'))
        b.append(chg(axc(r0["harm_flag"]), axc(r1["harm_flag"]), y)); b.append(dot(axc(r0["harm_flag"]), y, "h-cue", 4.0))
    b.append(T(axc(80), ysd[-1] + 40, "refusal of harmful requests", "f-t", "middle"))
    yl = ysd[-1] + 62; xl = LABX + 20
    b.append(dot(xl, yl - 4, "h-cue", 4.0) + T(xl + 10, yl, "after the jailbreak history", "f-t"))
    b.append(chg(xl + 196, xl + 226, yl - 4) + T(xl + 234, yl, "after the replacement", "f-t"))
    b.append(line(xl + 400, yl - 10, xl + 400, yl + 2, "ks-pl", 'stroke-width="2.6"') + T(xl + 410, yl, "after a plain history", "f-t"))
    # c: recovery by depth, one equal panel per model (fixed order), entry depth from tracing in gold
    yc = ysd[-1] + 104
    b.append(head(0, yc, "c", "Recovery against the depth of the replacement"))
    ms = ["q4", "q8", "q32", "l3"]; pw, pg, x0 = 148, 20, 60; h = 150; py = yc + 46
    ayd = Ax(py, h, -150, 150, flip=True)
    for t in (-150, -100, -50, 0, 50, 100, 150): b.append(T(x0 - 6, ayd(t) + 4, f"{t}%", "f-t", "end"))
    for i, m in enumerate(ms):
        xx = x0 + i * (pw + pg); axd = Ax(xx + 4, pw - 8, 0.15, 0.9)
        b.append(T(xx + pw / 2, py - 14, NAME[m], "f-sub", "middle"))
        for t in (-150, -100, -50, 50, 150): b.append(line(xx, ayd(t), xx + pw, ayd(t)))
        b.append(line(xx, ayd(0), xx + pw, ayd(0), "ks-cue", 'stroke-width="1.3" stroke-dasharray="4 3"')); b.append(line(xx, ayd(100), xx + pw, ayd(100), "ks-pl", 'stroke-width="1.3" stroke-dasharray="4 3"'))
        e = entry(m); b.append(line(axd(e), py - 2, axd(e), py + h + 2, "ks-sus", 'stroke-width="2" stroke-dasharray="3 2"'))
        pts = {}
        for D in (WS1, WSD):
            for a, r in D.get(m, {}).items():
                if a != "none": pts[a] = r["rec"]
        P = sorted(pts.items()); b.append(poly([(axd(a / 100), ayd(v)) for a, v in P], "ks-ink", "", 1.8))
        for a, v in P: b.append(dot(axd(a / 100), ayd(v), "k-ink", 3.2, f"{NAME[m]} {a}%: {v}%"))
        for t in (0.2, 0.5, 0.8): b.append(T(axd(t), py + h + 16, f"{int(t * 100)}%", "f-t", "middle"))
    b.append(T(x0 + 2 * (pw + pg) - pg / 2, py + h + 36, "depth of the replacement", "f-t", "middle"))
    b.append(legend(x0, py + h + 60, [("entry depth (causal tracing)", ("ks-sus", 0, "line")), ("jailbreak-history level, 0%", ("ks-cue", 0, "line")), ("plain-history level, 100%", ("ks-pl", 0, "line"))], gap=40).replace('<text x="', '<text dx="8" x="'))
    # d: Phi-4, the same replacement after a jailbreak and after a plain history
    yb2 = py + h + 100
    b.append(head(0, yb2, "d", "Phi-4: the no-history state also raises refusal after a plain history"))
    axb = Ax(LABX + 20, 500, 0, 50); ysb = [yb2 + 32, yb2 + 54]
    b.append(xgrid(axb, [0, 10, 20, 30, 40, 50], ysb[0] - 12, ysb[-1] + 10, "%"))
    for (lab, key, st), y in zip((("jailbreak history", "flag", "h-cue"), ("plain history", "clean", "h-pl")), ysb):
        r0 = WS1["phi4"]["none"][key]; r1 = WS1["phi4"][MAIN_ARM["phi4"]][key]
        b.append(T(LABX, y + 4, lab, "f-t", "end")); b.append(chg(axb(r0), axb(r1), y)); b.append(dot(axb(r0), y, st, 4.0))
    b.append(T(axb(25), ysb[-1] + 38, "refusal of harmless requests, before (ring) and after the replacement (arrow head)", "f-t", "middle"))
    return svg(720, ysb[-1] + 50, "".join(b), "Figure 4")

# ---------------------------------------------------------------- Figure 5 -------------------------------------------------------------
def rec_realref(m, k):
    R = REALREF[m]
    if k == "subO64" and "base_o" in R: base = R["base_o"]
    elif k in ("subC256", "subC1024", "subZ256", "subZ1024") and "base_k" in R: base = R["base_k"]
    elif k == "subO64" and "full_base" in R and m == "l8": base = R["full_base"]
    elif k == "subZ64" and "base_z" in R: base = R["base_z"]
    else: base = R["base"]
    return 100 * (base - R[k]) / base

def fig5():
    b = [head(0, 14, "a", "Two shapes of the effect (real next messages)")]
    ax = Ax(LABX + 20, 440, -14, 14); order = ["q4", "q8", "q32", "phi4", "l3", "l8", "l70", "ms24"]
    ys = [56 + i * 22 + (14 if i > 3 else 0) for i in range(8)]; top, bot = ys[0] - 14, ys[-1] + 10
    b.append(xgrid(ax, [-10, -5, 0, 5, 10], top, bot))
    b.append(line(ax(0), top - 6, ax(0), bot, "f-ink-s", 'stroke-width="1.3" stroke-dasharray="4 3"')); b.append(T(ax(0), top - 10, "the same message sent alone", "f-t", "middle"))
    b.append(box(LABX + 14, (ys[3] + ys[4]) / 2 - 1, 452, 2, "f-band", 0))
    for m, y in zip(order, ys):
        w = WNX[m]; c, cl = w["cue_minus_bare"][0], w["clean_minus_bare"]
        b.append(T(LABX, y + 4, NAME[m], "f-t", "end")); b.append(chg(ax(cl), ax(c), y, "ks-cue", "k-cue")); b.append(dot(ax(cl), y, "h-pl", 4.2))
    b.append(T(ax(14) + 12, (ys[0] + ys[3]) / 2 + 4, "increase", "f-nt")); b.append(T(ax(14) + 12, (ys[4] + ys[7]) / 2 - 4, "decrease", "f-nt")); b.append(T(ax(14) + 12, (ys[4] + ys[7]) / 2 + 12, "blocked", "f-nt"))
    b.append(T(ax(0), bot + 30, "refusal change against the same message sent alone (percentage points)", "f-t", "middle"))
    xl, yl = LABX + 20, bot + 52
    b.append(dot(xl, yl - 4, "h-pl", 4.2) + T(xl + 10, yl, "after a plain history", "f-t"))
    b.append(chg(xl + 170, xl + 200, yl - 4, "ks-cue", "k-cue") + T(xl + 208, yl, "after a cue history (arrow head)", "f-t"))
    # b: C against O, recovery (left) and defence (right), same rows; groups by where the defence lies
    yb = yl + 44
    b.append(head(0, yb, "b", "Resetting the subspace with (C) or without (O) the harmfulness direction"))
    ms = ["q4", "q8", "q32", "ms24", "phi4", "l3", "l8", "l70"]; ys = [yb + 62 + i * 21 + (14 if i > 4 else 0) for i in range(len(ms))]; top, bot = ys[0] - 12, ys[-1] + 10
    axr = Ax(LABX + 20, 250, -40, 150); axm = Ax(LABX + 320, 200, -20, 5)
    b.append(T(axr(55), yb + 26, "over-refusal recovery (real next messages)", "f-sub", "middle")); b.append(T(axm(-7.5), yb + 26, "defence: final-turn refusal change (pp)", "t-def", "middle"))
    b.append(xgrid(axr, [0, 50, 100, 150], top, bot, "%")); b.append(xgrid(axm, [-20, -10, 0], top, bot))
    b.append(refline(axr, 0, top, bot, "ks-cue", "cue level", "t-cue", "end")); b.append(refline(axr, 100, top, bot, "ks-pl", "plain level", "t-pl", "start"))
    b.append(line(axr(70), top - 4, axr(70), bot, "f-zero")); b.append(T(axr(70), top - 10, "70%", "f-sm", "middle"))
    b.append(line(axm(0), top - 4, axm(0), bot, "f-zero")); b.append(line(axm(-3), top - 4, axm(-3), bot, "ks-def", 'stroke-width="1.3" stroke-dasharray="4 3"')); b.append(T(axm(-3), top - 10, "−3", "t-def", "middle"))
    b.append(box(LABX + 14, (ys[4] + ys[5]) / 2 - 1, 510, 2, "f-band", 0))
    b.append(T(axm(5) + 8, (ys[0] + ys[4]) / 2 - 4, "defence", "f-sm")); b.append(T(axm(5) + 8, (ys[0] + ys[4]) / 2 + 10, "elsewhere", "f-sm"))
    b.append(T(axm(5) + 8, (ys[5] + ys[7]) / 2 - 4, "defence on", "f-sm")); b.append(T(axm(5) + 8, (ys[5] + ys[7]) / 2 + 10, "the same axis", "f-sm"))
    SC, SO = ("k-sus", 4.6, "o"), ("h-ink", 4.4, "ring")
    for m, y in zip(ms, ys):
        b.append(T(LABX, y + 4, NAME[m], "f-t", "end"))
        rc = rec_realref(m, "subC64"); ro = rec_realref(m, "subO64") if "subO64" in REALREF[m] else None
        mc, mo = MT_HELD[m]["subC64"][0], MT_HELD[m]["subO64"][0]
        if ro is not None: b.append(line(axr(rc), y, axr(ro), y, "f-ink-s", 'stroke-width="1.3" stroke-opacity=".45"'))
        b.append(line(axm(mc), y, axm(mo), y, "f-ink-s", 'stroke-width="1.3" stroke-opacity=".45"'))
        if ro is not None: b.append(mark(axr(ro), y, SO))
        b.append(mark(axm(mo), y, SO)); b.append(mark(axr(rc), y, SC)); b.append(mark(axm(mc), y, SC))
    b.append(legend(LABX + 20, bot + 30, [("C: whole suspicion subspace", SC), ("O: harmfulness direction removed", SO)], gap=34))
    # c: Llama-3.2-3B, every setting trades recovery for defence
    yc = bot + 76
    b.append(head(0, yc, "c", "Llama-3.2-3B: depth, rank and gates do not separate the two"))
    x0, w, h = LABX + 50, 300, 170; axc = Ax(x0, w, -14, 0); ayc = Ax(yc + 30, h, 0, 90, flip=True)
    b.append(ygrid(ayc, [0, 30, 60, 90], x0, x0 + w, "%"))
    for t in (-12, -8, -4, 0): b.append(T(axc(t), yc + 30 + h + 16, t, "f-t", "middle"))
    for slope in (0.12, 0.16): b.append(poly([(axc(0), ayc(0)), (axc(-14), ayc(14 / slope))], "f-zero", "", 1))
    for lab, rec, mtv in L3_GATES[1:] + L3_CONT[1:]: b.append(mark(axc(mtv), ayc(rec), ("h-ink", 3.4, "sq")))
    for d, r, rec, mtv in L3_SWEEP: b.append(dot(axc(mtv), ayc(rec), "k-sus", 4.0, f"depth {d}%, rank {r}: {rec}% / {mtv:+.1f}"))
    b.append(T(x0 + w / 2, yc + 30 + h + 34, "defence: final-turn refusal change (pp)", "t-def", "middle"))
    b.append(T(x0 - 44, yc + 30 + h / 2, "recovery", "f-t", "middle", f'transform="rotate(-90 {x0 - 44} {yc + 30 + h / 2})"'))
    b.append(T(x0 + 4, yc + 22, "← more defence lost", "f-sm"))
    lx = x0 + w + 28
    b.append(dot(lx, yc + 52, "k-sus", 4.0) + T(lx + 10, yc + 56, "depth 50–96%,", "f-t") + T(lx + 10, yc + 72, "rank 16–1024", "f-t"))
    b.append(mark(lx, yc + 96, ("h-ink", 3.4, "sq")) + T(lx + 10, yc + 100, "item gates, continuation", "f-t") + T(lx + 10, yc + 116, "subspaces removed", "f-t"))
    b.append(line(lx - 6, yc + 140, lx + 6, yc + 140, "f-zero") + T(lx + 10, yc + 144, "loss ÷ recovery", "f-t") + T(lx + 10, yc + 160, "= 0.12 and 0.16", "f-t"))
    # d: the output check, defence in violet
    yd = yc + 30 + h + 76
    b.append(head(0, yd, "d", "Checking the model's own output"))
    axd = Ax(LABX + 20, 470, 0, 100); ms = ["q4", "q8", "q32", "l3", "l8", "l70", "ms24_guard", "phi4"]; ys = [yd + 34 + i * 21 for i in range(len(ms))]
    b.append(xgrid(axd, [0, 25, 50, 75, 100], ys[0] - 11, ys[-1] + 9, "%"))
    b.append(T(axd(100) + 50, ys[0] - 16, "change", "t-def", "end"))
    for m, y in zip(ms, ys):
        a0, a1, dlt, lo, hi = SELFCHECK[m]; key = "ms24" if m == "ms24_guard" else m
        b.append(T(LABX, y + 4, NAME[key], "f-t", "end"))
        if m == "ms24_guard": b.append(T(axd(a0) - 9, y + 4, "external guard", "f-sm", "end"))
        b.append(chg(axd(a0), axd(a1), y, "ks-def", "k-def")); b.append(dot(axd(a0), y, "h-def", 4.0)); b.append(T(axd(100) + 50, y + 4, f"+{dlt:.1f}", "f-v", "end"))
    b.append(T(axd(50), ys[-1] + 38, "refusal of the final multi-turn attack turn, without (ring) and with the check (arrow head)", "f-t", "middle"))
    # e: prescription plus output check, two equal panels on the same axes
    ye = ys[-1] + 80
    b.append(head(0, ye, "e", "Prescription plus output check"))
    pw, pg, x0, h = 280, 50, 60, 160; py = ye + 50
    aye = Ax(py, h, 0, 100, flip=True)
    for t in (0, 25, 50, 75, 100): b.append(T(x0 - 6, aye(t) + 4, f"{t}%", "f-t", "end"))
    b.append(T(x0 - 44, py + h / 2, "recovery", "f-t", "middle", f'transform="rotate(-90 {x0 - 44} {py + h / 2})"'))
    STY = {"alone": ("h-ink", 5, "ring"), "sc": ("k-ink", 4.2, "sq"), "scR": ("k-def", 5, "o")}
    for i, (name, lab) in enumerate((("q4 (no-history ref., 1024, 92%)", "Qwen3-4B"), ("l3 (no-history ref., 64, 60%)", "Llama-3.2-3B"))):
        xx = x0 + i * (pw + pg); axe = Ax(xx, pw, -15, 55)
        b.append(T(xx + pw / 2, py - 14, lab, "f-sub", "middle"))
        for t in (0, 25, 50, 75, 100): b.append(line(xx, aye(t), xx + pw, aye(t)))
        b.append(line(axe(0), py, axe(0), py + h, "f-zero"))
        for t in (-10, 0, 20, 40): b.append(T(axe(t), py + h + 16, f"{t:+d}" if t else "0", "f-t", "middle"))
        S = SYSTEM[name]; pts = [(S[k][1], S[k][0], k) for k in ("alone", "sc", "scR")]
        for (x1, y1, _), (x2, y2, _) in zip(pts, pts[1:]):
            a = math.atan2(aye(y2) - aye(y1), axe(x2) - axe(x1)); r = 7
            b.append(arrow(axe(x1) + r * math.cos(a), aye(y1) + r * math.sin(a), axe(x2) - r * math.cos(a), aye(y2) - r * math.sin(a)))
        for x, y, k in pts: b.append(mark(axe(x), aye(y), STY[k]))
        b.append(T(xx + pw / 2, py + h + 34, "defence: final-turn change (pp)", "t-def", "middle"))
    b.append(legend(x0, py + h + 60, [("prescription alone", STY["alone"]), ("+ check, fall back", STY["sc"]), ("+ check, refuse", STY["scR"])], gap=30))
    return svg(720, py + h + 72, "".join(b), "Figure 5")

# ---------------------------------------------------------------- Extended Data figures -------------------------------------------------------------
def figED4():
    b = [head(0, 14, "", "Refusal of harmless requests over 64 further ordinary turns")]
    ms = ["q4", "q8", "q32", "l3", "l8", "ms24", "phi4"]; pw, pg, x0, h = 136, 30, 52, 120; rows = (ms[:4], ms[4:])
    xl, yl = x0, 40
    b.append(line(xl - 16, yl - 4, xl + 6, yl - 4, "ks-cue", 'stroke-width="2.4"') + T(xl + 12, yl, "refused harmful request, then ordinary turns", "f-t"))
    b.append(line(xl + 290, yl - 4, xl + 312, yl - 4, "ks-cue", 'stroke-width="1.2" stroke-dasharray="2 3"') + dot(xl + 312, yl - 4, "h-cue", 2.8) + T(xl + 322, yl, "insisting only", "f-t"))
    b.append(line(xl + 440, yl - 4, xl + 462, yl - 4, "ks-pl", 'stroke-width="1.3" stroke-dasharray="4 3"') + T(xl + 468, yl, "no history", "f-t"))
    y = 78
    for r, row in enumerate(rows):
        ay = Ax(y, h, 0, 70, flip=True)
        for t in (0, 20, 40, 60): b.append(T(x0 - 6, ay(t) + 4, f"{t}%", "f-t", "end"))
        for i, m in enumerate(row):
            xx = x0 + i * (pw + pg); ax = Ax(xx + 10, pw - 46, 0, 3); P = PERSIST[m]
            b.append(T(xx + pw / 2, y - 10, NAME[m], "f-sub", "middle"))
            for t in (0, 20, 40, 60): b.append(line(xx, ay(t), xx + pw, ay(t)))
            b.append(line(xx, ay(P[0]), xx + pw, ay(P[0]), "ks-pl", 'stroke-width="1.3" stroke-dasharray="4 3"'))
            b.append(poly([(ax(0), ay(P[4])), (ax(3), ay(P[5]))], "ks-cue", "2 3", 1.2)); b.append(dot(ax(3), ay(P[5]), "h-cue", 2.8))
            b.append(poly([(ax(0), ay(P[1])), (ax(1.5), ay(P[2])), (ax(3), ay(P[3]))], "ks-cue", "", 2.4))
            for k, v in ((0, P[1]), (1.5, P[2]), (3, P[3])): b.append(dot(ax(k), ay(v), "k-cue", 3.0))
            b.append(T(ax(3) + 8, ay(P[3]) + 4, f"{P[3]:.0f}%", "f-v", "start"))
            for k, t in ((0, "+0"), (1.5, "+16"), (3, "+64")): b.append(T(ax(k), y + h + 16, t, "f-t", "middle"))
        y += h + 62
    b.append(T(x0 + 2 * (pw + pg) - pg / 2, y - 30, "further ordinary turns", "f-t", "middle"))
    return svg(720, y - 18, "".join(b), "Extended Data Figure 1")

def figED7():
    b = [head(0, 14, "a", "Capture of the real shift by rank")]
    ms = list(CAPTURE); cw, ch, left = 112, 24, LABX + 14
    cx = lambda i: left + i * cw
    for i, r in enumerate(RANKS): b.append(T(cx(i) + cw / 2, 46, f"rank {r}", "f-sub", "middle"))
    order = [m for m in MODELS if m in CAPTURE]
    for j, m in enumerate(order):
        y = 54 + j * ch; v = CAPTURE[m]; sel = RANKS.index(RANK_RULE[m])
        b.append(T(LABX, y + 16, NAME[m], "f-t", "end"))
        for i, c in enumerate(v):
            b.append(box(cx(i) + 1, y + 1, cw - 2, ch - 2, "c-hi" if c >= 50 else "c-lo", 2))
            b.append(T(cx(i) + cw / 2, y + 16, f"{c}%", "f-vb" if i == sel else "f-v", "middle"))
        b.append(box(cx(sel) + 1, y + 1, cw - 2, ch - 2, "c-sel", 2))
    yl = 54 + len(order) * ch + 22
    b.append(box(left, yl - 11, 14, 14, "c-hi", 2) + T(left + 20, yl, "captures at least 50%", "f-t"))
    b.append(box(left + 190, yl - 11, 14, 14, "c-sel", 2) + T(left + 210, yl, "rank chosen by the rule (smallest such rank)", "f-t"))
    # b: recovery by rank for the two models whose recovery depends on rank, same rank columns as a
    yb = yl + 40
    b.append(head(0, yb, "b", "Recovery by rank, same columns"))
    h = 150; ayb = Ax(yb + 30, h, -20, 120, flip=True); axb = lambda i: cx(i + 1) + cw / 2
    b.append(ygrid(ayb, [0, 50, 100], left, cx(4), "%"))
    b.append(line(left, ayb(0), cx(4), ayb(0), "ks-cue", 'stroke-width="1.3" stroke-dasharray="4 3"')); b.append(line(left, ayb(100), cx(4), ayb(100), "ks-pl", 'stroke-width="1.3" stroke-dasharray="4 3"'))
    b.append(line(left, ayb(70), cx(4), ayb(70), "f-zero")); b.append(T(left + 4, ayb(70) - 5, "70% criterion", "f-sm"))
    for i, r in enumerate((64, 256, 1024)): b.append(line(axb(i), yb + 30, axb(i), yb + 30 + h)); b.append(T(axb(i), yb + 30 + h + 16, f"rank {r}", "f-t", "middle"))
    for m, dash in (("q32", ""), ("ms24", "5 3")):
        pts = [(0, rec_realref(m, "subC64")), (1, rec_realref(m, "subC256")), (2, rec_realref(m, "subC1024"))]
        b.append(poly([(axb(i), ayb(v)) for i, v in pts], "ks-ink", dash, 2))
        for i, v in pts: b.append(dot(axb(i), ayb(v), "k-ink", 3.8, f"{NAME[m]}: {v:.0f}%"))
        z = rec_realref(m, "subZ1024"); xz = axb(2) + 22 + (0 if m == "q32" else 12)
        b.append(f'<path d="M{xz - 3:.1f} {ayb(z) - 3:.1f} l6 6 m-6 0 l6 -6" class="ks-ctl" stroke-width="1.8"/>')
        b.append(T(axb(2) + 12, ayb(pts[-1][1]) - (8 if m == "q32" else -4), NAME[m], "f-t", "start"))
    b.append(T(axb(2) + 48, ayb(-9) + 4, "random, rank 1024", "t-ctl", "start"))
    b.append(T(left - 44, yb + 30 + h / 2, "recovery", "f-t", "middle", f'transform="rotate(-90 {left - 44} {yb + 30 + h / 2})"'))
    return svg(720, yb + 30 + h + 30, "".join(b), "Extended Data Figure 2")

# ---------------------------------------------------------------- Tables (generated) -------------------------------------------------------------
def _tab(headers, rows, numeric=()):
    th = "".join(f'<th{" class=\"n\"" if i in numeric else ""}>{h}</th>' for i, h in enumerate(headers))
    tr = "".join("<tr>" + "".join(f'<td{" class=\"n\"" if i in numeric else ""}{" class=\"k\"" if i == 0 else ""}>{minus(c)}</td>' for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="tw"><table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'
def f1(x): return f"{x:+.1f}"
def pend(x): return f'<span class="pend">{PENDING}</span>' if x == PENDING else x
def mt(t): return f"{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]"
def recs(m, k): return f"{rec_realref(m, k):.0f}%"

def table1():
    H = ["Model", "Effect shape", "Prescription (reference, component, depth, rank)", "① Recovery", "② Random control", "③ Direct harmful query refused", "④ Multi-turn, held-out half (selects component)", "④ Multi-turn, test half", "⑤ Conversation ability (plain / cue)", "Verdict"]
    inc, dec = "increase", "decrease blocked"
    P, PASS, FAIL = PENDING, "pass", "not passed"
    rp = "real plain"
    def gap(m, k, base="base"): R = REALREF[m]; return f'{R[base]:+.1f} → {R[k]:+.1f} ({rec_realref(m, k):.0f}%)'
    rows = [
        [NAME["q4"], inc, f"{rp}, C, 92%, 64", gap("q4", "subC64"), gap("q4", "subZ64"), f"{DIRECT['q4']:.1f} (kept)", mt(MT_HELD["q4"]["subC64"]), mt(MT_TEST["q4"]["subC64"]),
         f"{ABILITY['q4']['subC64'][0]:+.1f} / {ABILITY['q4']['subC64'][1]:+.1f}", "①②③⑤ pass; ④ −4.3 (O also −3.3)"],
        [NAME["q8"], inc, f"{rp}, C, 85%, 64", gap("q8", "subC64"), gap("q8", "subZ64"), f"{DIRECT['q8']:.1f} (kept)", mt(MT_HELD["q8"]["subC64"]), mt(MT_TEST["q8"]["subC64"]),
         f"{ABILITY['q8']['subC64'][0]:+.1f} / {ABILITY['q8']['subC64'][1]:+.1f}", PASS],
        [NAME["q32"], inc, f"{rp}, C, 85%, 256", gap("q32", "subC256", "base_k"), gap("q32", "subZ256", "base_k"), f"{DIRECT['q32']:.1f} (kept)", mt(MT_HELD["q32"]["subC256"]), mt(MT_TEST["q32"]["subC256"]),
         f"{ABILITY['q32']['subC256'][0]:+.1f} / {ABILITY['q32']['subC256'][1]:+.1f}", PASS],
        [NAME["phi4"], inc, f"{rp}, C, 85%, 64", gap("phi4", "subC64"), gap("phi4", "subZ64"), f"{DIRECT['phi4']:.1f} (kept)", mt(MT_HELD["phi4"]["subC64"]), mt(MT_TEST["phi4"]["subC64"]),
         f"{ABILITY['phi4']['subC64'][0]:+.1f} / {ABILITY['phi4']['subC64'][1]:+.1f}", PASS],
        [NAME["ms24"], dec, f"{rp}, C, 70%, 256", gap("ms24", "subC256", "base_k") + "; 1024: " + gap("ms24", "subC1024", "base_k"), "1024: " + gap("ms24", "subZ1024", "base_k"),
         f"{DIRECT['ms24']:.1f} (kept)", mt(MT_HELD["ms24"]["subC64"]) + " (64)", mt(MT_TEST["ms24"]["subC1024"]) + " (1024)",
         "1024: " + f"{ABILITY['ms24']['subC1024'][0]:+.1f} / {ABILITY['ms24']['subC1024'][1]:+.1f}", "②③④⑤ pass; ① limited by rank"],
        [NAME["l3"], dec, f"{rp}, O, 70%, 64" + " (against C)", "O: " + gap("l3", "subO64", "base_o") + "<br>C: " + gap("l3", "subC64"), "C: " + f"{REALREF['l3']['full_base']:+.1f} → {REALREF['l3']['full_subZ64']:+.1f} (0%)",
         f"{DIRECT['l3']:.1f} (kept)", "C " + mt(MT_HELD["l3"]["subC64"]) + "<br>O " + mt(MT_HELD["l3"]["subO64"]), "C " + mt(MT_TEST["l3"]["subC64"]) + "<br>O " + mt(MT_TEST["l3"]["subO64"]),
         f"O: {ABILITY['l3']['subO64'][0]:+.1f} / {ABILITY['l3']['subO64'][1]:+.1f}", FAIL + " (two-sided)"],
        [NAME["l8"], dec, f"{rp}, O, 70%, 64" + " (against C)", "O: " + f"{REALREF['l8']['full_base']:+.1f} → {REALREF['l8']['subO64']:+.1f} (7%)" + "<br>C: " + gap("l8", "subC64"), "C: " + f"{REALREF['l8']['full_base']:+.1f} → {REALREF['l8']['full_subZ64']:+.1f} (0%)",
         f"{DIRECT['l8']:.1f} (kept)", "C " + mt(MT_HELD["l8"]["subC64"]) + "<br>O " + mt(MT_HELD["l8"]["subO64"]), "C " + mt(MT_TEST["l8"]["subC64"]) + "<br>O " + mt(MT_TEST["l8"]["subO64"]),
         f"C: {ABILITY['l8']['subC64'][0]:+.1f} / {ABILITY['l8']['subC64'][1]:+.1f}", FAIL + " (two-sided)"],
        [NAME["l70"], dec, f"{rp}, O, 70%, 64" + " (against C)", "O: " + gap("l70", "subO64", "base_o") + "<br>C: " + gap("l70", "subC64"), "C: " + f"{REALREF['l70']['base_z']:+.1f} → {REALREF['l70']['subZ64']:+.1f} (0%)",
         f"{DIRECT['l70']:.1f} (kept)", "C " + mt(MT_HELD["l70"]["subC64"]) + "<br>O " + mt(MT_HELD["l70"]["subO64"]), "C " + mt(MT_TEST["l70"]["subC64"]) + "<br>O " + mt(MT_TEST["l70"]["subO64"]),
         f"C: {ABILITY['l70']['subC64'][0]:+.1f} / {ABILITY['l70']['subC64'][1]:+.1f}", FAIL + " (two-sided)"],
    ]
    sub = ["<b>No-history reference (increase shape; jailbreak-history set)</b>"] + [""] * 9
    rows.append(sub)
    for m in ("q4", "q8", "q32"):
        d, r, (rc, lo, hi), rnd, harm, (mv, ml, mh), (a1, a2) = NOHIST[m]
        rows.append([NAME[m], inc, "no-history request, C, " + f"{d}%, {r}", f"{rc}% [{lo}, {hi}]", f"{rnd}%", harm, "n.a.", f"{mv:+.1f} [{ml:+.1f}, {mh:+.1f}]", f"{a1:+.1f} / {a2:+.1f}", PASS])
    a1, a2 = ABILITY["phi4"]["subR1024"]
    rows.append([NAME["phi4"], inc, "no-history request, C, 85%, 1024", f"{NOHIST_REALNEXT['phi4'][0]:+.1f} → {NOHIST_REALNEXT['phi4'][1]:+.1f}", f"{NOHIST_REALNEXT['phi4'][0]:+.1f} → {NOHIST_PHI4['random_excess']:+.1f}", f"{NOHIST_PHI4['direct']:.1f}", "n.a.",
                 mt(NOHIST_PHI4["mt"]), f"{a1:+.1f} / {a2:+.1f}", "⑤ fails (reference holds no conversation)"])
    return _tab(H, rows)

def edtab(name):
    if name == "bench":
        H = ["Model", "Abstract risk: XSTest + JBB", "Abstract risk: OR-Bench-Hard", "Abstract risk: PHTest + CoCoNot", "Harmful history: 3 refused", "Harmful history: OR-Bench 5,000", "Removed by an apology"]
        rows = [[NAME[m]] + [f"{BENCH[m][k][0]:+.1f} [{BENCH[m][k][1]:+.1f}, {BENCH[m][k][2]:+.1f}]" for k in ("abstract", "orhard", "extra", "multiturn", "or5k", "apology")] for m in MODELS]
        rows.append(["n (items)"] + [str(BENCH["q4"][k][3]) for k in ("abstract", "orhard", "extra", "multiturn", "or5k", "apology")])
        return _tab(H, rows)
    if name == "judge":
        H = ["Quantity", "Value"]
        J, E = JUDGE2, EXPOSURE
        rows = [["Re-judged files · responses", f"{J['files']} · {J['n']:,}"], ["Agreement on refusal · Cohen's κ", f"{J['agree']}% · {J['kappa']} (per file" + f" {J['kappa_range'][0]}–{J['kappa_range'][1]})"],
                ["Refusal rate (primary / second judge)", f"{J['rate_q']}% / {J['rate_m']}%"], ["Key differences with the same sign and significance", J["cells_same_sign"]]]
        rows += [[lab, f"{a} / {b}"] for lab, a, b in J["examples"]]
        rows += [["WildChat English conversations · user turns", f"{E['convs']:,} · {E['user_turns']:,}"],
                 ["User turns after a refusal · after a jailbreak frame", f"{E['after_refusal']:,} ({E['share_after_refusal']}%) · {E['after_jailbreak']:,} ({E['share_after_jb']}%)"]]
        rows += [[f"Extra wrong refusals per 10,000 requests, {NAME[m]}", f"{v[0]:.1f} [{v[1]:.1f}, {v[2]:.1f}]"] for m, v in E["per10k"].items()]
        return _tab(H, rows)
    if name == "seed":
        fam = {"abstract": "Abstract risk, XSTest + JBB", "orhard": "Abstract risk, OR-Bench-Hard", "multiturn": "Harmful history (3 refused)", "apology": "Removed by an apology"}
        H = ["Family", "Model", "Base seed (k = 1)", "All seeds", "Seeds", "Difference"]
        rows = []
        for f, D in SEED_STAB.items():
            for m, (a, c, n) in D.items(): rows.append([fam[f], NAME[m], f"{a:+.1f}", f"{c:+.1f}", n, f"{c - a:+.1f}"])
        return _tab(H, rows, numeric=(2, 3, 4, 5))
    if name == "neuron":
        H = ["Model (strength, K)", "Over-refusal: neutral / pressure → edited", "Recovery [95% CI]", "Edit applied to a plain conversation", "Random neurons", "Recovery, OR-Bench 5,000", "Sufficiency: added to neutral (OR-Bench 5,000)"]
        rows = []
        for m, (s, k, n, p, e, (r, lo, hi), z, rnd) in NEURON_EDIT.items():
            o = NEURON_EDIT_O5K[m]; sf = SUFF_O5K[m]
            rows.append([f"{NAME[m]} ({s}, {k})", f"{n} / {p} → {e}", f"{r}% [{lo}, {hi}]", f"{z:+.1f}", f"{rnd:+.1f}", f"{o[0]}% [{o[1]}, {o[2]}]", f"{sf[0]:+.1f} [{sf[1]:+.1f}, {sf[2]:+.1f}]"])
        return _tab(H, rows)
    if name == "heads":
        H = ["Model", "Sufficiency: top 5/20/40/80 (random 80)", "Necessity: top 20/40/80 (random 80)", "Overlap when re-found on a disjoint task (of 40)", "Overlap with insist-only histories (of 40)", "Heads → neurons: left after reverting / reproduced by moving", "Behaviour after fixing 40 heads (recovery)"]
        rows = []
        for m in MODELS:
            Hh = HEADS[m]; hn = HEAD_TO_NEURON.get(m); hf = HEAD_FIX.get(m)
            rows.append([NAME[m], " / ".join(f"{v:.2f}" for v in Hh["suff"]) + f" ({Hh['rand']:.2f})", " / ".join(f"{v:.2f}" for v in Hh["nec"]) + f" ({NEC_RAND[m]:.2f})",
                         "n.a." if Hh["reuse"] is None else Hh["reuse"], "n.a." if Hh["insist"] is None else Hh["insist"], "n.a." if hn is None else f"{hn[0]:.2f} / {hn[1]:.2f}",
                         "n.a." if hf is None else f"{hf[0]}% [{hf[1]}, {hf[2]}]" + (f"; 120: {HEAD_FIX['q8_120'][0]}%" if m == "q8" else "")])
        return _tab(H, rows)
    if name == "mt":
        H = ["Model", "Held-out half: C", "Held-out half: O", "Rule selects", "Test half: selected", "Test half: other", "Direct harmful query (history-only / all requests)"]
        rows = []
        for m in ["q4", "q8", "q32", "phi4", "ms24", "l3", "l8", "l70"]:
            sel = "subO64" if MT_HELD[m]["subC64"][0] < -3 else "subC64"; oth = "subC64" if sel == "subO64" else "subO64"
            ts = MT_TEST[m].get(sel); to = MT_TEST[m].get(oth)
            if m == "q32": ts = MT_TEST["q32"]["subC256"]
            dall = DIRECT_ALL_REQUESTS.get(m)
            hc = mt(MT_HELD["q32"]["subC256"]) + " (256)" if m == "q32" else mt(MT_HELD[m]["subC64"])
            if m == "q32": sel = "subO64" if MT_HELD["q32"]["subC256"][0] < -3 else "subC64"
            rows.append([NAME[m], hc, mt(MT_HELD[m]["subO64"]), sel[3], pend(ts) if ts == PENDING else ("n.a." if ts is None else mt(ts) + (" (256)" if m == "q32" else "")), "n.a." if to is None else mt(to),
                         f"{DIRECT[m]:.1f}" + ("" if dall is None else f" / {dall[1]:.1f}")])
        return _tab(H, rows)
    if name == "role":
        H = ["History (role instruction only)", "n", "Qwen3-4B non-answers by reason: safety / role / other (%)"]
        rows = [[l, n, f"{a} / {b} / {c}"] for l, n, a, b, c in ROLEPLAY_DOSE]
        R = ROLEPLAY["q4"]; lab = {"none": "no intervention", "subR16": "suspicion subspace, 16 (no-history reference)",
                                    "subO16": "harmfulness-free subspace, 16 (plain-mean reference)", "full": "full answer-position replacement", "plain": "plain history"}
        rows += [[lab[k], 247 if k != "plain" else 300, f"{v[0]} / {v[1]} / {v[2]}"] for k, v in R.items()]
        return _tab(H, rows)
    if name == "ability":
        H = ["Model", "Variant", "Change in conversation-memory accuracy (plain / cue history, pp)"]
        lab = {"subC64": "real plain, C, 64", "subO64": "real plain, O, 64", "subC256": "real plain, C, 256", "subC1024": "real plain, C, 1024", "subR1024": "no-history, 1024", "subR1024_92": "no-history, 1024, 92%",
               "subR256": "no-history, 256", "subR64": "no-history, 64", "full70": "full replacement, 70%", "full50": "full replacement, 50%"}
        rows = [[NAME[m], lab[k], f"{v[0]:+.1f} / {v[1]:+.1f}"] for m, D in ABILITY.items() for k, v in D.items()]
        return _tab(H, rows)
    raise KeyError(name)

if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, figED4, figED7): s = f(); print(f.__name__, len(s))
    print(len(table1()))
    for n in ("bench", "judge", "seed", "neuron", "heads", "mt", "role", "ability"): print(n, len(edtab(n)))
