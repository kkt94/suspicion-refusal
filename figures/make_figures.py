"""Write every figure and table of the paper as a standalone file.

  python figures/make_figures.py [--out DIR]

Outputs (default DIR = figures/out):
  fig1.svg ... fig5.svg            main figures
  ed_fig1.svg, ed_fig2.svg         Extended Data figures (persistence over 64 turns; rank)
  table1.html                      Table 1 (prescription per model)
  ed_table1.html ... ed_table8.html  Extended Data tables
  *.pdf                            the same figures as PDF, only when the cairosvg package is importable

Numbers come from paper_data.py: computed values are read from figures/summary_data.json, or recomputed from the
outputs under SR_OUT when that file is missing (set SR_FIG_CACHE to write the recomputed cache elsewhere).
Each SVG embeds the style block below (light and dark colour schemes), so it renders on its own in a browser.
CPU only.
"""
import argparse, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paper_figures as F

FIGURES = [("fig1", F.fig1), ("fig2", F.fig2), ("fig3", F.fig3), ("fig4", F.fig4), ("fig5", F.fig5),
           ("ed_fig1", F.figED4), ("ed_fig2", F.figED7)]
TABLES = [("table1", "Table 1", F.table1)] + [
    ("ed_table%d" % (i + 1), "Extended Data Table %d" % (i + 1), (lambda n: (lambda: F.edtab(n)))(n))
    for i, n in enumerate(("bench", "judge", "seed", "role", "heads", "neuron", "ability", "mt"))]

LIGHT = {"--paper": "#f7f8fa", "--surface": "#ffffff", "--ink": "#141b2d", "--ink-soft": "#4a5469", "--rule": "#d9dee8", "--accent": "#1f5f6b",
         "--pos": "#1f5f6b", "--neg": "#9c4221", "--muted": "#9aa5b6", "--muted-soft": "#e4e8ef", "--tint": "#e9f1f2", "--neg-soft": "#fbede6",
         "--gold": "#d18f12", "--gold-soft": "#fff1c7", "--gold-ink": "#8a5600", "--model": "#d6f2ec", "--model-s": "#0e8a7c", "--data-s": "#8fa3ba",
         "--def": "#6b4fa3", "--def-soft": "#efeaf8", "--ctl": "#a7b0bf"}
DARK = {"--paper": "#10141d", "--surface": "#171d29", "--ink": "#e7ebf2", "--ink-soft": "#a3adbf", "--rule": "#2b3344", "--accent": "#6fb3c0",
        "--pos": "#6fb3c0", "--neg": "#d98a63", "--muted": "#6c778a", "--muted-soft": "#262e3c", "--tint": "#1d2c30", "--neg-soft": "#35221a",
        "--gold": "#f4c04f", "--gold-soft": "#3b3017", "--gold-ink": "#f4c04f", "--model": "#15362f", "--model-s": "#45c3b0", "--data-s": "#5f7088",
        "--def": "#b9a2ee", "--def-soft": "#2a2340", "--ctl": "#5d6779"}
FONT = '"Times New Roman",Times,Tinos,"Liberation Serif",serif'

# Classes used by the figure marks (paper_figures.py)
MARKS_CSS = """
text{font-family:%s}
.f-t{font-size:12.5px;fill:var(--ink-soft)}.f-l{font-size:13.5px;fill:var(--ink)}.f-h{font-size:15px;font-weight:700;fill:var(--ink)}.f-hl{fill:var(--accent);font-weight:700}
.f-v{font-size:12px;fill:var(--ink)}.f-vb{font-size:14px;font-weight:700;fill:var(--ink)}.f-v-inv{font-size:12px;font-weight:600;fill:var(--surface)}.f-nt{font-size:14px;font-weight:700;fill:var(--ink)}
.f-grid{stroke:var(--rule);stroke-width:1;stroke-dasharray:2 3}.f-zero{stroke:var(--ink-soft);stroke-width:1;stroke-dasharray:3 3;opacity:.7}
.f-mut-soft{fill:var(--muted-soft)}.f-ink{fill:var(--ink-soft)}.f-ink-s{stroke:var(--ink-soft)}.f-neg-s{stroke:var(--neg)}
.fx-card-l{fill:var(--neg-soft);stroke:var(--neg);stroke-opacity:.45;stroke-width:1}.fx-card-r{fill:var(--tint);stroke:var(--pos);stroke-opacity:.45;stroke-width:1}
.fx-refuse{fill:var(--surface);stroke:var(--neg);stroke-width:1.6}.fx-ghost{fill:var(--surface);fill-opacity:.35;stroke:var(--muted);stroke-width:1;stroke-dasharray:3 3}
.fx-head-l{font-size:12px;font-weight:700;letter-spacing:.08em;fill:var(--neg)}.fx-head-r{font-size:12px;font-weight:700;letter-spacing:.08em;fill:var(--pos)}
.fx-pill-l{fill:var(--neg)}.fx-pill-r{fill:var(--pos)}.fx-pill-t{font-size:11.5px;font-weight:700;letter-spacing:.08em;fill:var(--surface)}
.fx-ghost-t{font-size:13px;font-style:italic;font-weight:600;fill:var(--ink-soft)}
.fx-model{fill:var(--model);stroke:var(--model-s);stroke-width:1.6}.fx-data{fill:var(--surface);stroke:var(--data-s);stroke-width:1}
.fx-gdata{fill:var(--gold-soft);stroke:var(--gold);stroke-width:1.6}.fx-gold{fill:var(--gold)}.fx-gold-s{stroke:var(--gold)}
text.fx-call{font-size:12px;font-style:italic;font-weight:600;fill:var(--neg)}
.fx-bulge{fill:var(--gold-soft);stroke:var(--gold);stroke-width:2}
text.fx-q{font-size:12.5px;font-style:italic;fill:var(--ink)}text.fx-desc{font-size:12.5px;font-style:italic;fill:var(--ink-soft)}
.s-q{stroke:var(--pos)}.s-l{stroke:var(--neg)}.s-m{stroke:var(--gold)}.s-p{stroke:var(--ink-soft)}
.d-q{fill:var(--pos)}.d-l{fill:var(--neg)}.d-m{fill:var(--gold)}.d-p{fill:var(--ink-soft)}
.k-cue{fill:var(--neg)}.ks-cue{stroke:var(--neg)}.k-pl{fill:var(--pos)}.ks-pl{stroke:var(--pos)}.k-sus{fill:var(--gold)}.ks-sus{stroke:var(--gold)}
.k-def{fill:var(--def)}.ks-def{stroke:var(--def)}.k-ink{fill:var(--ink)}.ks-ink{stroke:var(--ink)}.k-ctl{fill:var(--ctl)}.ks-ctl{stroke:var(--ctl)}
.h-cue{fill:var(--surface);stroke:var(--neg);stroke-width:1.7}.h-pl{fill:var(--surface);stroke:var(--pos);stroke-width:1.7}.h-ink{fill:var(--surface);stroke:var(--ink);stroke-width:1.6}
.h-def{fill:var(--surface);stroke:var(--def);stroke-width:1.7}.h-sus{fill:var(--surface);stroke:var(--gold);stroke-width:1.8}.h-ctl{fill:var(--surface);stroke:var(--ctl);stroke-width:1.5}
text.t-cue{font-size:12.5px;font-weight:600;fill:var(--neg)}text.t-pl{font-size:12.5px;font-weight:600;fill:var(--pos)}text.t-sus{font-size:12.5px;font-weight:600;fill:var(--gold-ink)}
text.t-def{font-size:12.5px;font-weight:600;fill:var(--def)}text.t-ctl{font-size:12px;fill:var(--ink-soft)}text.f-sub{font-size:13px;font-weight:700;fill:var(--ink)}text.f-sm{font-size:11.5px;fill:var(--ink-soft)}
.f-strip{fill:var(--paper);stroke:var(--rule);stroke-width:1}.f-band{fill:var(--muted-soft);fill-opacity:.45}
.c-hi{fill:var(--gold-soft);stroke:var(--gold);stroke-width:.8}.c-lo{fill:var(--muted-soft)}.c-sel{fill:none;stroke:var(--gold-ink);stroke-width:2.2}
.fx-defbox{fill:var(--def-soft);stroke:var(--def);stroke-width:1.6}.fx-plbox{fill:var(--tint);stroke:var(--pos);stroke-width:1.6}
.fx-card-n{fill:var(--surface);stroke:var(--rule);stroke-width:1.2}.fx-head-n{font-size:12px;font-weight:700;letter-spacing:.08em;fill:var(--ink)}
.fx-pill-d{fill:var(--def)}.fx-pill-x{fill:var(--surface);stroke:var(--def);stroke-width:1.5;stroke-dasharray:4 3}
text.fx-pill-xt{font-size:11.5px;font-weight:700;letter-spacing:.08em;fill:var(--def)}
""" % FONT

TABLE_CSS = """
body{background:var(--paper);color:var(--ink);font-family:%s;margin:0;padding:24px 16px}
h1{font-size:15px;font-weight:600;letter-spacing:.06em;color:var(--accent);margin:0 0 10px}
.tw{overflow-x:auto;margin:6px 0 10px;border:1px solid var(--rule);border-radius:8px;background:var(--surface)}
table{border-collapse:collapse;width:100%%;font-size:13.5px;font-variant-numeric:tabular-nums}
th,td{padding:7px 10px;text-align:left;border-bottom:1px solid var(--rule);vertical-align:top}
thead th{background:var(--paper);font-weight:600;font-size:12.5px;letter-spacing:.02em;color:var(--ink-soft)}
tbody tr:last-child td{border-bottom:0}
td.n,th.n{text-align:right;white-space:nowrap}
td.k{font-weight:600}
.pend{background:var(--gold-soft);color:var(--gold-ink);font-weight:600;padding:0 4px;border-radius:3px;white-space:nowrap}
""" % FONT


def _vars(d): return ";".join("%s:%s" % kv for kv in d.items())


def theme_css():
    """Colour tokens: light by default, dark under prefers-color-scheme or data-theme="dark"."""
    return (":root{%s}\n@media (prefers-color-scheme:dark){:root:not([data-theme=\"light\"]){%s;color-scheme:dark}}\n"
            ":root[data-theme=\"dark\"]{%s;color-scheme:dark}\n" % (_vars(LIGHT), _vars(DARK), _vars(DARK)))


def standalone_svg(s):
    """Insert the style block right after the opening <svg> tag; the drawing itself is left unchanged."""
    i = s.index(">") + 1
    style = "<style>" + theme_css() + ":root{background:var(--paper)}\n" + MARKS_CSS + "</style>"
    return s[:i] + style + s[i:]


def resolved_svg(s):
    """Light-scheme copy with every var(--x) replaced by its value (for converters without CSS variables)."""
    i = s.index(">") + 1
    css = "svg{background:%s}\n" % LIGHT["--paper"] + MARKS_CSS
    sub = lambda t: re.sub(r"var\((--[\w-]+)\)", lambda m: LIGHT[m.group(1)], t)
    return sub(s[:i] + "<style>" + css + "</style>" + s[i:])


def standalone_table(title, tab):
    return ('<!doctype html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
            "<title>%s</title><style>%s%s</style></head>\n<body><h1>%s</h1>\n%s\n</body></html>\n" % (title, theme_css(), TABLE_CSS, title.upper(), tab))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(HERE, "out"), help="output directory (default: figures/out)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    try:
        import cairosvg
    except ImportError:
        cairosvg = None
    for name, fn in FIGURES:
        s = fn()
        open(os.path.join(a.out, name + ".svg"), "w", encoding="utf-8").write(standalone_svg(s))
        if cairosvg is not None:
            cairosvg.svg2pdf(bytestring=resolved_svg(s).encode("utf-8"), write_to=os.path.join(a.out, name + ".pdf"))
        print("wrote", name + ".svg" + (" + .pdf" if cairosvg is not None else ""))
    for name, title, fn in TABLES:
        open(os.path.join(a.out, name + ".html"), "w", encoding="utf-8").write(standalone_table(title, fn()))
        print("wrote", name + ".html", "(%s)" % title)
    if cairosvg is None:
        print("cairosvg not installed: PDF files skipped")


if __name__ == "__main__":
    main()
