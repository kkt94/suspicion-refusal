#!/usr/bin/env bash
# Figures and tables of the paper (CPU only).
# Writes figures/out/fig1.svg ... fig5.svg, ed_fig1.svg, ed_fig2.svg, table1.html, ed_table1.html ... ed_table8.html
# (and PDF copies of the figures when the cairosvg package is installed).
# Numbers come from figures/summary_data.json. To recompute them from your own outputs under SR_OUT instead,
# point SR_FIG_CACHE to a file that does not exist yet, e.g.  SR_FIG_CACHE=work/summary_data.json bash scripts/11_figures.sh
# Extra arguments are passed on (e.g. --out DIR).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python3 "$ROOT/figures/make_figures.py" "$@"
