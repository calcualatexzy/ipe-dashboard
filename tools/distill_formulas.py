"""Draw the Spec Context Distillation Formula tab's equations as SVG (docs/assets/img/distill/formula/<name>.svg).

matplotlib's mathtext, STIX (it has 𝔼), text as paths: every browser shows the same picture, with no maths font or
script on the page. Black ink on a transparent background; the page inverts it in the dark theme.

    python tools/distill_formulas.py            # from ipe-dashboard, with the IPE environment's python
    python tools/distill_formulas.py --png DIR  # also PNG copies, to look at
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.figure import Figure  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "assets" / "img" / "distill" / "formula"
SIZE = 15  # points

# name -> mathtext; the names are the ones formula.js shows.
FORMULAS = {
    "who": r"$p_0(v)=p_{\mathrm{base}}(v\mid h),\qquad p_{+}(v)=p_{\mathrm{teacher}}(v\mid S_{+},\,h),\qquad "
           r"p_{-}(v)=p_{\mathrm{teacher}}(v\mid S_{-},\,h),\qquad \pi(v)=\pi(v\mid h)$",
    "goal": r"$\max_{\pi}\ \ \mathbb{E}_{v\sim\pi}\,[\,r(v)\,]\ -\ \beta\,\mathrm{KL}(\pi\,\Vert\,p_0)$",
    "solution": r"$\pi^{*}(v)=\dfrac{p_0(v)\,e^{\,r(v)/\beta}}{Z},\qquad Z=\sum_{u}\;p_0(u)\,e^{\,r(u)/\beta}$",
    "reason": r"$\beta\,\log Z\,-\,\beta\,\mathrm{KL}(\pi\,\Vert\,\pi^{*})$",
    "reward": r"$r(v)=\log p_{+}(v)\,-\,\log p_{-}(v)$",
    "q": r"$q(v)=\dfrac{1}{Z}\;p_0(v)\;\dfrac{p_{+}(v)}{p_{-}(v)}$",
    "loss": r"$\mathrm{KD}=\mathrm{KL}(q\,\Vert\,\pi)=\sum_{v}\;q(v)\,\log\dfrac{q(v)}{\pi(v)},\qquad \mathrm{CE}=-\log\pi(w)$",
}


def draw(tex: str, path: Path, fmt: str) -> None:
    fig = Figure()
    fig.text(0, 0, tex, fontsize=SIZE)
    fig.savefig(path, format=fmt, bbox_inches="tight", pad_inches=0.03, transparent=True, dpi=200,
                metadata={"Date": None} if fmt == "svg" else None)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--png", type=Path, help="also write PNG copies here")
    args = ap.parse_args()
    matplotlib.rcParams.update({"mathtext.fontset": "stix", "svg.fonttype": "path", "svg.hashsalt": "distill-formula"})
    OUT.mkdir(parents=True, exist_ok=True)
    for name, tex in FORMULAS.items():
        draw(tex, OUT / f"{name}.svg", "svg")
        if args.png:
            args.png.mkdir(parents=True, exist_ok=True)
            draw(tex, args.png / f"{name}.png", "png")
    print(f"wrote {len(FORMULAS)} formulas to {OUT}")


if __name__ == "__main__":
    main()
