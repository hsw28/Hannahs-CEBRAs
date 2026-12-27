"""Compute the Fig. 4d across-minus-within geometry contrast and TOSTs."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import t


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--across-dir", type=Path, required=True)
    parser.add_argument("--within-dir", type=Path, required=True,
                        help="Figure 3c 3-coordinate output directory")
    args = parser.parse_args()
    with (args.across_dir / "rat_pairs.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["comparison"] == "A vs B"]
    with (args.across_dir / "summary.csv").open() as f:
        meta = next(r for r in csv.DictReader(f) if r["comparison"] == "A vs B")
    with (args.within_dir / "summary.csv").open() as f:
        within_rows = list(csv.DictReader(f))
    within = {r["rat"].zfill(4): float(r["mean"]) for r in within_rows}
    rats = sorted(within)
    if len(rats) != 5 or len(within_rows) != 5 or len(rows) != 10:
        raise ValueError("Expected five rats and ten across-rat pairs.")
    if int(meta["dimension"]) != 3 or any(
            int(r["output_coordinates"]) != 3 or int(r["runs"]) != int(meta["runs"])
            for r in within_rows):
        raise ValueError("Expected matched 3D analyses with the same number of runs.")
    pairs = [(r["rat_a"].zfill(4), r["rat_b"].zfill(4), float(r["mean_rho"])) for r in rows]
    if len({tuple(sorted((a, b))) for a, b, _ in pairs}) != 10 or any(
            a == b or a not in within or b not in within for a, b, _ in pairs):
        raise ValueError("Rat IDs do not match.")

    def difference(omit=None):
        across = np.mean([v for a, b, v in pairs if omit not in (a, b)])
        return across - np.mean([v for r, v in within.items() if r != omit])

    d = difference()
    leave = np.array([difference(r) for r in rats])
    se = np.sqrt(4 / 5 * np.sum((leave - leave.mean()) ** 2))
    if not np.isfinite(se) or se <= 0:
        raise ValueError("Undefined jackknife standard error.")
    ci90 = d + np.array([-1, 1]) * t.ppf(.95, 4) * se
    ci95 = d + np.array([-1, 1]) * t.ppf(.975, 4) * se
    p = 2 * t.sf(abs(d / se), 4)
    # One geometry contrast per margin, so no correction within each margin.
    tost = [max(t.sf((d + m) / se, 4), t.cdf((d - m) / se, 4))
            for m in (.025, .05, .075, .10)]
    print(f"Across minus within: {d:.6f}; jackknife SE: {se:.6f}; df=4")
    print(f"90% CI: {ci90}; 95% CI: {ci95}; two-sided p: {p:.6g}")
    print("TOST p for margins 0.025, 0.05, 0.075, 0.10:", tost)
    def fmt(value):
        return "**<0.001**" if value < .001 else (f"**{value:.3f}**" if value < .05 else f"{value:.3f}")
    print(f"| Fig. 4d Geometry<br>A(n) vs B(1), CSUS5 3D | {d:.3f} | "
          f"[{ci90[0]:.3f}, {ci90[1]:.3f}] | [{ci95[0]:.3f}, {ci95[1]:.3f}] | "
          f"{p:.3f} | {fmt(tost[0])} / {fmt(tost[1])}<br>{fmt(tost[2])} / {fmt(tost[3])} |")


if __name__ == "__main__":
    main()
