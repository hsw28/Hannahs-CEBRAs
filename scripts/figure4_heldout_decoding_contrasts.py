"""Rat jackknife contrasts for the held-out Figure 4 decoding caption."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    args = parser.parse_args()
    pairs = pd.concat([
        pd.read_csv(args.input_dir / f"{scope}_pair_scores.csv",
                    dtype={"train_rat": str, "test_rat": str})
        for scope in ("cross_animal", "within_animal")
    ], ignore_index=True)
    rats = sorted(set(pairs.train_rat) | set(pairs.test_rat))
    if len(rats) != 5:
        raise ValueError(f"Expected five rats, found {rats}")

    rows = []
    for (method, comparison), group in pairs.groupby(["method", "comparison"]):
        if len(group) != 50 or group.duplicated(
                ["train_rat", "test_rat", "condition"]).any():
            raise ValueError(f"Incomplete pair scores for {method}/{comparison}")

        def estimates(omit=None):
            g = group if omit is None else group[
                group.train_rat.ne(omit) & group.test_rat.ne(omit)]
            same = g.train_rat.eq(g.test_rat)
            actual = g.condition.eq("actual")
            shuffled = g.condition.eq("source_label_shuffle")
            return np.array([g.loc[~same & actual, "accuracy"].mean(),
                             g.loc[same & actual, "accuracy"].mean(),
                             g.loc[~same & shuffled, "accuracy"].mean()])

        full = estimates()
        leave = np.stack([estimates(rat) for rat in rats])
        for a, b, label in ((0, 1, "across minus within"),
                            (0, 2, "across minus across shuffled"),
                            (1, 2, "within minus across shuffled")):
            diff = full[a] - full[b]
            deleted = leave[:, a] - leave[:, b]
            se = np.sqrt(4 / 5 * np.sum((deleted - deleted.mean()) ** 2))
            margin = t.ppf(.975, 4) * se
            p = 2 * t.sf(abs(diff / se), 4) if se else np.nan
            rows.append(dict(method=method, comparison=comparison, contrast=label,
                             difference_pp=100 * diff, jackknife_se_pp=100 * se,
                             ci_low_pp=100 * (diff - margin),
                             ci_high_pp=100 * (diff + margin), p_unadjusted=p, df=4))
    result = pd.DataFrame(rows)
    result.to_csv(args.input_dir / "caption_contrasts.csv", index=False)
    print(result[result.method == "CEBRA"].to_string(index=False))


if __name__ == "__main__":
    main()
