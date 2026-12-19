"""Short CPU integration test using the historical decoder and real recordings."""
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import pandas as pd
from common import config, load_session, options
import ablate
import rank
from baseline_bridge import legacy_session
from hold_out import hold_out
from CSUS_score5 import CSUS_score5
from model import phase_labels

if __name__ == "__main__":
    args = options(__doc__).parse_args()
    cfg = config(args)
    assert args.fig2
    args.smoke_iterations = 2
    args.device = "cpu"
    cfg.update(permutations=1, folds=2)
    with TemporaryDirectory() as tmp:
        args.out = Path(tmp)
        for rat in cfg["rats"]:
            for session in ("An", "B1"):
                x, _, _, tr, _ = load_session(args.data, rat, session, True)
                ref, y = legacy_session(args, rat, session)
                np.testing.assert_array_equal(x.reshape(ref.shape), ref)
                np.testing.assert_array_equal(phase_labels(len(y)), y)
                assert len(tr)*10 <= len(hold_out(y, 75)[0])
                if session == "An":
                    train, test = hold_out(y, 75)
                    np.testing.assert_array_equal(phase_labels(len(test), len(train)), test)
            print("Verified", rat, len(train), len(test), len(y), flush=True)
            if rat != "rat0307":
                continue
            rank.run(args, rat, cfg)
            for i, condition in enumerate([(rat, 0, 0, "baseline", 0), (rat, 0, .5, "most", 0)]):
                ablate.run(args, cfg, i, condition)
                root = args.out / "conditions" / f"{i:04d}"
                row = pd.read_csv(root/"result.csv").iloc[0]
                with np.load(root/"An.npz") as z:
                    assert z["train"].shape == (len(train), 3)
                    for field, key, truth in [("within_an","test",test), ("transfer_b1","cross",y)]:
                        expected = CSUS_score5(z["train"], z[key], train, truth)[0]
                        np.testing.assert_allclose(row[field], expected)
                print("Decoder matched", condition, flush=True)
