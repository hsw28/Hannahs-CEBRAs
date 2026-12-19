"""Diagnostic only. Decode phase from frame-to-frame changes, including sham trials."""
from functools import lru_cache
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import options, variables, read_mat, load_session, labels, RATS, atomic_csv


@lru_cache(maxsize=2)
def session_data(data, rat, session):
    _, _, frames, train, test = load_session(data, rat, session)
    folder = variables(data, rat)
    trace = read_mat(folder, "traceAnB1_" + session).T.astype(float)
    raw = read_mat(folder, "eyeblink" + session)[0].ravel()
    idx = train if session == "An" else test
    return trace, raw, frames[idx, 0]


def features(data, rat, session, shift, mode):
    trace, raw, base = session_data(data, rat, session)
    starts = base + shift
    context = starts[:, None] + np.arange(-5, 14)
    valid = (context.min(1) >= 0) & (context.max(1) < len(trace))
    if shift:
        valid[valid] = (raw[context[valid]] == 0).all(1)
    starts = starts[valid]
    if mode == "continuous":
        windows = starts[:, None, None] + np.arange(10)[None, :, None] + np.arange(-5, 5)
    else:
        offsets = np.arange(10)[:, None] + np.arange(-5, 5)
        if mode == "padded":
            windows = starts[:, None, None] + offsets.clip(0, 9)
        else:
            flat = (starts[:, None] + np.arange(10)).ravel()
            windows = flat[(np.arange(len(flat))[:, None] + np.arange(-5, 5)).clip(0, len(flat)-1)]
    x = trace[windows.reshape(-1, 10)]
    return np.linalg.norm(np.diff(x, axis=1), axis=2), labels(len(x))


if __name__ == "__main__":
    args = options(__doc__).parse_args()
    rows = []
    for rat in RATS:
        for train_shift, shift in ((0, 0), (30, 30), (0, 30)):
            for mode in ("concat", "padded", "continuous"):
                a, y = features(args.data, rat, "An", train_shift, mode)
                b, t = features(args.data, rat, "B1", shift, mode)
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
                rows.append(dict(rat=rat, train_shift=train_shift, shift=shift, mode=mode, n_train=len(y), n_test=len(t),
                                 accuracy=clf.fit(a, y).score(b, t)))
    results = pd.DataFrame(rows)
    print(results.pivot(index="rat", columns=["train_shift", "shift", "mode"], values="accuracy"))
    print(results.groupby(["train_shift", "shift", "mode"]).mean(numeric_only=True))
    atomic_csv(results, args.out/"boundary_check.csv")
