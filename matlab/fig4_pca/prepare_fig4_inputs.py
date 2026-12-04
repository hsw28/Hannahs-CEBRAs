"""Read-only source audit and NPZ-to-MAT transfer. All analysis is in MATLAB.

Uses the original CEBRA input exports, not a newly reconstructed label vector.
"""
from pathlib import Path
import csv
import re
import h5py
import numpy as np
from scipy.io import loadmat, savemat

ROOT = Path('/Users/Hannah/Programming/data_eyeblink')
OUT = Path(__file__).resolve().parents[2] / 'outputs/fig4_pca_matlab'
NPZ = ROOT / 'geometry_preservation_outputs/geometry_preservation_outputs_trial_ids'
OUT.mkdir(parents=True, exist_ok=True)


def array(path):
    if h5py.is_hdf5(path):
        with h5py.File(path, 'r') as f:
            keys = [k for k in f if not k.startswith('#')]
            assert len(keys) == 1
            return f[keys[0]][()].T
    d = {k: v for k, v in loadmat(path).items() if not k.startswith('_')}
    assert len(d) == 1
    return next(iter(d.values()))


audit = []
with h5py.File(ROOT / 'tebc_paper_data1.mat', 'r') as workspace:
    for rat in ['rat0222', 'rat0307', 'rat0313', 'rat0314', 'rat0816']:
        r = workspace[rat]
        text = lambda key: ''.join(chr(int(x)) for x in r[key][()].flat)
        an = text('An')
        dates = sorted(k[9:] for k in r['Ca_peaks'] if
                       re.fullmatch(r'CA_peaks_\d{4}_\d{2}_\d{2}', k))
        b1 = dates[dates.index(an) + 2]
        month, day = map(int, re.split(r'[/-]', text('B1')))
        assert b1 == f'{an[:4]}_{month:02d}_{day:02d}', 'B1 convention conflict'
        folder = ROOT / ('rat314' if rat == 'rat0314' else rat) / 'cebra_variables'
        candidates = list(NPZ.glob(f'geometry_preservation_{rat}_*.npz'))
        assert len(candidates) == 1
        with np.load(candidates[0]) as z:
            for env, key, date in [('An', 'A', an), ('B1', 'B', b1)]:
                trace_path = folder / f'trace{env}.mat'
                label_path = folder / f'eyeblink{env}.mat'
                x = array(trace_path).T
                label_time = array(label_path).T
                reference = r['Ca_traces']['CA_traces_' + date][()]
                assert np.array_equal(x, reference, equal_nan=True), 'Neural source mismatch'
                reference_labels = r['CSUS_id']['CSUS_id_' + date][()]
                assert np.array_equal(label_time[:, 1], reference_labels[:, 1])
                differing_labels = int(np.sum(label_time[:, 0] != reference_labels[:, 0]))
                idx = np.flatnonzero(label_time[:, 0] > 0)
                trimmed = 0
                if len(idx) % 10 == 9:
                    idx = idx[9:]
                    trimmed = 9
                raw = label_time[idx, 0]
                assert np.array_equal(raw, np.tile(np.arange(1, 11), len(raw)//10))
                # Every ten-row epoch sequence is one contiguous imaging segment.
                assert np.all(np.diff(idx.reshape(-1, 10), axis=1) == 1)
                labels = np.ceil(raw/2).astype(int)
                assert np.array_equal(labels, z['labels' + key])
                trials = z['trial_ids' + key]
                assert np.array_equal(trials, np.repeat(np.arange(len(raw)//10), 10))
                cs = r['CS_times']['CS_' + date][()].flatten()
                assert np.all(np.diff(cs) > 0)
                times = label_time[idx, 1]
                # Epoch 1 is the frame immediately before/at tone onset.
                # Nearest tone handles this frame quantization without
                # assigning the first frame to the previous trial.
                tone_trials = np.argmin(abs(times[:, None]-cs[None, :]), axis=1)
                blocks = tone_trials.reshape(-1, 10)
                assert np.all(blocks == blocks[:, :1]) and len(np.unique(blocks[:, 0])) == len(blocks)
                frame_dt = np.median(np.diff(label_time[:, 1]))
                onset_error = abs(times[::10]-cs[blocks[:, 0]])
                verified_onsets = onset_error <= 1.1*frame_dt
                # Preserve the original decoder's epoch labels even if a
                # newer workspace CS timestamp differs. Flag, never repair.
                cs_trial_id = tone_trials+1
                cs_trial_id[np.repeat(~verified_onsets,10)] = -1
                assert np.all(np.isfinite(x[idx]))
                target = OUT / f'{rat}_{env}_input.mat'
                savemat(target, dict(X=x[idx], y=labels[:, None],
                    trialId=trials[:, None], frameIdx=(idx+1)[:, None],
                    timestamps=times[:, None], csTrialId=cs_trial_id[:, None],
                    embeddingRuns=z['embedding'+key+'_runs'], rat=rat,
                    session=env, date=date, neuralSource=str(trace_path),
                    labelSource=str(label_path), embeddingSource=str(candidates[0])),
                    do_compression=True)
                audit.append(dict(rat=rat, session=env, date=date, samples=len(idx),
                    neurons=x.shape[1], trials=len(blocks), trimmed_frames=trimmed,
                    exported_labels_differ_from_workspace=differing_labels,
                    neural_export_matches_workspace=True,
                    trial_blocks_verified_in_export=True,
                    blocks_with_CS_onset_mismatch=int(sum(~verified_onsets)),
                    maximum_CS_onset_error_seconds=float(max(onset_error))))
with (OUT / 'input_audit.csv').open('w') as f:
    writer = csv.DictWriter(f, fieldnames=audit[0].keys())
    writer.writeheader(); writer.writerows(audit)
for row in audit:
    print(row)
