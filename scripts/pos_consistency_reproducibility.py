"""CPU-only analysis of saved An/B1 embeddings; no training or shuffled files needed.

python scripts/pos_consistency_reproducibility.py RESULT_DIR [RESULT_DIR ...]
Use --selected-only to produce just the real-model 2x2 heatmap and directional CSV.
Outputs default to ./outputs/position_reproducibility/TIMESTAMP/RESULT_FOLDER/.
All comparisons use the original position_matches.npz sample pairs. Within-session
comparisons use exactly those same session samples. Scores are CEBRA's descriptive
in-sample linear-regression R2, not held-out accuracy. Summary distributions average
both directions for each pair; within-session self-comparisons are excluded.
Run pairs share models and are not independent biological replicates. Percentile
ranks describe where the selected pair falls, not statistical significance.
"""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np


def save_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def score_matrix(embeddings):
    from cebra.integrations.sklearn.metrics import consistency_score
    scores, pairs, _ = consistency_score(embeddings=embeddings, between='runs')
    matrix = np.full((len(embeddings), len(embeddings)), np.nan)
    for score, (i, j) in zip(scores, pairs):
        matrix[int(i), int(j)] = score
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite consistency scores; inspect embedding variance.')
    return matrix


def load_embedding(file, indices, positions, dimension):
    with np.load(file, allow_pickle=False) as saved:
        embedding, labels = saved['embedding'], saved['position']
        if embedding.shape != (len(labels), dimension):
            raise ValueError('Unexpected embedding shape: ' + str(file))
        if indices.max() >= len(labels) or not np.array_equal(labels[indices], positions):
            raise ValueError('Saved matching positions do not correspond to archive: ' + str(file))
        matched = embedding[indices].copy()
        if not np.isfinite(matched).all():
            raise ValueError('Nonfinite embedding: ' + str(file))
        info = {key: saved[key].item() for key in ['run', 'seed', 'final_loss', 'model'] if key in saved}
    return matched, info


def draw_matrix(ax, matrix, title, labels=None):
    image = ax.imshow(matrix * 100, vmin=0, vmax=100, cmap='Blues')
    ax.set_title(title)
    ax.set_xlabel('Target'); ax.set_ylabel('Source')
    if labels:
        ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels); ax.set_yticklabels(labels)
        for i in range(len(labels)):
            for j in range(len(labels)):
                value = matrix[i, j]
                ax.text(j, i, '—' if np.isnan(value) else '%.1f' % (100 * value),
                        ha='center', va='center', color='white' if value > .6 else 'black')
    return image


def analyze(source, destination, selected_only=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    manifest = json.loads((source / 'manifest.json').read_text())
    metadata = manifest.get('metadata', {})
    animal = metadata.get('parameter_set_name', source.name.split('_')[0])
    group = metadata.get('parameter_group', '?')
    dimension = manifest['config']['output_dimension']
    title = '%s · Set %s · %dD' % (animal, group, dimension)
    with np.load(source / 'position_matches.npz') as matches:
        indices = [matches['index_An'], matches['index_B1']]
        positions = [matches['position_An'], matches['position_B1']]
    if len(indices[0]) != len(indices[1]) or len(indices[0]) < 2:
        raise ValueError('Invalid position matches.')
    for index in indices:
        if index.dtype.kind not in 'iu' or np.any(index < 0) or len(np.unique(index)) != len(index):
            raise ValueError('Matching indices must be unique nonnegative integers.')
    selected, selections = [], []
    for k, name in enumerate(['An', 'B1']):
        embedding, _ = load_embedding(source / (name + '_embedding.npz'), indices[k], positions[k], dimension)
        selected.append(embedding)
        selections.append(json.loads((source / (name + '_selected.json')).read_text()))
    selected_matrix = score_matrix(selected)
    destination.mkdir(parents=True, exist_ok=False)
    selected_rows = [dict(animal=animal, parameter_group=group, source=a, target=b,
                         r2=selected_matrix[i,j], percent=100*selected_matrix[i,j],
                         n_matches=len(indices[0]), source_run=selections[i]['run'], target_run=selections[j]['run'])
                     for i,a in enumerate(['An','B1']) for j,b in enumerate(['An','B1']) if i != j]
    save_csv(destination / 'selected_real_pairs.csv', selected_rows)
    fig, ax = plt.subplots(figsize=(5,4.5), constrained_layout=True)
    image = draw_matrix(ax, selected_matrix, title + '\nSelected real-model consistency', ['An','B1'])
    fig.colorbar(image, ax=ax, label='Consistency (R² × 100)')
    for extension in ['png','svg']:
        fig.savefig(destination / ('selected_real_heatmap.' + extension), dpi=180)
    plt.close(fig)
    if not selected_only:
        n = int(manifest['repeats'])
        if n < 2:
            raise ValueError('At least two runs required for reproducibility.')
        embeddings, run_rows = [], []
        for k,name in enumerate(['An','B1']):
            for run in range(n):
                file = source / 'all_runs' / name / ('run_%03d.npz' % run)
                embedding, info = load_embedding(file, indices[k], positions[k], dimension)
                if info.get('run') != run or info.get('model') != name:
                    raise ValueError('Run identity mismatch: ' + str(file))
                if run == selections[k]['run'] and not np.array_equal(embedding, selected[k]):
                    raise ValueError('Selected embedding differs from selected run archive: ' + str(file))
                embeddings.append(embedding)
                run_rows.append(dict(session=name, **info))
        matrix = score_matrix(embeddings)
        names = ['An'] * n + ['B1'] * n
        rows = [dict(source=names[i], source_run=i % n, target=names[j], target_run=j % n,
                     r2=matrix[i,j], percent=matrix[i,j]*100, n_matches=len(indices[0]))
                for i in range(2*n) for j in range(2*n) if i != j]
        save_csv(destination / 'all_directional_pairs.csv', rows)
        save_csv(destination / 'runs.csv', run_rows)
        symmetric = (matrix + matrix.T) / 2
        cross = symmetric[:n,n:]
        distributions = {'Within An': symmetric[:n,:n][np.triu_indices(n,1)],
                         'Within B1': symmetric[n:,n:][np.triu_indices(n,1)],
                         'Across An–B1 (all pairs)': cross.ravel(),
                         'Across An–B1 (same run index)': np.diag(cross)}
        selected_mean = float((selected_matrix[0,1]+selected_matrix[1,0])/2)
        summary = []
        for name, values in distributions.items():
            summary.append(dict(animal=animal, parameter_group=group, comparison=name,
                                n_pairs=len(values), mean_percent=float(values.mean()*100),
                                median_percent=float(np.median(values)*100),
                                p05_percent=float(np.percentile(values,5)*100),
                                p95_percent=float(np.percentile(values,95)*100)))
        save_csv(destination / 'summary.csv', summary)
        np.savez_compressed(destination / 'run_consistency_matrices.npz', directional=matrix,
                            symmetric=symmetric, cross_symmetric=cross, run_indices=np.arange(n))
        percentile = 100 * (np.sum(cross < selected_mean) + .5*np.sum(cross == selected_mean))/cross.size
        report = dict(source=str(source.resolve()), animal=animal, parameter_group=group,
                      n_runs=n, n_matches=len(indices[0]), selected_run_An=selections[0]['run'],
                      selected_run_B1=selections[1]['run'], selected_mean_percent=100*selected_mean,
                      selected_pair_percentile_midrank=percentile,
                      interpretation='Descriptive in-sample R2. Pairs are dependent; percentiles are not p-values.',
                      summaries=summary)
        (destination / 'summary.json').write_text(json.dumps(report, indent=2))
        fig, axes = plt.subplots(1,3,figsize=(14,4.5),constrained_layout=True)
        for ax, data, label in zip(axes,[symmetric[:n,:n],symmetric[n:,n:],cross],
                                   ['Within An','Within B1','An vs B1']):
            image=draw_matrix(ax,data,label+' (mean of directions)')
            ax.set_xlabel('Run index (zero-based)'); ax.set_ylabel('Run index (zero-based)')
            ticks=sorted(set(list(range(0,n,5))+[n-1]))
            ax.set_xticks(ticks); ax.set_yticks(ticks)
        axes[2].set_xlabel('B1 run index'); axes[2].set_ylabel('An run index')
        axes[2].plot(selections[1]['run'], selections[0]['run'],'s',mfc='none',mec='red',ms=11)
        fig.suptitle(title + ' · matched samples only')
        fig.colorbar(image,ax=axes,label='Consistency (R² × 100)')
        for extension in ['png','svg']:
            fig.savefig(destination / ('reproducibility_heatmaps.'+extension),dpi=180)
        plt.close(fig)
        print(json.dumps(report,indent=2),flush=True)
    print('Saved:',destination,flush=True)
    return selected_rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path,nargs='+')
    parser.add_argument('--selected-only',action='store_true')
    parser.add_argument('--output-dir',type=Path,default=Path('outputs/position_reproducibility'))
    args=parser.parse_args()
    args.results.sort(key=lambda path: path.name)
    root=args.output_dir / datetime.now().strftime('%Y-%m-%d_%H-%M-%S_%f')
    combined=[]
    for source in args.results:
        combined.extend(analyze(source,root/source.name,args.selected_only))
    save_csv(root/'selected_real_pairs_all_animals.csv',combined)
    if not args.selected_only:
        summaries=[]
        for source in args.results:
            report=json.loads((root/source.name/'summary.json').read_text())
            summaries.extend(report['summaries'])
        save_csv(root/'reproducibility_summary_all_animals.csv',summaries)
    if len(args.results)>1:
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,len(args.results),figsize=(4*len(args.results)+1,4),
                              constrained_layout=True)
        for k,ax in enumerate(axes):
            forward,reverse=combined[2*k:2*k+2]
            matrix=np.array([[np.nan,forward['r2']],[reverse['r2'],np.nan]])
            image=draw_matrix(ax,matrix,'%s · Set %s' %
                              (forward['animal'],forward['parameter_group']),['An','B1'])
        fig.colorbar(image,ax=axes,label='Consistency (R² × 100)')
        for extension in ['png','svg']:
            fig.savefig(root/('selected_real_heatmaps_all_animals.'+extension),dpi=180)
        plt.close(fig)


if __name__=='__main__':
    main()
