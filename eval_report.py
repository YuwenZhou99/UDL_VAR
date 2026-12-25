"""OpenAI guided-diffusion metrics and plots for run_experiment.py."""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import numpy as np
from tqdm import tqdm
from run_experiment import save_json

CACHE = Path(__file__).resolve().parent / 'local_output_sampling'
BASE = 'https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches/'
SOURCE = 'https://raw.githubusercontent.com/openai/guided-diffusion/main/evaluations/evaluator.py'
DIGEST = 'c8f10ab1406c45d105d7f5b347e5be06c118bd2ddef1c54789c263ebae7f1ca7'


def fetch(url):
    import requests
    path = CACHE / url.split('/')[-1]
    if path.exists():
        return path
    tmp = path.with_suffix('.download')
    offset = tmp.stat().st_size if tmp.exists() else 0
    with requests.get(url, headers={'Range':f'bytes={offset}-'} if offset else {},
                      stream=True, timeout=120) as r:
        r.raise_for_status()
        if r.status_code != 206:
            offset = 0
        total = int(r.headers.get('Content-Length', 0)) + offset
        with tmp.open('ab' if offset else 'wb') as f, tqdm(
                total=total or None, initial=offset, unit='B', unit_scale=True, desc=path.name) as bar:
            for chunk in r.iter_content(1024**2):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.replace(path)
    return path


def official():
    CACHE.mkdir(exist_ok=True, parents=True)
    src = fetch(SOURCE)
    if hashlib.sha256(src.read_bytes()).hexdigest() != DIGEST:
        raise RuntimeError('Unexpected official evaluator source. Check ' + str(src))
    spec = importlib.util.spec_from_file_location('openai_eval', src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.INCEPTION_V3_PATH = str(fetch(BASE+'classify_image_graph_def.pb'))
    mod.tf.disable_eager_execution()
    return mod


def evaluate(out, methods):
    scores = {}
    pending = []
    for m in methods:
        path = out / (m+'.metrics.json')
        if path.exists() and path.stat().st_mtime_ns >= (out/(m+'.npz')).stat().st_mtime_ns:
            scores[m] = json.loads(path.read_text())
        else:
            pending.append(m)
    if not pending:
        return scores
    mod = official()
    ref = fetch(BASE+'imagenet/256/VIRTUAL_imagenet256_labeled.npz')
    with mod.tf.Session(config=mod.tf.ConfigProto(allow_soft_placement=True)) as sess:
        ev = mod.Evaluator(sess, batch_size=16)
        ev.manifold_estimator.row_batch_size = 512
        ev.manifold_estimator.col_batch_size = 2048
        cache = CACHE/'imagenet256_pool.npy'
        if not cache.exists() or cache.stat().st_mtime < ref.stat().st_mtime:
            print('Extracting reference features', flush=True)
            pool = ev.read_activations(str(ref))[0]
            tmp = CACHE/'pool.partial.npy'
            np.save(tmp, pool)
            tmp.replace(cache)
        real = np.load(cache)
        with np.load(ref) as data:
            stats = mod.FIDStatistics(data['mu'], data['sigma'])
        for m in pending:
            print('Evaluating', m, flush=True)
            pool = ev.read_activations(str(out/(m+'.npz')))[0]
            fid = ev.compute_statistics(pool).frechet_distance(stats)
            isc = ev.compute_inception_score(pool)
            precision, recall = ev.compute_prec_recall(real, pool)
            scores[m] = dict(FID=float(fid), IS=isc, precision=precision, recall=recall)
            save_json(out/(m+'.metrics.json'), scores[m])
            print(m, scores[m], flush=True)
    return scores


def table(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(out, scores):
    os.environ.setdefault('MPLCONFIGDIR', str(CACHE/'mpl'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cfg = json.loads((out/'config.json').read_text())
    times = json.loads((out/'timings.json').read_text())
    methods = cfg['methods']
    values = {m:{} for m in methods}
    with (out/'scales.csv').open() as f:
        for r in csv.DictReader(f):
            values[r['method']].setdefault(int(r['scale']), []).append(
                [float(r['entropy']), float(r['temperature'])])
    scales = sorted(values[methods[0]])
    rows, summary = [], []
    for m in methods:
        v = np.array([values[m][s] for s in scales])
        for s, x in zip(scales,v):
            summary.append(dict(method=m,scale=s,entropy=x[:,0].mean(),entropy_std=x[:,0].std(),
                                temperature=x[:,1].mean(),temperature_std=x[:,1].std()))
        rows.append(dict(method=m,images=v.shape[1],mean_entropy=v[:,:,0].mean(),
                         mean_temperature=v[:,:,1].mean(),seconds_per_image=times[m],**scores.get(m,{})))
    table(out/'scale_summary.csv',summary)
    table(out/'metrics.csv',rows)
    abl = [dict(**r,adaptive=int(r['method'] in ('entropy','combined')),
                dynamic_k=int(r['method'] in ('dynamic-k','combined'))) for r in rows
           if r['method'] in ('baseline','entropy','dynamic-k','combined')]
    if abl:
        table(out/'ablation_study.csv',abl)
    for key in ('entropy','temperature'):
        fig, ax = plt.subplots(figsize=(9,5), layout='constrained')
        for m in methods:
            ax.plot(scales,[r[key] for r in summary if r['method']==m],'.-',label=m)
        ax.set(xticks=scales, xlabel='Token grid side length', ylabel=key.capitalize())
        ax.legend(ncol=2)
        fig.savefig(out/(key+'_vs_scale.png'),dpi=160)
        plt.close(fig)
    if scores:
        for key in ('FID','IS','precision','recall'):
            fig, ax = plt.subplots(figsize=(9,5), layout='constrained')
            bars = ax.bar(methods,[scores[m][key] for m in methods],color='#267678')
            ax.bar_label(bars,fmt='%.3f')
            ax.margins(y=.15)
            ax.set_title(f"{key}  /  {rows[0]['images']} samples per method")
            fig.savefig(out/(key.lower()+'_comparison.png'),dpi=160)
            plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path)
    p.add_argument('--skip-metrics',action='store_true')
    a = p.parse_args()
    cfg = json.loads((a.run/'config.json').read_text())
    if not a.skip_metrics:
        report(a.run,evaluate(a.run,cfg['methods']))
    elif not (a.run/'metrics.csv').exists():
        report(a.run,{})
    print('Results:', a.run.resolve())
