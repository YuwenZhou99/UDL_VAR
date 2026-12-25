"""Run paired VAR evaluation. Re-run the same command to resume."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import time

from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent


def save_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf8')
    tmp.replace(path)


def generate(args, out, pairs):
    import torch
    from sample_scales import load_models, make_policies
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    policies = make_policies(args)
    model = None
    state = out / 'batches'
    state.mkdir(exist_ok=True)
    records = {m: 0.0 for m in args.methods}
    fields = 'label seed method image scale entropy temperature top_k batch_seed'.split()
    with (out / 'scales.partial').open('w', newline='') as f, tqdm(
            total=len(pairs)*len(args.methods), unit='img', desc=device) as bar:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for start in range(0, len(pairs), args.batch_size):
            batch = pairs[start:start+args.batch_size]
            seed = 420000 + start
            for method in args.methods:
                paths = [out / f'class{c}_seed{s}' / (method+'.png') for c,s in batch]
                mark = state / f'{start}_{method}.json'
                if mark.exists() and all(p.is_file() for p in paths):
                    data = json.loads(mark.read_text())
                else:
                    if model is None:
                        vae, model = load_models(device, False)
                    policy = policies[method]
                    labels = torch.tensor([c for c,s in batch], device=device)
                    trace = []
                    bar.set_postfix_str(method, refresh=False)
                    t = time.perf_counter()
                    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=device=='cuda'):
                        imgs = model.autoregressive_infer_cfg(
                            B=len(batch), label_B=labels, g_seed=seed, cfg=args.cfg,
                            top_p=args.top_p, top_k=args.k_start if policy.final_k else args.top_k,
                            sampling=policy, trace=trace, more_smooth=False)
                    if len(trace) != len(batch)*10 or not torch.isfinite(imgs).all():
                        raise RuntimeError('Invalid output at batch %d' % start)
                    pixels = imgs.permute(0,2,3,1).mul(255).round().byte().cpu().numpy()
                    elapsed = time.perf_counter()-t
                    for path, arr in zip(paths, pixels):
                        path.parent.mkdir(exist_ok=True)
                        Image.fromarray(arr).save(path)
                    data = dict(seconds=elapsed, trace=trace)
                    save_json(mark, data)
                records[method] += data['seconds']
                for row in data['trace']:
                    c,s = batch[row['image']]
                    writer.writerow(dict(row, label=c, seed=s, method=method, batch_seed=seed))
                bar.update(len(batch))
    (out / 'scales.partial').replace(out / 'scales.csv')
    save_json(out / 'timings.json', {m:v/len(pairs) for m,v in records.items()})


def main():
    from sample_scales import add_sampling_args, validate_sampling
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--samples-per-class', type=int, default=5)
    p.add_argument('--classes', type=int, default=1000)
    p.add_argument('--batch-size', type=int, default=4)
    add_sampling_args(p, cfg=1.5, top_p=0.96, fixed=0.85)
    p.add_argument('--out', type=Path)
    p.add_argument('--skip-metrics', action='store_true')
    a = p.parse_args()
    validate_sampling(p, a)
    if not (1 <= a.classes <= 1000 and a.samples_per_class > 0 and a.batch_size > 0):
        p.error('Check classes, sample counts and batch size')
    n = a.classes*a.samples_per_class
    if n < 4 and not a.skip_metrics:
        p.error('Precision/Recall require at least four samples. Use --skip-metrics for tiny tests.')
    out = a.out or Path('local_output_sampling') / f'eval_{a.classes}x{a.samples_per_class}'
    out.mkdir(parents=True, exist_ok=True)
    cfg = {k:v for k,v in vars(a).items() if k not in ('out','skip_metrics')}
    cfg.update(labels=list(range(a.classes)), seeds=list(range(a.samples_per_class)),
               smoke_test=False, rng='420000 + batch start, seed-major')
    config = out / 'config.json'
    if config.exists() and json.loads(config.read_text()) != cfg:
        p.error('Different settings in output directory. Set --out to a new directory.')
    if not config.exists() and any(out.iterdir()):
        p.error('Choose an empty --out directory')
    save_json(config, cfg)
    print(out.resolve(), flush=True)
    pairs = [(c,s) for s in cfg['seeds'] for c in cfg['labels']]
    generate(a, out, pairs)
    subprocess.run([sys.executable, ROOT/'export_eval.py', out, '--resume'], check=True)
    cmd = [sys.executable, ROOT/'eval_report.py', out]
    if a.skip_metrics:
        cmd.append('--skip-metrics')
    subprocess.run(cmd, check=True)


if __name__ == '__main__':
    main()
