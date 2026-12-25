"""Paired sampling experiments for VAR-d16. Run python sample_scales.py --help."""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw

from models import VAR, VQVAE, build_vae_var
from models.sampling import ScaleSampling


def load_models(device, smoke):
    if smoke:
        scales = (1, 2, 4)
        vae = VQVAE(ch=32, vocab_size=128, v_patch_nums=scales).to(device)
        var = VAR(vae, depth=2, embed_dim=64, num_heads=2, patch_nums=scales).to(device)
        return vae.eval(), var.eval()

    paths = []
    for name in ('vae_ch160v4096z32.pth', 'var_d16.pth'):
        if Path(name).is_file():
            paths.append(name)
        else:
            try:
                paths.append(hf_hub_download('FoundationVision/var', name, local_files_only=True))
            except FileNotFoundError:
                paths.append(hf_hub_download('FoundationVision/var', name))
    vae, var = build_vae_var(device=device, depth=16)
    for model, path in zip((vae, var), paths):
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        model.eval()
    return vae, var


def make_policies(args):
    return {
        'baseline': ScaleSampling(),
        'fixed': ScaleSampling(args.fixed, args.fixed),
        'increasing': ScaleSampling(args.low, args.high),
        'decreasing': ScaleSampling(args.high, args.low),
        'entropy': ScaleSampling(args.high, args.low, by_entropy=True),
        'dynamic-k': ScaleSampling(final_k=args.k_end),
        'combined': ScaleSampling(args.high, args.low, by_entropy=True, final_k=args.k_end),
    }


def add_sampling_args(parser, *, cfg, top_p, fixed):
    methods = 'baseline fixed increasing decreasing entropy dynamic-k combined'.split()
    parser.add_argument('--methods', nargs='+', choices=methods, default=methods)
    defaults = dict(cfg=cfg, top_p=top_p, fixed=fixed, low=0.7, high=1.2,
                    top_k=900, k_start=300, k_end=1200)
    for name, value in defaults.items():
        parser.add_argument('--' + name.replace('_', '-'), type=type(value), default=value)


def validate_sampling(parser, args):
    if len(set(args.methods)) != len(args.methods):
        parser.error('Choose distinct methods')
    if not (0 <= args.top_p <= 1 and 0 < args.low <= args.high and args.fixed > 0):
        parser.error('Require top-p in [0,1], positive fixed and 0 < low <= high')
    if not all(1 <= k <= 4096 for k in (args.top_k, args.k_start, args.k_end)):
        parser.error('Top-k values must be 1..4096')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_sampling_args(parser, cfg=4.0, top_p=0.95, fixed=0.8)
    parser.add_argument('--labels', nargs='+', type=int, default=[207])
    parser.add_argument('--seeds', nargs='+', type=int, default=[42])
    parser.add_argument('--out', type=Path, default=Path('local_output_sampling'))
    parser.add_argument('--smoke-test', action='store_true', help='Small random model, no downloads')
    parser.add_argument('--eval-set', action='store_true',
                        help='Use separate RNG seeds per class and omit comparison grids')
    args = parser.parse_args()
    if not all(0 <= label < 1000 for label in args.labels):
        parser.error('ImageNet labels must be 0..999')
    validate_sampling(parser, args)
    if args.smoke_test:
        args.top_k, args.k_start, args.k_end = 64, 32, 96
        torch.set_num_threads(2)
    policies = make_policies(args)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('Device:', device, 'Random smoke test:', args.smoke_test, flush=True)
    torch.manual_seed(0)
    vae, var = load_models(device, args.smoke_test)
    prefix = 'smoke_' if args.smoke_test else 'd16_'
    out = args.out / (prefix + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True)
    (out / 'config.json').write_text(json.dumps(dict(vars(args), device=device, torch=torch.__version__),
                                                default=str, indent=2), encoding='utf8')
    with (out / 'scales.csv').open('w', newline='') as f, torch.no_grad(), torch.autocast(
            'cuda', dtype=torch.float16, enabled=device == 'cuda'):
        writer = csv.DictWriter(f, fieldnames='label seed method image scale entropy temperature top_k'.split())
        writer.writeheader()
        for label in args.labels:
            for seed in args.seeds:
                folder = out / f'class{label}_seed{seed}'
                folder.mkdir(exist_ok=True)
                if not args.eval_set:
                    size = var.patch_nums[-1] * vae.downsample
                    width = max(size, 100)
                    grid = Image.new('RGB', (width * len(args.methods), size + 24), 'white')
                    draw = ImageDraw.Draw(grid)
                for col, method in enumerate(args.methods):
                    policy = policies[method]
                    trace = []
                    actual_seed = seed * 1000 + label if args.eval_set else seed
                    kwargs = dict(B=1, label_B=label, g_seed=actual_seed, cfg=args.cfg, top_p=args.top_p,
                                  top_k=args.k_start if policy.final_k else args.top_k)
                    img = var.autoregressive_infer_cfg(**kwargs, sampling=policy, trace=trace)
                    if args.smoke_test and method == 'baseline':
                        torch.testing.assert_close(img, var.autoregressive_infer_cfg(**kwargs), rtol=0, atol=0)
                    assert len(trace) == len(var.patch_nums) and torch.isfinite(img).all()
                    writer.writerows(dict(row, label=label, seed=seed, method=method) for row in trace)
                    image = Image.fromarray(img[0].permute(1, 2, 0).mul(255).round().byte().cpu().numpy())
                    image.save(folder / (method + '.png'))
                    if not args.eval_set:
                        grid.paste(image, (col * width, 24))
                        draw.text((col * width + 4, 4), method, fill='black')
                if not args.eval_set:
                    grid.save(folder / 'comparison.png')
                f.flush()
                print(folder.resolve(), flush=True)


if __name__ == '__main__':
    main()
