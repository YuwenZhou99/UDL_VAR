"""Pack a sample_scales run into one OpenAI evaluator NPZ per method."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--paper', action='store_true', help='Require full ImageNet protocol')
    args = parser.parse_args()
    cfg = json.loads((args.run / 'config.json').read_text(encoding='utf8'))
    labels, seeds = cfg['labels'], cfg['seeds']
    if cfg['smoke_test'] or len(set(labels)) != len(labels) or len(set(seeds)) != len(seeds):
        parser.error('Require real weights and distinct labels and seeds')
    if args.paper and (sorted(labels) != list(range(1000)) or len(seeds) != 50 or
                       (cfg['cfg'], cfg['top_p'], cfg['top_k']) != (1.5, 0.96, 900)):
        parser.error('Require classes 0..999, 50 seeds, CFG 1.5, top-p .96 and base top-k 900')
    # One permutation per seed keeps each 5000-image IS split class-balanced.
    rng = np.random.default_rng(42)
    folders = [args.run / f'class{label}_seed{seed}' for seed in seeds
               for label in rng.permutation(labels)]
    for method in cfg['methods']:
        for folder in folders:
            path = folder / (method + '.png')
            if not path.is_file():
                parser.error(f'Missing sample: {path}')
    shape = (len(folders), 256, 256, 3)
    for method in cfg['methods']:
        target = args.run / (method + '.npz')
        if args.resume and target.exists() and all(
                (folder / (method+'.png')).stat().st_mtime_ns <= target.stat().st_mtime_ns
                for folder in folders):
            continue
        tmp = target.with_suffix('.partial')
        with tmp.open('wb') as f:
            import zipfile
            with zipfile.ZipFile(f, 'w') as archive:
                with archive.open('arr_0.npy', 'w', force_zip64=True) as stream:
                    np.lib.format.write_array_header_1_0(stream, dict(
                        descr='|u1', fortran_order=False, shape=shape))
                    for folder in folders:
                        with Image.open(folder / (method + '.png')) as im:
                            if im.size != (256, 256) or im.mode != 'RGB':
                                raise ValueError(f'Expected RGB 256x256 in {folder}')
                            stream.write(im.tobytes())
        tmp.replace(target)
        print(target, shape)


if __name__ == '__main__':
    main()
