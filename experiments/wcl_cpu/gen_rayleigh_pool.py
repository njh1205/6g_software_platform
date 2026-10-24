"""i.i.d. Rayleigh pool with the same schema as generate_cdla_tf.py output."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--count', type=int, default=1000)
    p.add_argument('--prior-links', type=int, default=2048)
    p.add_argument('--seed', type=int, default=20261008)
    p.add_argument('--nt', type=int, default=64)
    p.add_argument('--nr', type=int, default=4)
    p.add_argument('--k', type=int, default=8)
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    def group(size):
        h = (rng.standard_normal((size, a.nr, a.nt)) + 1j * rng.standard_normal((size, a.nr, a.nt))) / np.sqrt(2 * a.nr)
        return h
    channels = np.stack([group(a.k) for _ in range(a.count)])
    prior = group(a.prior_links)
    perm = np.random.default_rng(a.seed + 91).permutation(a.count)
    tr = int(.6 * a.count); va = int(.8 * a.count)
    np.savez_compressed(out / 'pool.npz', channels=channels, prior_channels=prior,
                        train_indices=perm[:tr], validation_indices=perm[tr:va],
                        test_indices=perm[va:], channel_type='rayleigh', seed=a.seed)
    info = vars(a) | {'status': 'complete', 'pool_sha256': hashlib.sha256((out / 'pool.npz').read_bytes()).hexdigest()}
    (out / 'generation.json').write_text(json.dumps(info, indent=2))
    print('DONE', out)

if __name__ == '__main__':
    main()
