"""Collect per-channel JSON results into one compact npz (runs next to the
result directory; no analysis here so that the server copy stays minimal).
Optionally merges supplementary method directories (same channels/seeds)."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np

MAIN_METHODS = ['svd', 'gmd', 'ucd', 'rzf']
DIAG = ['iui_ratio', 'tri_res', 'min_gain', 'raw_waveform_ratio']


def read_dir(res, modes, chans, snrs, methods, pos):
    """Fill (rate, ber, features, nmse, diag) arrays from one result dir."""
    R = np.full((len(modes), len(chans), len(snrs), len(methods)), np.nan)
    BER = np.full_like(R, np.nan)
    FEAT = np.full((len(modes), len(chans), len(snrs), 0), np.nan)
    NMSE = np.full((len(modes), len(chans), len(snrs)), np.nan)
    D = np.full((len(modes), len(chans), len(snrs), len(methods), len(DIAG)), np.nan)
    got = 0
    for f in sorted((Path(res) / 'channels').glob('*.json')):
        d = json.loads(f.read_text())
        if d['channel'] not in pos:
            continue
        c = pos[d['channel']]
        got += 1
        for mi, m in enumerate(modes):
            if m not in d['modes']:
                continue
            for si, r in enumerate(d['modes'][m]):
                if abs(r['snr_db'] - snrs[si]) > 1e-9:
                    raise ValueError(f'snr grid mismatch {r["snr_db"]} vs {snrs[si]}')
                if FEAT.shape[-1] == 0 and 'features' in r:
                    pass
                NMSE[mi, c, si] = r.get('nmse', np.nan)
                for k, mm in r['methods'].items():
                    if k not in methods:
                        continue
                    ki = methods.index(k)
                    R[mi, c, si, ki] = mm['rate']
                    BER[mi, c, si, ki] = mm['ber']
                    if k != 'rzf':
                        D[mi, c, si, ki] = [mm.get(x, np.nan) for x in DIAG]
    return R, BER, NMSE, D, got


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--res', required=True, help='main result dir')
    p.add_argument('--pool', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--modes', default='perfect,fixed,tracking')
    p.add_argument('--extra', default='', help='comma-separated supplementary result dirs')
    a = p.parse_args()
    modes = a.modes.split(',')
    res = Path(a.res)
    files = sorted((res / 'channels').glob('*.json'))
    if not files:
        raise SystemExit('no channel json found')
    man = json.loads((res / 'manifest.json').read_text())
    snrs = [float(x) for x in man['config']['snrs']]
    chans = [int(json.loads(f.read_text())['channel']) for f in files]
    pos = {c: i for i, c in enumerate(chans)}
    probe = json.loads(files[0].read_text())
    nfeat = len(probe['modes'][modes[0]][0]['features']) if 'features' in probe['modes'][modes[0]][0] else 0
    methods = list(MAIN_METHODS)
    extras = [e for e in a.extra.split(',') if e]
    extra_methods = []
    for e in extras:
        ef = sorted((Path(e) / 'channels').glob('*.json'))
        if not ef:
            raise SystemExit(f'no json in extra dir {e}')
        ep = json.loads(ef[0].read_text())
        for m in ep['modes'][modes[0]][0]['methods']:
            if m not in extra_methods:
                extra_methods.append(m)
    methods += extra_methods
    n = len(chans)
    R = np.full((len(modes), n, len(snrs), len(methods)), np.nan)
    BER = np.full_like(R, np.nan)
    FEAT = np.full((len(modes), n, len(snrs), nfeat), np.nan)
    NMSE = np.full((len(modes), n, len(snrs)), np.nan)
    D = np.full((len(modes), n, len(snrs), len(methods), len(DIAG)), np.nan)
    r0, b0, n0, d0, got = read_dir(res, modes, chans, snrs, methods, pos)
    R, BER, NMSE, D = r0, b0, n0, d0
    print('main dir channels', got, '/', n)
    for e in extras:
        r1, b1, n1, d1, g1 = read_dir(e, modes, chans, snrs, methods, pos)
        m = ~np.isnan(r1)
        R[m] = r1[m]
        BER[~np.isnan(b1)] = b1[~np.isnan(b1)]
        print('extra dir', e, 'channels', g1, 'methods', extra_methods)
    # features come only from the main dir
    for f_ in files:
        d = json.loads(f_.read_text())
        c = pos[int(d['channel'])]
        for mi, mo in enumerate(modes):
            for si, r in enumerate(d['modes'][mo]):
                FEAT[mi, c, si] = r['features']
    z = np.load(a.pool)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    hashes = {'main': hashlib.sha256(json.dumps(man['config'], sort_keys=True).encode()).hexdigest()}
    for e in extras:
        em = json.loads((Path(e) / 'manifest.json').read_text())
        hashes[Path(e).name] = hashlib.sha256(json.dumps(em['config'], sort_keys=True).encode()).hexdigest()
    np.savez_compressed(out, modes=np.array(modes), snrs=np.array(snrs), methods=np.array(methods),
                        channels=np.array(chans), rate=R, ber=BER, features=FEAT, nmse=NMSE, diag=D,
                        diag_names=np.array(DIAG),
                        **{s + '_indices': np.asarray(z[s + '_indices']) for s in ['train', 'validation', 'test']},
                        pool_sha256=np.array(hashlib.sha256(Path(a.pool).read_bytes()).hexdigest()),
                        config_sha256=np.array(json.dumps(hashes)))
    print('WROTE', out, 'channels', n, 'methods', methods, 'finite_frac', float(np.mean(np.isfinite(R))), flush=True)


if __name__ == '__main__':
    main()
