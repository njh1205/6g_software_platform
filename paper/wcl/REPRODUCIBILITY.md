# Reproducibility record — WCL letter "Receiver-Aware Switching Between SVD and GMD Precoding"

All numbers in `main.tex` are produced by the scripts in
`mix_precode/experiments/wcl_cpu/` from the archived artifacts in `paper/wcl/data/`.
Nothing in the letter is hand-computed.

## Chain of artifacts
| artifact | hash / location | produced by |
|---|---|---|
| CDL-A channel pool (1000 groups + 2048 prior links) | `pool_sha256 = 69275f6666d4665e24844434f870aade5e7e756f41231359617e240ffe71ca54` | `generate_cdla_tf.py` (Sionna 1.1.0 / TF 2.15.1, CPU), script sha `8e0d403d...` |
| main paired evaluation (1000 ch x 13 SNR x 3 CSI modes x {svd,gmd,ucd,rzf}) | `wcl_results/main_eval/` on the Xeon host; config hash in `data/summary.json:meta.config_sha256` | `evaluate.py` (archived variant, sha `e55672ce...`) |
| supplementary water-filled SVD branch | `wcl_results/extra_eval/` | `evaluate_extra.py` (same seeds/batches => paired) |
| merged compact results | `data/final_results.npz` | `collect.py --res main_eval --extra extra_eval` |
| aggregate (policies, CIs, thresholds, predictors) | `data/summary.json`, `data/digest.md` | `analyze.py --data final_results.npz` |
| theory validation (gains, analytic reference, asymptotic laws) | `data/theory_check.json`, `data/theory_lambdas.npz` | `theory_check.py --channels 40 --grid 260 --nodes 24` |
| figures | `figures/fig1..fig5` | `analyze.py` (fig1-3,5) and `fig_theory.py` (fig4) |
| letter | `main.pdf` | `./build.sh` (TeX Live 2025, IEEEtran) |

## Code-variant note (important)
The archived main run was launched with an `evaluate.py` whose channel-vectorization
used C-order reshapes (manifest code sha `139d08ac...`); the archived source uses
F-order reshapes (`e55672ce...`). Both variants are internally consistent
(prior, observation and estimate use the same convention), and re-running channels
0-2 with the archived source reproduces every rate of the archived run to within
**0.0104 bit/s/Hz** (max over 468 paired values), i.e. at the level of floating-point
summation order. All reported effects are 1-2 orders of magnitude larger.

## Where each headline number comes from
* crossing median/std, thresholds, win fractions, CIs: `data/summary.json -> modes.<mode>.crossing / thresholds / delta`
* rate curves and SNR savings: `modes.<mode>.policies / snr_saving`
* predictors: `modes.<mode>.learned_ols / learned_thr / learned_cls`
* quadratic regret bound: `modes.<mode>.crossing.regret_bound_bits(_Lmed)` (uses `L_median_bits_per_dB`); the letter reports the band-average form `L*E[err^2]/(2W)` with W = 30 dB
* structural identities, analytic reference errors, AM-GM law, folding penalty: `data/theory_check.json -> checks / comparison`

## Regeneration commands (Xeon host, container `mix_sionna_cpu`, workdir `/work/wcl`)
```
python3 experiments/wcl_cpu/generate_cdla_tf.py --out cdla_main_pool --count 1000 --prior-links 2048
python3 experiments/wcl_cpu/evaluate.py --pool cdla_main_pool/pool.npz --out wcl_results/main_eval \
  --count 1000 --samples 256 --repeats 2 --cal-samples 4096 \
  --snrs 5,7.5,10,12.5,15,17.5,20,22.5,25,27.5,30,32.5,35 --workers 16 --modes perfect,fixed,tracking --pilot-snr 20
python3 experiments/wcl_cpu/evaluate_extra.py --pool cdla_main_pool/pool.npz --out wcl_results/extra_eval \
  --count 1000 --samples 256 --repeats 2 --cal-samples 4096 --snrs <same> --workers 16 --modes perfect,fixed,tracking --pilot-snr 20
python3 experiments/wcl_cpu/collect.py --res wcl_results/main_eval --extra wcl_results/extra_eval \
  --pool cdla_main_pool/pool.npz --out wcl_results/final.npz
python3 experiments/wcl_cpu/analyze.py --data final.npz --outdir out --boot 2000 --modes perfect,tracking,fixed
python3 experiments/wcl_cpu/theory_check.py --pool pool.npz --data final.npz --channels 40 --grid 260 --nodes 24 --out theory
python3 experiments/wcl_cpu/fig_theory.py --json theory/theory_check.json --out figures
```
Splits are disjoint at the channel level (600/200/200); thresholds and predictors are
fitted on train only, validated on validation, and reported on test only. All
confidence intervals are 2000-replicate bootstrap resamples of independent channels.
