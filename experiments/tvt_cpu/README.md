# TVT CPU threshold complexity experiment, 2026-10-08

`benchmark.py` is the real-receiver comparison used in `paper/tvt_short`.
`cheap_baselines.py` measures consistent proxy tolerances and the cheap log-energy rule.
`summarize.py` generates manuscript numbers/table/three figures from archived results.

## Experiment
- Xeon Platinum 8462Y+; torch 2.1.0+cpu, numpy 1.26.4.
- Training: four torch threads, 400 epochs, same existing attention class read by AST
  from `ai/train_threshold_per_config.py` (source snapshot/hash archived).
- Timing: one pinned CPU core, BLAS and torch single-thread, warm batch-one and
  batch-200 timings separately. Model loading and training are not included.
- Perfect CSI; unchanged K8 Nt128 Nr4 Nrf32 d4 normalized Sionna CDL-A channel pool.
- 600/200/200 disjoint train/validation/test groups. No new test split selection.
- NN predictions evaluated on all 200 test groups; physical receiver bisection on
  the first 24 test IDs fixed by the existing random split.
- Receiver search interval [10,30]dB; tolerances 1, .25, .1, .01dB; 512 symbols/call.
  RF/BD/power whitening/reduced SVD factors cached. UCD construction matches the
  original pipeline to 1e-9 in a runtime assertion. Calibration and demapping use
  the project `evaluate_chain`, actual Gray labels and THP modulo/replicas.
- Search uses common random samples within a channel; no fresh noise each midpoint.
- First 8 test groups also searched with independent 4096-symbol samples at .05dB
  tolerance. These are a check, not a high-precision reference for all 200 groups.
- For nested tolerance measurements, the standalone search time is reconstructed
  by adding the actual measured costs of its query prefix. Total new elapsed time
  and each query rate are also stored. No repeated common work artificially added.

## Exact provenance
`results/summary.json` includes hashes of pool/data/benchmark/model source, CPU
settings, all test predictions, timings, per-channel searches and training times.
`results/tvt_benchmark_executed.py` is the exact server source used for this run.
`results/tvt_model_source.py` is the exact existing model-class source.
Checkpoints, epoch traces and each of the 24 receiver-search JSONs are retained.
The local `benchmark.py` has one additional explanatory comment; calculations
are unchanged. Source hashes in the summary refer to the executed snapshot.

## Excluded prototype
The early `experiments/wcl_cpu/benchmark_ai_bisection.py` prototype is disabled.
Its receiver workload was NOT the physical UCD-THP chain and its throughput was
not batch-one inference. None of that prototype's numbers enter the TVT draft.

## Numerical correction to the prior explanation
The ~0.37dB prediction error comes from `analytic_threshold.py`'s unfitted
nearest-neighbour Q-function equation with a THP power factor and MMSE-SINR
approximation. It does NOT come from substituting into a Yang closed-form
threshold. The TVT draft uses the actual Q-function proxy and makes no claim
that the previous closed-form expression yielded those numbers.

## Commands (inside the pinned CPU container)
```
python3 experiments/tvt_cpu/benchmark.py --data wcl_results/final.npz \
  --pool cdla_main_pool/pool.npz --out wcl_results/tvt_complexity_v2 --mc-count 24
python3 experiments/tvt_cpu/cheap_baselines.py --data wcl_results/final.npz \
  --results wcl_results/tvt_complexity_v2
```
Local plot/TeX regeneration from `mix_precode`:
```
python3 experiments/tvt_cpu/summarize.py
paper/tvt_short/build.sh
```
