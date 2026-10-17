# WCL CPU study — 2026-10-08

## Scope and exclusions
Fixed shared phase-extraction RF and full receive-space BD; SVD parallel,
GMD/UCD data-domain THP. Preserve the project's UCD approximation. No RF
optimality claim, no unconditional finite-SNR ordering, no use of old CSVs as
new evidence. The letter does not require Soft-AO or a new RF architecture.

## New channel source
Pinned Sionna 1.1.0/TensorFlow 2.15.1 on CPU, independent CDL-A snapshots.
Nt=128, Nr=4, K=8, Nrf=32, d=4, fc=3.5 GHz, delay spread=30 ns,
zero velocity, one zero-frequency bin, per-link normalization. The separate
TF generator matches the existing adapter's **uplink large-UT/small-BS
array convention**, not its RNG bitstream and not a physically calibrated
vehicular deployment. This limitation is disclosed. Do not silently replace
this with a new angular/array distribution mid-comparison.

1000 joint channel groups, disjoint train/validation/test split 600/200/200;
2048 additional independent single-link prior samples for covariance.
64-QAM with gray_standard labeling, all channels stored and hashed.

## Evaluation
SNR 5:2.5:35 dB. Shared paired symbols/noise across methods and SNRs. Estimated
channels ONLY for RF/BD/digital/receiver design, true channels for propagation.
Modes: perfect CSI, fixed pilot SNR=20 dB, pilot SNR=data SNR.
Pilot length=Nt, identity pilots, unit energy per slot. The pilot stage is
an idealized full-channel acquisition assumption, not an implementation of
training through the fixed low-rank RF precoder. Covariance uses prior pool
only; Gaussian posterior is a moment-matched approximation to CDL-A.
Training/calibration uses separate payload samples from final test evaluation.
Report gross payload bit-metric rate; no unsubstantiated net SE claim.

First run a small end-to-end smoke test and validate optimized demapping against
unmodified reference functions. Pilot study uses 256 samples x 2 repeats,
with test convergence repeats at larger MC counts and independent seeds.
Nominal matrix power equal per user. THP actual waveform power independently
measured; an independent calibration set provides waveform-normalized test
curves. Do not present nominal-only small gains as strict equal-power gains.

## Learning and uncertainty
Choose a best-cut threshold by minimizing sample-averaged grid regret on the
training curve, rather than the first noisy crossing. Fixed threshold is fitted
on training only. Compare pointwise oracle, best per-channel single cut,
fixed cut, threshold predictor, and SNR-conditioned gap predictor. Validation
chooses hyperparameters; test channels never train/early-stop/select them.
Mask saturation ties in accuracy. Confidence intervals resample independent
joint channel groups, not streams. Oracle is a noisy empirical upper envelope,
not true capacity. Include independent-MC oracle-selection bias check.

## Deliverables
Immutable pool/config/code hashes; per-channel results and aggregate; plots;
source letter and compiled PDF if TeX available. Negative or negligible
incremental benefit over a fixed threshold must be reported, not hidden.
