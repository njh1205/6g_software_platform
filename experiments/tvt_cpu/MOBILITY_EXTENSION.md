# Mobility extension: a targeted test of latency, not a new system (2026-10-08)

## What is already run
`results/temporal_correlation_pilot.json`: Sionna CPU CDL-A trajectories, 4 seeds
× 8 links per speed (32 links), Nt128 (8×16), Nr4 (2×2), fc3.5GHz, 0/30/120/300km/h.
The implementation divides km/h by 3.6 to set Sionna's speed in m/s. Each call
produces 51 time samples at 10kHz (0.1ms spacing). No independent resampling
between adjacent time instants. Same uplink-array convention as the existing pool.

Squared normalized spatial-channel inner product
`|vec(H0)^H vec(Ht)|²/(||H0||² ||Ht||²)`, averaged over 32 links:

|km/h|0.1ms|0.5ms|1ms|3.4ms|
|---:|---:|---:|---:|---:|
|0|1.0000|1.0000|1.0000|1.0000|
|30|0.9992|0.9798|0.9220|0.4351|
|120|0.9870|0.7279|0.3515|0.2883|
|300|0.9220|0.2912|0.3378|0.1332|

This ONLY verifies temporal evolution and motivates an aging test. It does not
establish AI rate improvement or threshold instability. Spectral/threshold
statistics can remain stable even when the channel directions decorrelate.
The 3.4ms column is close to the measured single-CPU front-end+NN latency;
it is not a measured radio hardware latency or deployment deadline.

## Minimum useful final experiment (not yet run)
One two-panel figure: regret versus CSI age at 30 and 120km/h (0km/h sanity;
300km/h optional stress). Age = 0,0.1,0.5,1,2,3.4ms. SNR densely sampled around
18–25dB. Trajectories, not individual time samples, form train/test units and
bootstrap units. Compare fixed cut, log-energy OLS, Q-proxy, NN32, cached or
bounded numerical search. Keep all means, noise samples and user powers paired.

1. Selector aging: hold only the threshold information stale, refresh the
   front end identically across methods. Measure the incremental selection
   loss separate from beamforming mismatch.
2. Full-chain aging: design RF/BD/precoder from H(t0), propagate through
   H(t0+age). Explicitly specify receiver CSI/LLR variance treatment. Do not
   repeat the earlier fixed-noise LLR pathology and interpret it as a physical
   rate collapse. A positive-LLR calibration diagnostic is useful but must
   use independent known payloads, with overhead labelled separately.

## Main questions
- Are thresholds slower-varying than instantaneous channel matrices?
- Does NN32 retain an accuracy advantage over the much faster log-energy rule?
- When should the threshold be refreshed versus RF/BD factors refreshed?
- How much rate is lost under a decision deadline, including shared preprocessing?

TVT targeting is a scope/contribution decision, not an assertion that every TVT
PHY correspondence is required to include a vehicle-speed experiment. The earlier
claim that mobility is mandatory was too strong. Current journal submission/page
rules still need a successful official-source check before submission.
