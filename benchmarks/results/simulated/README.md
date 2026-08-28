# SIMULATED / REFERENCE ONLY

This folder is a **marker/landing area** for simulated benchmark artifacts.

The existing simulated runs currently live alongside the real-run area as
`benchmarks/results/sim_*` directories (each already tagged `"simulated": true`)
and were intentionally left in place to avoid rewriting historical artifacts.

**Nothing here is a real measurement.** Simulated results are calibrated
approximations produced by `benchmarks/run_simulated.py` for pipeline testing
and reference. They must never be presented as measured performance.

Real, measured results (once produced on a CUDA GPU) are written by
`benchmarks/load_test.py` into `benchmarks/results/real_*` with
`"simulated": false`. See `../README.md` and `docs/BENCHMARKING.md`.
