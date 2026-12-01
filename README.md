# Bar Dynamics: a pedagogical primer

How does the galactic bar effect stellar streams
1. Consider globular cluster streams
2. Full 3D motion
  - Not restricted to planar orbits
  - Not restricted to nearly circular orbits 
3. Can we infer bar properties from streams? 
4. Which streams?

## First Experiment: Palomar 5 Bar-Speed Sweep

The initial experiment uses four folders:

- `parameters/`: Pal 5 phase-space data, plus the physical model files under `components/` (Milky Way axisymmetric background, bar, cluster) and the per-experiment sweep settings under `experiments/`.
- `experiments/`: Agama simulation drivers.
- `simulations/`: one merged HDF5 file per experiment, with one group per run.
- `analysis/` and `plots/`: analysis scripts and quick-look figures.

Run the 71 clockwise bar speeds from 25 to 60 km/s/kpc, plus the matched axisymmetric control, with:

```bash
python experiments/bar_pattern_speed_sweep.py parameters/experiments/pal5_bar_pattern_speed.toml
```

The experiment `.toml` stores positive pattern-speed magnitudes; clockwise Agama pattern speeds are signed negative. The control retains the azimuthally averaged (`m=0`) contribution of the same Ferrers bar while keeping the disk and halo unchanged and static.

Each run is first written to its own temporary HDF5 file (independent, so future runs can be parallelized safely), then all runs are merged into a single packaged HDF5 file under `simulations/`, and the temp files are deleted. The merged file stores shared metadata (config, initial conditions, units, software versions) at the top level, plus one group per run under `runs/<run_key>` containing that run's progenitor orbit (`progenitor_orbit_phase_space`) and final stream (`stream_phase_space`).

Create the quick-look overlay and the per-speed figures with:

```bash
python analysis/quicklook.py
python analysis/pattern_speed_sweep.py
```

## Mock streams for MCMC

Generate six noise-free streams in the same rotating Hunter Milky Way potential:

```bash
python pedagogy/mcmc/create_fake_data.py
```

The default output is `pedagogy/mcmc/mock_galaxy.h5`; pass a different output
path as an optional argument. Existing files are not overwritten. The HDF5
file stores the shared model truth and source snapshots, plus each stream's
phase space, present-day progenitor, and spray settings. The illustrative
progenitors are not observed systems; these are not mock observations with
measurement noise or a survey selection function. HDF5 files are gitignored.

Fit the bar angle and pattern speed for the first mock stream:

```bash
python pedagogy/mcmc/bar_params_only.py
```

The sampler uses one fewer worker than the CPU count (at least one), with
enough walkers to keep those workers occupied. It saves the chain and run
settings to `pedagogy/mcmc/bar_params_only_chain.h5` and refuses to overwrite
an existing file. For a smaller trial, pass e.g.
`--workers 2 --steps 10 --output trial.h5`; `--stream`, `--walkers`, and `--particles` are also
available. The initial prior covers negative angles and pattern speeds, as in
the mock's rotation convention.

As in the notebook, the progenitor phase-space coordinates are fixed at their
mock truth, but the mass is fixed at `1e5` solar masses and the lookback time
uses the notebook's heuristic rather than the mock's true values. These
approximations and the fixed kernel bandwidth can bias the inferred bar
parameters. The default 100 steps are a demonstration, not a convergence test.