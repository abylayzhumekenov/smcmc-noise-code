# smcmc-noise-code

Code for the numerical experiments in *Sequential Markov Chain Monte Carlo for
Filtering of State-Space Models with Low or Degenerate Observation Noise*.

Julia implementation of manifold MCMC kernels, sequential and joint MCMC
samplers, Kalman and particle filter baselines, and the numerical experiments
under `src/`.

## Requirements

- Julia, with the environment pinned by `Project.toml` and `Manifest.toml`:

  ```bash
  julia --project=. -e 'using Pkg; Pkg.instantiate()'
  ```

- Python 3.11 only for the optional JHMC reference scripts (`requirements.txt`).

## Running experiments

Each `src/exN/` directory has its own `config.toml`, README, and scripts; see
those files for the exact scripts and parameters. A typical experiment
generates data, runs one or more samplers or baselines, then produces
diagnostics, figures, and tables. ex0 is sweep-only (`sweep_delta.jl` →
`plot_sweep_delta.jl`).

Generated outputs (`data/`, `figs/`, `tabs/` under `src/exN/`) are ignored by
git. Julia scripts accept `--section.key value` CLI overrides (see
`src/utils/cli_utils.jl`).

## Tests

```bash
julia --project=. src/test/runtests.jl
```
