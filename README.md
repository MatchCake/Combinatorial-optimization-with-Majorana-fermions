# Combinatorial optimization with Majorana fermions

[![arXiv](https://img.shields.io/badge/arXiv-2612.04502-b31b1b.svg)](https://arxiv.org/abs/2612.04502)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Code accompanying the paper

> Jérémie Gince, Muhammad Zubair, Ahsan Javed Awan, and Stefanos Kourtis,
> *Combinatorial optimization with Majorana fermions*,
> [arXiv:2612.04502](https://arxiv.org/abs/2612.04502) (2026).

## Abstract

We present two families of approximate optimization algorithms based on the dynamics of Majorana fermions and benchmark them on the maximum cut (MaxCut) problem at large scales. The first family, called Majorana QAOA (γQAOA), expresses the state prepared by the quantum approximate optimization algorithm (QAOA) as a superposition of fermionic Gaussian states. We turn γQAOA into a polynomial-time heuristic by bounding the number of Gaussian branches in the superposition in different ways. The second family, called Majorana mean field (γMF), optimizes the parameters of a single fermionic Gaussian state directly, thus running in polynomial time for any graph. We benchmark γQAOA and γMF against QAOA and the Goemans-Williamson (GW) algorithm, with the same hyperplane rounding for all four methods, and against the ADAPT-Clifford heuristic, on random weighted graphs over the full range of edge densities. Both γQAOA and γMF solve instances beyond the reach of classically simulated QAOA, with γMF scaling to graphs with 10⁵ vertices. At small scales, we observe negligible performance differences between QAOA and γQAOA. At larger scales, γMF outperforms GW on dense graphs, but local-search post-processing favors GW, while GW is always better on sparse graphs. Our results highlight the utility of γQAOA as a classical surrogate for QAOA, simulable up to the onset of MegaQuOp scales, and the competitiveness of γMF as a standalone solver for combinatorial optimization well beyond them.

## Repository structure

This repository holds the code that generates the data of the paper. It is built on
[MatchCake](https://github.com/MatchCake/MatchCake).

| Path | Content |
|------|---------|
| [`config.yaml`](config.yaml) | The experiments of the paper, with their sizes, seeds and settings. |
| [`majorana_optimization`](majorana_optimization) | The methods and the experiments. |
| [`tests`](tests) | The unit tests. |
| [`Dockerfile`](Dockerfile) | The image that runs `config.yaml`. |

The five experiments all solve the maximum cut (MaxCut) problem, and each job writes one result file.

| Experiment | What it computes |
|---|---|
| `chord_sweep` | γQAOA against QAOA on cycles with a controlled number of chords |
| `sampling_vs_rounding` | Hyperplane rounding against sampling of the state |
| `maxcut_gamma_qaoa` | QAOA, γQAOA, γMF and Goemans-Williamson (GW) up to 100 vertices |
| `maxcut_gamma_mf` | γMF, ADAPT-Clifford and GW up to 100,000 vertices |
| `gamma_mf_filling_sweep` | γMF as a function of the number of fermions |

The methods are named as in the paper: `QAOA`, `gammaQAOA-truncation`, `gammaQAOA-fSWAP`, `gammaMF`, `GW` and
`ADAPT-Clifford`.

## Input

`config.yaml` lists the experiments, with the sizes, seeds and settings of the paper. Edit it, or pass another file,
to run something smaller.

## Run

```bash
docker build -t majorana-optimization .
docker run --rm -v "$PWD/results:/app/results" majorana-optimization
```

This runs every job of `config.yaml` that has no result yet, one after the other. Options:

```bash
docker run --rm -v "$PWD/results:/app/results" majorana-optimization \
    --config config.yaml --output results --experiment maxcut_gamma_mf
docker run --rm -v "$PWD/results:/app/results" majorana-optimization --job <hash>
docker run --rm majorana-optimization --list
docker run --rm -v "$PWD/results:/app/results" -v "$PWD/my_config.yaml:/app/my_config.yaml:ro" \
    majorana-optimization --config my_config.yaml
```

`--list` prints the hash, the experiment and the parameters of every selected job and runs nothing. `config.yaml` is
copied into the image, so another config has to be mounted, as in the last command. A job that fails is reported and
the next one runs; the exit code is 1 if any job failed.

Without Docker: `uv sync`, then `uv run majorana-optimization --config config.yaml --output results`.

**The default config is the full paper.** It holds 4950 jobs. The largest ones (γQAOA at rank 1024, and every method
at 100,000 vertices) each need days of compute and hundreds of gigabytes of memory. A single `docker run` will not finish them on one machine. Each job is independent,
apart from the `chord_sweep` jobs that reuse the QAOA angles of an earlier `chord_sweep` job in the same output folder,
so the jobs can be split over machines with `--experiment` and `--job`. How to split them depends on your setup and is
left to you.

The image runs on CPUs. The large γQAOA, γMF and GW runs of the paper used a GPU: install a CUDA build of
PyTorch and set `MAJORANA_TORCH_DEVICE=cuda` to do the same. On a GPU, `MAJORANA_OFFLOAD_SAVED_TENSORS=1` keeps the
tensors saved for the gradient of γQAOA on the host, which the largest γQAOA jobs need to fit in memory.

## Output

Each job writes `results/<hash>/result.json` with:

- `experiment`: the experiment name;
- `hash`: the job identifier, computed from the experiment name and the parameters;
- `params`: the parameters of the job;
- `wall_time`: the run time in seconds;
- `result`: the rows of the job (`rows`, or `solutions` for `maxcut_gamma_mf`), one per method, with the energy, the cut
  and the settings that produced them.

A job with a `state.finished` file beside its result is skipped on the next run.

## Tests

```bash
uv sync --group dev
uv run pytest
```

## Citation

If you use this code, please cite:

```bibtex
@misc{gince2026combinatorial,
  title         = {Combinatorial optimization with Majorana fermions},
  author        = {Gince, J{\'e}r{\'e}mie and Zubair, Muhammad and Awan, Ahsan Javed and Kourtis, Stefanos},
  year          = {2026},
  eprint        = {2612.04502},
  archivePrefix = {arXiv},
  primaryClass  = {cond-mat.str-el},
  doi           = {10.48550/arXiv.2612.04502},
  url           = {https://arxiv.org/abs/2612.04502},
}
```

## License

This project is licensed under the Apache License 2.0; see [`LICENSE`](LICENSE).
