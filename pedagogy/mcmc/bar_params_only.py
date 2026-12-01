"""

Fit the bar angle and pattern speed of one mock stream with emcee.

Use the true values for everything else 

"""

import argparse
import multiprocessing
import os
from pathlib import Path

# Each process evaluates one model; do not start a thread pool in each worker.
for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[variable] = "1"

import agama
import emcee
import h5py
import numpy as np
from scipy.special import logsumexp

import stream_generators


DEFAULT_INPUT = Path(__file__).resolve().with_name("mock_galaxy.h5")
DEFAULT_OUTPUT = Path(__file__).resolve().with_name("bar_params_only_chain.h5")
BANDWIDTH = np.array([1.0, 1.0, 1.0, 10.0, 10.0, 10.0])
LOWER = np.array([-np.pi / 2, -60.0])
UPPER = np.array([0.0, -10.0])
INITIAL_GUESS = np.array([np.deg2rad(-22.0), -36.5])
INITIAL_SPREAD = np.array([np.deg2rad(1.0), 0.5])
SEED = 42
SPRAY_SEED = 123467

_worker_data = None
_fixedparams = None


def available_cpu_count():
    if hasattr(os, "process_cpu_count"):
        return os.process_cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def model(theta, fixedparams, count=2**11):
    progenitor_ic, mass, lookback, bar_properties = theta
    pot_axisymmetric, pot_bar = fixedparams
    angle, pattern_speed = bar_properties
    rotation = np.array([[0.0, angle], [1.0, angle + pattern_speed]])
    rotating_bar = agama.Potential(potential=pot_bar, rotation=rotation)
    potential = agama.Potential(pot_axisymmetric, rotating_bar)
    return stream_generators.spray(
        potential, progenitor_ic, mass, lookback, count=count, seed=SPRAY_SEED
    )


def log_likelihood(data, generated, bandwidth, chunk_size=128):
    """Gaussian-kernel likelihood for (N, 6) data and (M, 6) model."""
    n_model, ndim = generated.shape
    log_norm = (
        np.log(n_model)
        + np.log(bandwidth).sum()
        + 0.5 * ndim * np.log(2 * np.pi)
    )

    total = 0.0
    for start in range(0, len(data), chunk_size):
        delta = (
            data[start:start + chunk_size, None, :]
            - generated[None, :, :]
        ) / bandwidth
        log_kernels = -0.5 * np.sum(delta**2, axis=-1)
        total += np.sum(logsumexp(log_kernels, axis=1) - log_norm)
    return total


def initialize_worker(data, kinematics, mass, lookback, count):
    global _worker_data
    _worker_data = (data, kinematics, mass, lookback, count)


def log_probability(bar_params):
    global _fixedparams
    if np.any(bar_params < LOWER) or np.any(bar_params > UPPER):
        return -np.inf

    if _worker_data is None:
        raise RuntimeError("The sampling worker has not been initialized")
    if _fixedparams is None:
        # Construct Agama potentials once per process; they are not sent through
        # the multiprocessing queue.
        import hunter2024

        _fixedparams = (hunter2024.axissim(), hunter2024.bar())

    data, kinematics, mass, lookback, count = _worker_data
    theta = (kinematics, mass, lookback, bar_params)
    _, generated = model(theta, _fixedparams, count=count)
    return log_likelihood(data, generated, BANDWIDTH)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--stream", default="stream_001")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, available_cpu_count() - 1),
        help="worker processes (default: all available CPUs minus one, minimum 1)",
    )
    parser.add_argument("--walkers", type=int, help="default: max(16, 2 * workers)")
    parser.add_argument("--particles", type=int, default=2**11)
    args = parser.parse_args()
    if args.steps < 1 or args.workers < 1:
        parser.error("--steps and --workers must be positive")
    if args.particles < 4 or args.particles % 2:
        parser.error("--particles must be an even integer of at least 4")
    nwalkers = args.walkers if args.walkers is not None else max(16, 2 * args.workers)
    if nwalkers < max(4, 2 * args.workers):
        parser.error("--walkers must be at least 4 and twice --workers")

    with h5py.File(args.input, "r") as source:
        stream = source["streams"][args.stream]
        data = stream["data"]["phase_space"][:]
        kinematics = stream["truth"]["progenitor_present"][:]
        mass = stream['truth'].attrs['mass_msun'][()]
        lookback = stream['truth'].attrs['lookback_agama_time_units'][()]


    # mass = 1e5
    # mean_speed = np.linalg.norm(data[:, 3:].mean(axis=0))
    # if not np.isfinite(mean_speed) or mean_speed == 0:
    #     raise ValueError("Cannot estimate lookback from a zero or non-finite mean speed")
    # lookback = 50 * np.sum(data[:, :3].std(axis=0)**2) / mean_speed
    if not np.isfinite(lookback) or lookback <= 0:
        raise ValueError("The estimated lookback must be positive and finite")

    rng = np.random.default_rng(SEED)
    initial = INITIAL_GUESS + rng.normal(size=(nwalkers, 2)) * INITIAL_SPREAD
    np.random.seed(SEED)

    # Reserve the output exclusively; never reset an existing chain.
    with h5py.File(args.output, "x") as output:
        output.attrs["input_file"] = str(args.input.resolve())
        output.attrs["stream"] = args.stream
        output.attrs["kinematics"] = kinematics
        output.attrs["mass_msun"] = mass
        output.attrs["lookback_agama_time_units"] = lookback
        output.attrs["bandwidth"] = BANDWIDTH
        output.attrs["prior_lower"] = LOWER
        output.attrs["prior_upper"] = UPPER
        output.attrs["particle_count"] = args.particles
        output.attrs["spray_seed"] = SPRAY_SEED
        output.attrs["sampler_seed"] = SEED

    backend = emcee.backends.HDFBackend(str(args.output))
    backend.reset(nwalkers, 2)
    print(
        f"Sampling {args.stream} with {nwalkers} walkers and {args.workers} workers; "
        f"saving to {args.output}",
        flush=True,
    )
    with multiprocessing.get_context("spawn").Pool(
        args.workers,
        initializer=initialize_worker,
        initargs=(data, kinematics, mass, lookback, args.particles),
    ) as pool:
        sampler = emcee.EnsembleSampler(
            nwalkers, 2, log_probability, pool=pool, backend=backend
        )
        sampler.run_mcmc(initial, args.steps, progress=True)
    print(f"Saved {backend.iteration} steps to {args.output}")


if __name__ == "__main__":
    main()