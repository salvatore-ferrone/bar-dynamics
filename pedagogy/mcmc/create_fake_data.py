"""Generate six noise-free mock streams in the rotating Hunter Milky Way model.

Usage: python pedagogy/mcmc/create_fake_data.py [output.h5]

The output is created exclusively: an existing file is never overwritten.
Phase-space coordinates are Galactocentric Cartesian positions in kpc and
velocities in km/s. The progenitor states are illustrative, not measurements.
"""

import argparse
from pathlib import Path
import sys

import agama
import astropy
from astropy import units as u
import h5py
import numpy as np
import scipy

import hunter2024
import stream_generators


DEFAULT_OUTPUT = Path(__file__).resolve().with_name("mock_galaxy.h5")
COLUMNS = "x, y, z, vx, vy, vz"
PHASE_SPACE_UNITS = "kpc, kpc, kpc, km/s, km/s, km/s"

# Present-day Galactocentric Cartesian states, mass [Msun], lookback [Gyr], seed.
STREAMS = (
    ("stream_001", [4, 1, 0, 0, 150, 0], 8e4, 0.5, 1237),
    ("stream_002", [6, 0, 0.8, 0, 175, 45], 1.5e5, 1.0, 1238),
    ("stream_003", [8, 1, 1, -30, 180, 60], 2.5e5, 1.5, 1239),
    ("stream_004", [10, -2, 2, 35, 160, -45], 4e5, 2.0, 1240),
    ("stream_005", [12, 3, -1.5, -25, 170, 35], 6e5, 3.0, 1241),
    ("stream_006", [15, -3, 3, 20, 145, -55], 9e5, 4.0, 1242),
)
PARTICLE_COUNT = 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")

    angle = hunter2024.BAR_ANGLE
    omega = hunter2024.OMEGA_BAR
    rotation = np.array([[0.0, angle], [1.0, angle + omega]])
    rotating_bar = agama.Potential(potential=hunter2024.bar(), rotation=rotation)
    potential = agama.Potential(hunter2024.axissim(), rotating_bar)

    results = []
    for name, state, mass, lookback_gyr, seed in STREAMS:
        print(f"Generating {name} ({lookback_gyr:g} Gyr)...", flush=True)
        progenitor = np.asarray(state, dtype=float)
        lookback = (lookback_gyr * u.Gyr).to_value(u.kpc / (u.km / u.s))
        orbit, stream = stream_generators.spray(
            potential, progenitor, mass, lookback, PARTICLE_COUNT, seed
        )
        if not np.all(np.isfinite(orbit)) or not np.all(np.isfinite(stream)):
            raise ValueError(f"{name} produced non-finite phase-space values")
        results.append((name, progenitor, mass, lookback_gyr, lookback, seed, orbit, stream))

    with h5py.File(args.output, "x") as output:
        output.attrs["schema_version"] = "1.0"
        output.attrs["description"] = "Noise-free mock streams in a shared rotating Hunter potential"
        output.attrs["phase_space_columns"] = COLUMNS
        output.attrs["phase_space_units"] = PHASE_SPACE_UNITS
        output.attrs["coordinate_frame"] = (
            "Galactocentric Cartesian, right-handed; bar rotation about +z"
        )
        output.attrs["time_convention"] = "present = 0; past < 0"
        output.attrs["agama_units"] = "length=1 kpc, mass=1 Msun, velocity=1 km/s"

        model = output.create_group("model_truth")
        model.attrs["description"] = "hunter2024.axissim() + rotating hunter2024.bar()"
        model.attrs["bar_pattern_speed_km_s_kpc"] = omega
        model.attrs["bar_angle_now_rad"] = angle
        model.attrs["tidal_derivatives"] = "full rotating potential at each release time"
        rotation_dataset = model.create_dataset("rotation_angle", data=rotation)
        rotation_dataset.attrs["columns"] = "time [kpc/(km/s)], angle [rad]"
        rotation_dataset.attrs["interpolation"] = "Agama rotation modifier; linear for two points"

        provenance = output.create_group("provenance")
        provenance.attrs["python_version"] = sys.version
        provenance.attrs["agama_version"] = getattr(agama, "__version__", "unknown")
        provenance.attrs["numpy_version"] = np.__version__
        provenance.attrs["scipy_version"] = scipy.__version__
        provenance.attrs["astropy_version"] = astropy.__version__
        provenance.attrs["h5py_version"] = h5py.__version__
        sources = provenance.create_group("source_files")
        for path in (Path(__file__), Path(hunter2024.__file__), Path(stream_generators.__file__)):
            sources.create_dataset(
                path.name,
                data=path.read_text(encoding="utf-8"),
                dtype=h5py.string_dtype(encoding="utf-8"),
            )

        streams = output.create_group("streams")
        for name, progenitor, mass, lookback_gyr, lookback, seed, orbit, stream in results:
            group = streams.create_group(name)
            data = group.create_group("data")
            data.create_dataset("phase_space", data=stream, compression="gzip")
            truth = group.create_group("truth")
            truth.create_dataset("progenitor_present", data=progenitor)
            truth.create_dataset("progenitor_orbit", data=orbit, compression="gzip")
            truth.attrs["mass_msun"] = mass
            truth.attrs["lookback_gyr"] = lookback_gyr
            truth.attrs["lookback_agama_time_units"] = lookback
            truth.attrs["particle_count"] = PARTICLE_COUNT
            truth.attrs["spray_seed"] = seed

    print(f"Saved {len(results)} streams to {args.output.resolve()}")


if __name__ == "__main__":
    main()
