import agama
import numpy as np


def spray(potential, progenitor_ic, mass, lookback_INTEGRATION_UNITS, count, seed):
    if count < 4 or count % 2:
        raise ValueError("particle count must be an even integer of at least 4")
    release_count = count // 2
    release_times, orbit = agama.orbit(
        potential=potential,
        ic=progenitor_ic,
        time=-lookback_INTEGRATION_UNITS,
        trajsize=release_count + 1,
        dtype="float64",
    )
    release_times = release_times[1:][::-1]
    orbit = orbit[1:][::-1]

    x, y, z, vx, vy, vz = orbit.T
    radius_sq = x * x + y * y + z * z
    angular_momentum = np.cross(orbit[:, :3], orbit[:, 3:])
    angular_frequency = np.linalg.norm(angular_momentum, axis=1) / radius_sq
    # derivatives = potential.eval(orbit[:, :3], der=True)
    derivatives = potential.eval(orbit[:, :3],der=True,t=release_times,)

    radial_second_derivative = -( 
        x*x * derivatives[:, 0] + y*y * derivatives[:, 1] + z*z * derivatives[:, 2]
        + 2*x*y * derivatives[:, 3] + 2*y*z * derivatives[:, 4] + 2*z*x * derivatives[:, 5]
    ) / radius_sq

    tidal_term = angular_frequency**2 - radial_second_derivative

    if np.any(tidal_term <= 0):
        raise ValueError("Could not calculate a real Jacobi radius along this orbit")

    jacobi_radius = (agama.G * mass / tidal_term) ** (1.0 / 3.0)
    release_speed = angular_frequency * jacobi_radius

    # Local radial/tangential/normal frames and warm offsets at both Lagrange points.
    radial = orbit[:, :3] / np.linalg.norm(orbit[:, :3], axis=1)[:, None]
    normal = angular_momentum / np.linalg.norm(angular_momentum, axis=1)[:, None]
    tangential = np.cross(normal, radial)
    frame = np.repeat(np.stack((radial, tangential, normal), axis=1), 2, axis=0)
    signed_radius = np.repeat(jacobi_radius, 2) * np.tile([1.0, -1.0], release_count)
    signed_speed = np.repeat(release_speed, 2) * np.tile([1.0, -1.0], release_count)

    rng = np.random.default_rng(seed)
    radial_offset = (rng.normal(size=count) * 0.5 + 2.0) * signed_radius
    vertical_offset = rng.normal(size=count) * 0.5 * signed_radius
    tangential_speed = (rng.normal(size=count) * 0.5 + 0.3) * signed_speed * (radial_offset / signed_radius)
    vertical_speed = rng.normal(size=count) * 0.5 * signed_speed
    position_offset = np.column_stack((radial_offset, np.zeros(count), vertical_offset))
    velocity_offset = np.column_stack((np.zeros(count), tangential_speed, vertical_speed))
    initial = np.repeat(orbit, 2, axis=0)
    initial[:, :3] += np.einsum("ni,nij->nj", position_offset, frame)
    initial[:, 3:] += np.einsum("ni,nij->nj", velocity_offset, frame)

    seed_times = np.repeat(release_times, 2)
    stream = agama.orbit(
		potential   =   potential,
		ic          =   initial,
		timestart   =   seed_times,
		time        =   -seed_times,
		trajsize    =   1,
		separateTime=   True,
		dtype       =   "float64",
	)[1].reshape(count, 6)
    return orbit, stream