"""
Hunter et al. (2024) Milky Way potential components for Agama.

Reproduces the relevant construction from Agama's:
- py/example_mw_potential_hunter24.py
- py/example_mw_bar_potential.py

All potential grids are solved automatically when this module is imported.
The public functions return independent components that can be combined with
``agama.Potential(...)`` as needed.

Units: 1 kpc, 1 Msun, 1 km/s.

Reference:
Sormani et al. 2022, MNRAS Letters 514, L5
Hunter et al. 2024, A&A 642, 216
"""

import numpy
import scipy.special
import agama


agama.setUnits(length=1, mass=1, velocity=1)
numpy.seterr(all="ignore")

OMEGA_BAR = -37.5
OMEGA_SPIRAL = -22.5
BAR_ANGLE = -0.44


def _makeXBar(**params):
    densityNorm = params["densityNorm"]
    x0 = params["x0"]
    y0 = params["y0"]
    z0 = params["z0"]
    xc = params["xc"]
    yc = params["yc"]
    c = params["c"]
    alpha = params["alpha"]
    cpar = params["cpar"]
    cperp = params["cperp"]
    m = params["m"]
    n = params["n"]
    outerCutoffRadius = params["outerCutoffRadius"]

    def density(pos):
        r = numpy.sum(pos**2, axis=1) ** 0.5
        a = (
            (
                (abs(pos[:, 0]) / x0) ** cperp
                + (abs(pos[:, 1]) / y0) ** cperp
            ) ** (cpar / cperp)
            + (abs(pos[:, 2]) / z0) ** cpar
        ) ** (1 / cpar)
        ap = (
            ((pos[:, 0] + c * pos[:, 2]) / xc) ** 2
            + (pos[:, 1] / yc) ** 2
        ) ** 0.5
        am = (
            ((pos[:, 0] - c * pos[:, 2]) / xc) ** 2
            + (pos[:, 1] / yc) ** 2
        ) ** 0.5
        return (
            densityNorm
            / numpy.cosh(a**m)
            * numpy.exp(-(r / outerCutoffRadius) ** 2)
            * (1 + alpha * (numpy.exp(-(ap**n)) + numpy.exp(-(am**n))))
        )

    return density


def _makeLongBar(**params):
    densityNorm = params["densityNorm"]
    x0 = params["x0"]
    y0 = params["y0"]
    cpar = params["cpar"]
    cperp = params["cperp"]
    scaleHeight = params["scaleHeight"]
    innerCutoffRadius = params["innerCutoffRadius"]
    outerCutoffRadius = params["outerCutoffRadius"]
    innerCutoffStrength = params["innerCutoffStrength"]
    outerCutoffStrength = params["outerCutoffStrength"]

    def density(pos):
        R = (pos[:, 0] ** 2 + pos[:, 1] ** 2) ** 0.5
        a = (
            (abs(pos[:, 0]) / x0) ** cperp
            + (abs(pos[:, 1]) / y0) ** cperp
        ) ** (1 / cperp)
        return (
            densityNorm
            / numpy.cosh(pos[:, 2] / scaleHeight) ** 2
            * numpy.exp(
                -a**cpar
                - (R / outerCutoffRadius) ** outerCutoffStrength
                - (innerCutoffRadius / R) ** innerCutoffStrength
            )
        )

    return density


def makeBarDensity():
    """Create the three-component Sormani/Portail analytic bar density."""
    params = numpy.array(
        [
            3.16273226e9, 4.90209137e-1, 3.92017253e-1, 2.29482096e-1,
            1.99110223, 2.23179266, 8.73227940e-1, 4.36983774,
            6.25670015e-1, 1.34152138, 1.94025114, 7.50504078e-1,
            4.68875471e-1,
            4.95381575e8, 5.36363324, 9.58522229e-1, 6.10542494e-1,
            9.69645220e-1, 3.05125124, 3.19043585, 5.58255674e-1,
            1.67310332e1, 3.19575493,
            1.74304936e13, 4.77961423e-1, 2.66853061e-1, 2.51516920e-1,
            1.87882599, 9.80136710e-1, 2.20415408, 7.60708626,
            -2.72907665e1, 1.62966434,
        ]
    )

    densityXBar = _makeXBar(
        densityNorm=params[0],
        x0=params[1],
        y0=params[2],
        z0=params[3],
        cpar=params[4],
        cperp=params[5],
        m=params[6],
        outerCutoffRadius=params[7],
        alpha=params[8],
        c=params[9],
        n=params[10],
        xc=params[11],
        yc=params[12],
    )
    densityLongBar1 = _makeLongBar(
        densityNorm=params[13],
        x0=params[14],
        y0=params[15],
        scaleHeight=params[16],
        cperp=params[17],
        cpar=params[18],
        outerCutoffRadius=params[19],
        innerCutoffRadius=params[20],
        outerCutoffStrength=params[21],
        innerCutoffStrength=params[22],
    )
    densityLongBar2 = _makeLongBar(
        densityNorm=params[23],
        x0=params[24],
        y0=params[25],
        scaleHeight=params[26],
        cperp=params[27],
        cpar=params[28],
        outerCutoffRadius=params[29],
        innerCutoffRadius=params[30],
        outerCutoffStrength=params[31],
        innerCutoffStrength=params[32],
    )
    return agama.Density(
        lambda pos: densityXBar(pos) + densityLongBar1(pos) + densityLongBar2(pos),
        symmetry="t",
    )


def _make_potentials():
    params_BH = dict(type="Plummer", mass=4.1e6, scaleRadius=1e-3)
    params_NSC = dict(
        type="Spheroid",
        mass=6.1e7,
        gamma=0.71,
        beta=4,
        alpha=1,
        axisRatioZ=0.73,
        scaleRadius=0.0059,
        outerCutoffRadius=0.1,
    )
    params_NSD = [
        dict(
            type="Spheroid",
            densityNorm=2.00583e12,
            gamma=0,
            beta=0,
            alpha=1,
            axisRatioZ=0.37,
            outerCutoffRadius=0.00506,
            cutoffStrength=0.72,
        ),
        dict(
            type="Spheroid",
            densityNorm=1.53e12,
            gamma=0,
            beta=0,
            alpha=1,
            axisRatioZ=0.37,
            outerCutoffRadius=0.0246,
            cutoffStrength=0.79,
        ),
    ]
    params_disk = [
        dict(
            type="Disk",
            surfaceDensity=1.332e9,
            scaleRadius=2.0,
            scaleHeight=0.3,
            innerCutoffRadius=2.7,
            sersicIndex=1,
        ),
        dict(
            type="Disk",
            surfaceDensity=8.97e8,
            scaleRadius=2.8,
            scaleHeight=0.9,
            innerCutoffRadius=2.7,
            sersicIndex=1,
        ),
    ]
    params_gas = [
        dict(
            type="Disk",
            surfaceDensity=5.81e7,
            scaleRadius=7,
            scaleHeight=-0.085,
            innerCutoffRadius=4,
            sersicIndex=1,
        ),
        dict(
            type="Disk",
            surfaceDensity=2.68e9,
            scaleRadius=1.5,
            scaleHeight=-0.045,
            innerCutoffRadius=12,
            sersicIndex=1,
        ),
    ]
    params_dark = dict(
        type="Spheroid",
        densityNorm=2.774e11,
        gamma=0,
        beta=0,
        alpha=1,
        outerCutoffRadius=8.682e-6,
        cutoffStrength=0.1704,
    )

    dens_bar = makeBarDensity()
    pot_multipole = agama.Potential(
        type="Multipole",
        density=agama.Density(params_dark, params_BH, params_NSC, *params_NSD),
        lmax=12,
        gridSizeR=36,
        rmin=1e-4,
        rmax=1000,
    )
    baryonic_params = dict(
        type="CylSpline",
        density=agama.Density(dens_bar, *(params_disk + params_gas)),
        gridSizeR=30,
        gridSizeZ=32,
        Rmin=0.1,
        Rmax=200,
        zmin=0.05,
        zmax=200,
    )
    disk_params = dict(
        type="CylSpline",
        density=agama.Density(*(params_disk + params_gas)),
        gridSizeR=30,
        gridSizeZ=32,
        Rmin=0.1,
        Rmax=200,
        zmin=0.05,
        zmax=200,
    )
    bar_params = dict(
        type="CylSpline",
        density=dens_bar,
        gridSizeR=30,
        gridSizeZ=32,
        Rmin=0.1,
        Rmax=200,
        zmin=0.05,
        zmax=200,
    )
    pot_disk_axisymmetric = agama.Potential(mmax=0, **disk_params)
    pot_bar = agama.Potential(mmax=8, **bar_params)
    pot_bar_axisymmetric = agama.Potential(mmax=0, **bar_params)
    pot_cyl_full = agama.Potential(mmax=8, **baryonic_params)

    density_disk = agama.Density(*params_disk)
    arm_count = 2
    pitch = 12.5 * numpy.pi / 180
    reference_radius = 9.64
    width = 5.0
    phase1 = 139.5 * numpy.pi / 180
    phase2 = 69.75 * numpy.pi / 180

    def spiral_density(pos):
        R = (pos[:, 0] ** 2 + pos[:, 1] ** 2) ** 0.5
        phi = numpy.arctan2(pos[:, 1], pos[:, 0])
        F = (arm_count / numpy.tan(pitch)) * numpy.log(
            numpy.maximum(R, 1e-12) / reference_radius
        )
        S = (
            -2 * scipy.special.i0e(-(R / width) ** 2)
            + numpy.exp(
                -(R / width) ** 2
                * (1 - numpy.cos(arm_count * (phi + phase1) - F))
            )
            + numpy.exp(
                -(R / width) ** 2
                * (1 - numpy.cos(arm_count * (phi + phase2) - F))
            )
        )
        amp = numpy.minimum(0.36 * (R / 8.179) ** 2, 1.5)
        return amp * S * density_disk.density(pos)

    pot_spiral = agama.Potential(
        type="CylSpline",
        density=spiral_density,
        Rmin=0.2,
        Rmax=40,
        gridSizeR=80,
        zmin=0.1,
        zmax=10,
        gridSizeZ=20,
        mmax=8,
        symmetry="b",
    )

    pot_axisymmetric = agama.Potential(pot_multipole, pot_disk_axisymmetric)
    pot_axisymmetric_adjusted = agama.Potential(
        pot_multipole, pot_disk_axisymmetric, pot_bar_axisymmetric
    )
    pot_full = agama.Potential(pot_multipole, pot_cyl_full)
    return pot_axisymmetric, pot_bar, pot_spiral, pot_axisymmetric_adjusted, pot_full


_pot_axisymmetric, _pot_bar, _pot_spiral, _pot_axisymmetric_adjusted, _pot_full = (
    _make_potentials()
)


def axissim():
    """Return the axisymmetric spherical/central + disk/gas potential, with no bar."""
    return _pot_axisymmetric


def bar():
    """Return the triaxial analytic bar component only."""
    return _pot_bar


def spiralarms():
    """Return the separate bisymmetric spiral-arm component."""
    return _pot_spiral


def axissim_adjusted():
    """Return the axisymmetric disk/halo potential plus the bar's m=0 average."""
    return _pot_axisymmetric_adjusted


def full():
    """Return the full non-spiral Hunter+2024 potential."""
    return _pot_full


