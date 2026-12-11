"""
Orbits near L4 in the planar logarithmic bar, iterated over the two
dimensionless numbers (q, Omega*Rc/v0). Functions mirror the cells of trojan_stars.ipynb.
"""
import sys
from pathlib import Path

import agama
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import barframe  # noqa: E402

agama.setUnits(length=1, velocity=1, mass=1)

FIGSIZE = (10, 6)
V0 = 1.0
OMEGA = 1.0


def make_potential(q, ratio, v0=V0, omega=OMEGA):
    """Log potential with ratio = Omega*Rc/v0 (so Rc = ratio*v0/omega)."""
    scale_radius = ratio * v0 / omega
    return agama.Potential(type="Logarithmic", v0=v0, scaleRadius=scale_radius,
                           axisRatioY=q, axisRatioZ=q)


def make_title(q, ratio):
    return r"(q,$\frac{{\Omega R_c}}{{v_0}}$) = ({:.4f}, {:.4f})".format(q, ratio)


def effective_potential_grid(pot, omega, gridfactor=1.5, npoints=1000,
                             n_contours=10, n_extra_contours=4):
    """Effective potential on the x-y plane and contour levels (incl. between L1 and L4)."""
    xL1 = barframe.xL1(pot, omega)
    yL4 = barframe.yL4(pot, omega)
    EL1 = barframe.pot_eff(pot, omega, np.array([xL1, 0, 0]))
    EL4 = barframe.pot_eff(pot, omega, np.array([0, yL4, 0]))
    extra_contours = np.linspace(EL1, EL4, n_extra_contours)
    xs = np.linspace(-gridfactor * xL1, gridfactor * xL1, npoints)
    XS, YS = np.meshgrid(xs, xs)
    pos = np.column_stack((XS.flatten(), YS.flatten(), 0 * XS.flatten()))
    phi_eff = barframe.pot_eff(pot, omega, pos).reshape(XS.shape)
    contours = np.linspace(phi_eff.min(), phi_eff.max(), n_contours)
    contours = np.sort(np.concatenate((contours, extra_contours)))
    return dict(xL1=xL1, yL4=yL4, XS=XS, YS=YS, phi_eff=phi_eff,
                contours=contours, gridfactor=gridfactor)


def integrate_orbit(pot, yL4, v0=V0, omega=OMEGA, dy=0.05, time=100 * np.pi, trajsize=int(5e3)):
    """Orbit started near L4. Positions are in the bar frame (agama Omega convention)."""
    ic = np.array([0, yL4 + dy, 0, v0, 0, 0])
    timestamps, orbit = agama.orbit(ic=ic, potential=pot, Omega=-omega,
                                    time=time, trajsize=trajsize)
    return timestamps, orbit


def to_inertial(timestamps, orbit, omega=OMEGA):
    rotation = [0, 0], [1, -omega]
    out = barframe.bar_frame_to_inertial(timestamps[None, :], orbit[None, :, :], rotation)
    return out[0]


def plot_orbit(grid, orbit, inertial_orbit, title, figsize=FIGSIZE):
    """Bar frame with contours (top left), bar frame zoom (bottom left), inertial frame (right)."""
    xL1, gf = grid["xL1"], grid["gridfactor"]
    fig = plt.figure(figsize=figsize)
    gs = mpl.gridspec.GridSpec(nrows=2, ncols=2, figure=fig)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])]
    axes[0].set(xlim=[-gf * xL1, gf * xL1], ylim=[-gf * xL1, gf * xL1],
                aspect="equal", title="Bar Frame", ylabel=r"y [$R_c$]")
    axes[0].contour(grid["XS"], grid["YS"], grid["phi_eff"], levels=grid["contours"],
                    colors="k", linestyles="-")
    axes[0].plot(orbit[:, 0], orbit[:, 1])
    axes[1].plot(orbit[:, 0], orbit[:, 1])
    axes[1].set(aspect="equal", title=title, xlabel=r"x [$R_c$]", ylabel=r"y [$R_c$]")
    axes[2].plot(inertial_orbit[:, 0], inertial_orbit[:, 1])
    axes[2].set(aspect="equal", title="Inertial Frame", xlabel=r"x [$R_c$]", ylabel=r"y [$R_c$]")
    fig.tight_layout()
    return fig


def make_figure(q, ratio, **orbit_kwargs):
    pot = make_potential(q, ratio)
    grid = effective_potential_grid(pot, OMEGA)
    timestamps, orbit = integrate_orbit(pot, grid["yL4"], **orbit_kwargs)
    inertial_orbit = to_inertial(timestamps, orbit)
    return plot_orbit(grid, orbit, inertial_orbit, make_title(q, ratio))


def iterate(qs, ratios, outdir=None, **orbit_kwargs):
    """One figure per (q, ratio); L4 exists only for q > ratio, so other pairs are skipped."""
    outdir = Path(outdir) if outdir else Path(__file__).resolve().parent / "plots"
    outdir.mkdir(exist_ok=True)
    for ratio in ratios:
        for q in qs:
            if q <= ratio:
                continue
            fig = make_figure(q, ratio, **orbit_kwargs)
            fig.savefig(outdir / f"orbit_q{q:.4f}_ratio{ratio:.4f}.png", dpi=150)
            plt.close(fig)


if __name__ == "__main__":
    mpl.use("Agg")
    critical_q = np.sqrt(np.sqrt(32) - 5) # about 0.8104
    critical_qs = np.linspace((1-1e-2)*critical_q, (1+1e-2)*critical_q, 5)
    qs=np.array([0.2, 0.5, 0.7, 0.8,0.85, 0.9, 0.95, 0.99, ])
    qs=np.sort(np.concatenate((critical_qs,qs)))    
    ratios = np.logspace(-2,-.5,num=4)

    iterate(qs=qs, ratios = ratios, outdir="plots/")
