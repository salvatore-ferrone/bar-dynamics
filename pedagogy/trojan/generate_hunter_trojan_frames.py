"""
Animate a trojan orbit about L4 in the Hunter et al. (2024) Milky Way potential.

Three panels:
    top left    : bar frame, effective-potential contours, the full orbit trail
    bottom left : bar frame, zoomed on L4, the orbit compared with the linearized
                  solution of Binney & Tremaine (2008) section 3.3.2, eqs 3.121-3.126.
                  The linear solution is the sum of two modes: a slow alpha mode
                  (the guiding centre librating around a big ellipse about L4) and a
                  fast beta mode (a small epicycle about that moving guiding centre).
                  The inset follows the guiding centre to show the beta ellipse.
    right       : inertial frame, with the bar rotating underneath

Run from this folder (pedagogy/trojan) with the bar-dynamics environment:
    python generate_hunter_trojan_frames.py

Then make the video (run from pedagogy/trojan; the scale filter keeps width/height
even, which libx264 + yuv420p requires):

ffmpeg -y -framerate 30 -i frames/frame_%04d.png -vf "scale=trunc(iw/2)*2:trunc(ih/2)*2" -c:v libx264 -pix_fmt yuv420p -crf 18 hunter_trojan_orbit_2.mp4

Conventions
-----------
agama.orbit(..., Omega=+OMEGA_B) integrates in a frame rotating counter-clockwise at
OMEGA_B, and takes / returns *inertial* velocities expressed in the rotating axes
(a star with v = (-Omega*yL4, 0) at L4 stays put). So
    bar-frame velocity : v_rot = v - Omega x r = (vx + Omega*y, vy - Omega*x)
    inertial position  : r_in  = R(+Omega t) r_bar
"""
import os
import sys
import multiprocessing as mp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib import patches
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, ".."))

import agama
import barframe
import hunter2024mwmodel

agama.setUnits(length=1, velocity=1, mass=1)   # kpc, km/s, Msun
TIME_UNIT_MYR = 977.79                         # 1 kpc / (km/s) in Myr

plt.rcParams.update({"font.size": 10, "axes.titlesize": 11})

 ############################################
############ PARAMETERS TO MODIFY ############
 ############################################
OMEGA_B = 39.0            # km/s/kpc, magnitude of the pattern speed (counter-clockwise here)
DY_KICK = 0.5             # kpc, start this far radially outside L4 (as in the notebook)
N_LIBRATIONS = 2          # integrate this many slow (alpha-mode) libration periods
NFRAMES = 3600
NSUB = 4                  # orbit samples per frame, so trails stay smooth
GRIDFACTOR = 1.5          # top-left panel spans +- GRIDFACTOR * xL1
NGRID = 400               # contour grid resolution
N_CONTOURS = 10
N_EXTRA_CONTOURS = 5      # extra levels between E(L1) and E(L4)
INERTIAL_TRAIL = 0.6      # fraction of a bar rotation shown as the bright inertial trail
OUTPATH = os.path.join(HERE, "frames")
DPI = 150
NPROC = max(1, mp.cpu_count() - 1)


# ---------------------------------------------------------------------------
# linearized motion about L4: Binney & Tremaine eqs 3.121 - 3.126
# ---------------------------------------------------------------------------
def linear_frequencies(phixx, phiyy, omega):
    """Roots of lambda^4 + lambda^2 (Pxx + Pyy + 4 W^2) + Pxx Pyy = 0 (eq 3.124), lambda = +-i alpha, +-i beta."""
    B = phixx + phiyy + 4 * omega**2
    C = phixx * phiyy
    disc = B**2 - 4 * C
    if C <= 0 or B <= 0 or disc <= 0:
        raise ValueError("L4 is linearly unstable (eq 3.127 violated)")
    alpha = np.sqrt((B - np.sqrt(disc)) / 2)
    beta = np.sqrt((B + np.sqrt(disc)) / 2)
    return alpha, beta


def amplitude_ratio(phixx, freq, omega):
    """Y/X for one mode (eq 3.126)."""
    return (phixx - freq**2) / (2 * omega * freq)


def fit_linear_modes(xi0, eta0, dxi0, deta0, alpha, beta, r1, r2):
    """
    Match eq 3.125 to the initial offsets (xi, eta) and bar-frame velocities.
    With a = X1 cos(phi1), b = X1 sin(phi1), c = X2 cos(phi2), d = X2 sin(phi2):
        xi0   =  a + c                 deta0 =  alpha r1 a + beta r2 c
        eta0  =  r1 b + r2 d           dxi0  = -alpha b    - beta d
    """
    a, c = np.linalg.solve([[1, 1], [alpha * r1, beta * r2]], [xi0, deta0])
    b, d = np.linalg.solve([[r1, r2], [-alpha, -beta]], [eta0, dxi0])
    return np.hypot(a, b), np.arctan2(b, a), np.hypot(c, d), np.arctan2(d, c)


def linear_solution(t, X1, phi1, X2, phi2, alpha, beta, r1, r2):
    xi = X1 * np.cos(alpha * t + phi1) + X2 * np.cos(beta * t + phi2)
    eta = r1 * X1 * np.sin(alpha * t + phi1) + r2 * X2 * np.sin(beta * t + phi2)
    return xi, eta


def rotate(x, y, angle):
    c, s = np.cos(angle), np.sin(angle)
    return c * x - s * y, s * x + c * y


# ---------------------------------------------------------------------------
# everything computed once, in the main process
# ---------------------------------------------------------------------------
def build_data():
    pot = hunter2024mwmodel.mw_model()
    omega = OMEGA_B

    xL1 = barframe.xL1(pot, omega)
    yL4 = barframe.yL4(pot, omega)
    EL1 = barframe.pot_eff(pot, omega, np.array([xL1, 0, 0]))
    EL4 = barframe.pot_eff(pot, omega, np.array([0, yL4, 0]))

    # effective potential grid for the contours
    xs = np.linspace(-GRIDFACTOR * xL1, GRIDFACTOR * xL1, NGRID)
    XS, YS = np.meshgrid(xs, xs)
    grid = np.column_stack((XS.ravel(), YS.ravel(), 0 * XS.ravel()))
    phi_eff = barframe.pot_eff(pot, omega, grid).reshape(XS.shape)
    levels = np.sort(np.concatenate((np.linspace(phi_eff.min(), phi_eff.max(), N_CONTOURS),
                                     np.linspace(EL1, EL4, N_EXTRA_CONTOURS))))

    # curvature of Phi_eff at L4; tidal_tensor returns -d2Phi_eff
    tensor = barframe.tidal_tensor(pot, omega, np.array([0, yL4, 0]))
    phixx, phiyy = -tensor[0, 0], -tensor[1, 1]
    alpha, beta = linear_frequencies(phixx, phiyy, omega)
    r1 = amplitude_ratio(phixx, alpha, omega)
    r2 = amplitude_ratio(phixx, beta, omega)

    # initial conditions as in the notebook: radially displaced, with the circular speed at L4
    F = pot.eval(np.array([[0, yL4, 0]]), acc=True)
    vcirc = float(np.sqrt(-yL4 * F[0, 1]))
    ic = np.array([0, yL4 + DY_KICK, 0, -vcirc, 0, 0])

    t_total = N_LIBRATIONS * 2 * np.pi / alpha
    ntraj = NFRAMES * NSUB
    t, orbit = agama.orbit(ic=ic, potential=pot, Omega=omega, time=t_total, trajsize=ntraj)

    # bar-frame velocities for matching the linear solution
    xi0, eta0 = ic[0] - 0.0, ic[1] - yL4
    dxi0 = ic[3] + omega * ic[1]
    deta0 = ic[4] - omega * ic[0]
    X1, phi1, X2, phi2 = fit_linear_modes(xi0, eta0, dxi0, deta0, alpha, beta, r1, r2)
    xi_lin, eta_lin = linear_solution(t, X1, phi1, X2, phi2, alpha, beta, r1, r2)

    # alpha-mode ellipse (the slow libration), centred on L4
    theta = np.linspace(0, 2 * np.pi, 400)
    ell_x = X1 * np.cos(theta)
    ell_y = yL4 + r1 * X1 * np.sin(theta)
    # guiding centre: the alpha-mode term alone, travelling around that ellipse
    gc_x = X1 * np.cos(alpha * t + phi1)
    gc_y = yL4 + r1 * X1 * np.sin(alpha * t + phi1)
    # beta-mode ellipse (the fast epicycle), relative to the guiding centre
    beta_x = X2 * np.cos(theta)
    beta_y = r2 * X2 * np.sin(theta)

    # inertial frame
    bar_angle = omega * t
    xin, yin = rotate(orbit[:, 0], orbit[:, 1], bar_angle)

    # zoom limits around L4 covering the orbit and the linear prediction
    xz = np.concatenate((orbit[:, 0], xi_lin, ell_x))
    yz = np.concatenate((orbit[:, 1], yL4 + eta_lin, ell_y))
    half = 0.55 * max(np.ptp(xz), np.ptp(yz))
    zoom = ((xz.max() + xz.min()) / 2 - half, (xz.max() + xz.min()) / 2 + half,
            (yz.max() + yz.min()) / 2 - half, (yz.max() + yz.min()) / 2 + half)

    print(f"xL1 = {xL1:.3f} kpc, yL4 = {yL4:.3f} kpc")
    print(f"Phi_xx = {phixx:.2f}, Phi_yy = {phiyy:.2f}, Omega_b = {omega} km/s/kpc")
    print(f"alpha = {alpha:.3f}, beta = {beta:.3f}  ->  libration period {2*np.pi/alpha*TIME_UNIT_MYR:.0f} Myr, "
          f"epicycle period {2*np.pi/beta*TIME_UNIT_MYR:.0f} Myr, bar period {2*np.pi/omega*TIME_UNIT_MYR:.0f} Myr")
    print(f"X1 = {X1:.3f} kpc, Y1 = {r1*X1:.3f} kpc, X2 = {X2:.3f} kpc, Y2 = {r2*X2:.3f} kpc")
    print(f"integrating {t_total*TIME_UNIT_MYR:.0f} Myr, {NFRAMES} frames")

    return dict(
        t=t, orbit=orbit, xin=xin, yin=yin, bar_angle=bar_angle,
        xi_lin=xi_lin, eta_lin=eta_lin, ell_x=ell_x, ell_y=ell_y,
        gc_x=gc_x, gc_y=gc_y, beta_x=beta_x, beta_y=beta_y,
        XS=XS, YS=YS, phi_eff=phi_eff, levels=levels,
        xL1=xL1, yL4=yL4, zoom=zoom, omega=omega, alpha=alpha, beta=beta,
        X1=X1, Y1=r1 * X1, X2=X2, Y2=r2 * X2,
    )


# ---------------------------------------------------------------------------
# per-process figure, reused for every frame that process draws
# ---------------------------------------------------------------------------
_W = {}

C_ORBIT = "tab:blue"
C_LIN = "tab:orange"
C_BAR = "0.6"
C_BETA = "tab:purple"


def bar_patch(angle_deg):
    p1 = hunter2024mwmodel.portail_bar_1
    return patches.Ellipse((0, 0), width=2 * p1["xi"], height=2 * p1["yi"], angle=angle_deg,
                           color=C_BAR, alpha=0.5, lw=0, zorder=0)


def init_worker(data):
    d = data
    fig = plt.figure(figsize=(12, 7.2))
    gs = gridspec.GridSpec(nrows=2, ncols=2, figure=fig, width_ratios=(1, 1.45),
                           left=0.06, right=0.98, bottom=0.08, top=0.93, wspace=0.12, hspace=0.25)
    ax_bar = fig.add_subplot(gs[0, 0])
    ax_zoom = fig.add_subplot(gs[1, 0])
    ax_in = fig.add_subplot(gs[:, 1])

    L = GRIDFACTOR * d["xL1"]
    lagrange = np.array([[d["xL1"], 0], [-d["xL1"], 0], [0, d["yL4"]], [0, -d["yL4"]]])

    # --- bar frame, full view
    ax_bar.add_patch(bar_patch(0))
    ax_bar.contour(d["XS"], d["YS"], d["phi_eff"], levels=d["levels"], colors="k",
                   linestyles="-", linewidths=0.5)
    ax_bar.scatter(lagrange[:, 0], lagrange[:, 1], marker="x", color="k", s=20, zorder=3)
    ax_bar.text(0.08 * d["xL1"], d["yL4"], r"$L_4$", ha="left", va="center")
    z = d["zoom"]
    ax_bar.add_patch(patches.Rectangle((z[0], z[2]), z[1] - z[0], z[3] - z[2], fill=False,
                                       ls=":", ec="k", lw=0.8))
    ax_bar.set(xlim=(-L, L), ylim=(-L, L), aspect="equal", title="Bar frame",
               xlabel="x [kpc]", ylabel="y [kpc]")

    # --- bar frame, zoom on L4
    ax_zoom.contour(d["XS"], d["YS"], d["phi_eff"], levels=d["levels"], colors="k",
                    linestyles="-", linewidths=0.4, alpha=0.5)
    ax_zoom.plot(d["ell_x"], d["ell_y"], color=C_LIN, ls="--", lw=1.2,
                 label=r"$\alpha$-mode ellipse (B&T 3.125)")
    ax_zoom.scatter([0], [d["yL4"]], marker="x", color="k", s=30, zorder=3)
    ax_zoom.set(xlim=z[:2], ylim=z[2:], aspect="equal", xlabel="x [kpc]", ylabel="y [kpc]",
                title=r"Zoom on $L_4$: orbit vs. linear theory")

    # --- inertial frame
    R = 1.05 * np.max(np.hypot(d["xin"], d["yin"]))
    R = max(R, d["xL1"] * 1.2)
    ax_in.plot(d["yL4"] * np.cos(np.linspace(0, 2 * np.pi, 400)),
               d["yL4"] * np.sin(np.linspace(0, 2 * np.pi, 400)),
               color="k", ls=":", lw=0.8, label="corotation ($R_{L_4}$)")
    ax_in.set(xlim=(-R, R), ylim=(-R, R), aspect="equal", title="Inertial frame",
              xlabel="x [kpc]", ylabel="y [kpc]")

    fig.suptitle(r"Trojan orbit about $L_4$, Hunter et al. (2024) potential, "
                 r"$\Omega_b = {:.0f}$ km/s/kpc".format(d["omega"]))
    fig.text(0.06, 0.01, "S. Ferrone 2026", fontsize=8, ha="left", va="bottom")

    # time-dependent artists, created once and updated in place
    A = {}
    A["bar_trail"], = ax_bar.plot([], [], color=C_ORBIT, lw=0.8)
    A["bar_pt"], = ax_bar.plot([], [], "o", color=C_ORBIT, ms=5, zorder=5)
    A["zoom_trail"], = ax_zoom.plot([], [], color=C_ORBIT, lw=1.0, label="orbit (agama)")
    A["zoom_pt"], = ax_zoom.plot([], [], "o", color=C_ORBIT, ms=6, zorder=5)
    A["lin_trail"], = ax_zoom.plot([], [], color=C_LIN, lw=0.8, alpha=0.6, label="linear solution")
    A["lin_pt"], = ax_zoom.plot([], [], "o", color=C_LIN, ms=5, zorder=6, mec="k", mew=0.5)
    A["gc_pt"], = ax_zoom.plot([], [], "o", mfc="none", mec=C_LIN, ms=7, mew=1.2, zorder=6,
                               label=r"guiding centre ($\alpha$ mode)")
    A["beta_ell"], = ax_zoom.plot([], [], color=C_BETA, lw=1.0, zorder=6)

    # inset that follows the guiding centre, to resolve the small beta-mode epicycle
    ax_ins = ax_zoom.inset_axes([0.62, 0.56, 0.36, 0.42])
    hw = 2.2 * max(abs(d["X2"]), abs(d["Y2"]))
    ax_ins.set(xlim=(-hw, hw), ylim=(-hw, hw), aspect="equal", xticks=[], yticks=[])
    ax_ins.text(0.5, 0.03, r"$\beta$ epicycle" + "\n" + "(box {:.0f} pc)".format(2e3 * hw),
                transform=ax_ins.transAxes, ha="center", va="bottom", fontsize=6.5)
    ax_ins.plot(d["beta_x"], d["beta_y"], color=C_BETA, lw=1.2)
    ax_ins.plot([0], [0], "o", mfc="none", mec=C_LIN, ms=6, mew=1.2)
    A["ins_trail"], = ax_ins.plot([], [], color=C_LIN, lw=0.8, alpha=0.6)
    A["ins_pt"], = ax_ins.plot([], [], "o", color=C_LIN, ms=5, mec="k", mew=0.5)
    A["beta_ell"].set_label(r"$\beta$-mode ellipse (epicycle)")
    A["in_trail_old"], = ax_in.plot([], [], color=C_ORBIT, lw=0.4, alpha=0.35)
    A["in_trail"], = ax_in.plot([], [], color=C_ORBIT, lw=1.2)
    A["in_pt"], = ax_in.plot([], [], "o", color=C_ORBIT, ms=6, zorder=5)
    A["in_L4"], = ax_in.plot([], [], "x", color="k", ms=6, zorder=4, label="$L_4$")
    A["in_bar"] = ax_in.add_patch(bar_patch(0))
    A["time"] = ax_in.text(0.03, 0.97, "", transform=ax_in.transAxes, ha="left", va="top")
    ax_zoom.legend(loc="lower left", fontsize=7, framealpha=0.8)
    ax_in.legend(loc="lower right", fontsize=8, framealpha=0.8)

    # inertial trail: points within this many samples are drawn bright
    nsamp_per_rot = (2 * np.pi / d["omega"]) / (d["t"][1] - d["t"][0])
    nsamp_per_epi = (2 * np.pi / d["beta"]) / (d["t"][1] - d["t"][0])
    _W.update(data=d, fig=fig, A=A, ntrail=max(2, int(INERTIAL_TRAIL * nsamp_per_rot)),
              nins=max(2, int(1.5 * nsamp_per_epi)))


def draw_frame(iframe):
    d, A = _W["data"], _W["A"]
    i = min(iframe * NSUB, len(d["t"]) - 1)
    o = d["orbit"]
    yL4 = d["yL4"]

    A["bar_trail"].set_data(o[:i + 1, 0], o[:i + 1, 1])
    A["bar_pt"].set_data([o[i, 0]], [o[i, 1]])
    A["zoom_trail"].set_data(o[:i + 1, 0], o[:i + 1, 1])
    A["zoom_pt"].set_data([o[i, 0]], [o[i, 1]])
    A["lin_trail"].set_data(d["xi_lin"][:i + 1], yL4 + d["eta_lin"][:i + 1])
    A["lin_pt"].set_data([d["xi_lin"][i]], [yL4 + d["eta_lin"][i]])
    gx, gy = d["gc_x"][i], d["gc_y"][i]
    A["gc_pt"].set_data([gx], [gy])
    A["beta_ell"].set_data(gx + d["beta_x"], gy + d["beta_y"])
    # inset: the linear solution relative to the guiding centre, last ~1.5 epicycles
    k = max(0, i - _W["nins"])
    A["ins_trail"].set_data(d["xi_lin"][k:i + 1] - d["gc_x"][k:i + 1],
                            yL4 + d["eta_lin"][k:i + 1] - d["gc_y"][k:i + 1])
    A["ins_pt"].set_data([d["xi_lin"][i] - gx], [yL4 + d["eta_lin"][i] - gy])

    j = max(0, i - _W["ntrail"])
    A["in_trail_old"].set_data(d["xin"][:j + 1], d["yin"][:j + 1])
    A["in_trail"].set_data(d["xin"][j:i + 1], d["yin"][j:i + 1])
    A["in_pt"].set_data([d["xin"][i]], [d["yin"][i]])
    ang = d["bar_angle"][i]
    xl4, yl4 = rotate(0.0, yL4, ang)
    A["in_L4"].set_data([xl4], [yl4])
    A["in_bar"].set_angle(np.degrees(ang))

    A["time"].set_text("t = {:6.0f} Myr\nbar rotations = {:5.2f}".format(
        d["t"][i] * TIME_UNIT_MYR, ang / (2 * np.pi)))

    _W["fig"].savefig(os.path.join(OUTPATH, "frame_{:04d}.png".format(iframe)), dpi=DPI)
    return iframe


def main(nframes=NFRAMES):
    os.makedirs(OUTPATH, exist_ok=True)
    data = build_data()
    with mp.Pool(NPROC, initializer=init_worker, initargs=(data,)) as pool:
        for k, _ in enumerate(pool.imap_unordered(draw_frame, range(nframes), chunksize=8)):
            if (k + 1) % 50 == 0 or k + 1 == nframes:
                print(f"  {k + 1}/{nframes} frames", flush=True)
    print("frames written to", OUTPATH)


if __name__ == "__main__":
    main()
