
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import LogNorm

MEARTH_PER_MSUN = 332946.0

def load_results(path):
    with np.load(path) as archive:
        return {key: archive[key] for key in archive.files}


def moving_average(y, window):
    if window <= 1:
        return y
    return np.convolve(y, np.ones(window) / window, mode="same")


def plot_accretion(d, out_dir):
    """Embryo growth, accretion rate and the full mass budget."""
    t = d["h_time_yr"]
    initial_gas = d["h_gas_mass_msun"][0]
    gain = d["h_planet_mass_mearth"] - d["h_planet_mass_mearth"][0]
    window = max(1, len(t) // 40)
    rate = moving_average(np.gradient(gain, t), window)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))

    axes[0].plot(t, gain, color="C0")
    axes[0].set_xlabel("time [yr]")
    axes[0].set_ylabel(r"embryo mass gain [$M_\oplus$]", color="C0")
    twin = axes[0].twinx()
    twin.plot(t, d["h_n_embryo_accreted"], color="C1", ls=":")
    twin.set_ylabel("SPH particles accreted by embryo", color="C1")

    axes[1].plot(t, rate, color="C2")
    axes[1].set_xlabel("time [yr]")
    axes[1].set_ylabel(r"embryo accretion rate [$M_\oplus$ / yr]")
    axes[1].set_title("smoothed over %d samples" % window)

    budget = {
        "gas left in disk": d["h_gas_mass_msun"],
        "accreted by star A": d["h_m_star_accreted_msun"],
        "accreted by embryo": d["h_m_embryo_accreted_msun"],
        "accreted by star B": d["h_m_B_accreted_msun"],
        "photoevaporated": d["h_m_photoevap_msun"],
        "escaped": d["h_m_escaped_msun"],
    }

    for label, mass in budget.items():
        axes[2].semilogy(t, np.maximum(mass / initial_gas, 1e-12), label=label)

    axes[2].set_xlabel("time [yr]")
    axes[2].set_ylabel("fraction of initial gas mass")
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "accretion.png"), dpi=150)
    plt.close(fig)


def plot_orbits(d, out_dir):
    """Embryo orbit around A, plus the A-B binary orbit."""
    t = d["h_time_yr"]
    a = d["h_a_planet_au"]
    e = d["h_e_planet"]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))

    axes[0, 0].plot(t, a, color="C0")
    axes[0, 0].fill_between(
        t, a * (1 - e), a * (1 + e),
        color="C0", alpha=0.2, label="peri- to apocentre"
    )
    axes[0, 0].set_ylabel("embryo semi-major axis [au]")
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].plot(t, e, color="C3")
    axes[0, 1].set_ylabel("embryo eccentricity")

    axes[1, 0].plot(t, d["h_a_binary_au"], color="C1")
    axes[1, 0].set_ylabel("binary semi-major axis [au]")

    axes[1, 1].plot(t, d["h_e_binary"], color="C2")
    axes[1, 1].set_ylabel("binary eccentricity")

    for ax in axes.flat:
        ax.set_xlabel("time [yr]")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "orbits.png"), dpi=150)
    plt.close(fig)


def plot_disk(d, out_dir):
    """Disk radii, bound fraction and surface density profile versus time."""
    t = d["h_time_yr"]
    edges = d["p_profile_edges_au"]
    centres = 0.5 * (edges[1:] + edges[:-1])

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))

    for key, label in (
        ("h_r10_au", "10%"),
        ("h_r50_au", "50%"),
        ("h_r90_au", "90%"),
    ):
        axes[0].plot(t, d[key], label=label)

    axes[0].set_xlabel("time [yr]")
    axes[0].set_ylabel("mass-enclosed radius around A [au]")
    axes[0].legend(title="mass fraction")

    axes[1].plot(t, d["h_bound_fraction"])
    axes[1].set_xlabel("time [yr]")
    axes[1].set_ylabel("gas mass fraction bound to A")

    sigma = d["s_sigma_r"].T
    positive = sigma[sigma > 0]

    if len(positive) > 0:
        vmin = np.percentile(positive, 2)
        vmax = positive.max()

        if vmax > vmin:
            image = axes[2].pcolormesh(
                d["s_time_yr"], centres, np.ma.masked_less_equal(sigma, 0),
                shading="auto", norm=LogNorm(vmin=vmin, vmax=vmax)
            )
            axes[2].plot(
                t, d["h_a_planet_au"],
                color="w", ls="--", lw=1, label="embryo"
            )
            fig.colorbar(image, ax=axes[2], label=r"$\Sigma$ [g/cm$^2$]")

    axes[2].set_xlabel("time [yr]")
    axes[2].set_ylabel("radius from A [au]")
    axes[2].legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "disk.png"), dpi=150)
    plt.close(fig)


def plot_health(d, out_dir):
    """Mass closure, shock heating and gas reservoir around the embryo."""
    t = d["h_time_yr"]
    initial_gas = d["h_gas_mass_msun"][0]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))

    floor = 1e-16
    axes[0].semilogy(
        t, np.abs(d["h_closure_gas_msun"]) / initial_gas + floor,
        label="gas budget"
    )
    axes[0].semilogy(
        t, np.abs(d["h_closure_star_msun"]) / initial_gas + floor,
        label="star A mass"
    )
    axes[0].semilogy(
        t, np.abs(d["h_closure_embryo_msun"]) / initial_gas + floor,
        label="embryo mass"
    )
    axes[0].semilogy(
        t, np.abs(d["h_closure_B_msun"]) / initial_gas + floor,
        label="star B mass"
    )
    axes[0].set_ylabel("relative mass-closure error")
    axes[0].legend(fontsize=8)

    axes[1].plot(t, d["h_heating_median"])
    axes[1].set_ylabel(r"median $T / T_{eq}$")

    axes[2].plot(t, d["h_m_near_embryo_msun"] * MEARTH_PER_MSUN)
    axes[2].set_ylabel(r"gas within 3 $R_{Hill}$ [$M_\oplus$]")

    for ax in axes:
        ax.set_xlabel("time [yr]")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "health.png"), dpi=150)
    plt.close(fig)


def make_animation(d, out_path, fps=15, overview_half_width=45.0):
    """Zoomed disk, full system and embryo mass history."""
    t = d["s_time_yr"]
    sigma = d["s_sigma_map"]
    overview = d["s_overview"]
    star_B = d["s_star_B_position"]
    planet = d["s_planet_position"]
    half = float(d["p_map_half_width_au"])

    positive = sigma[sigma > 0]
    vmin = np.percentile(positive, 2)
    vmax = np.percentile(positive, 99.9)
    norm = LogNorm(vmin=vmin, vmax=vmax)

    cmap = plt.get_cmap("inferno").copy()

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    title = fig.suptitle("")

    zoom = axes[0]
    image = zoom.imshow(
        np.where(sigma[0] > 0, sigma[0], np.nan),
        origin="lower", extent=[-half, half, -half, half],
        norm=norm, cmap=cmap, interpolation='bilinear'
    )
    zoom.plot(0, 0, marker="*", color="yellow", ms=14)
    zoom_planet, = zoom.plot([], [], "o", color="cyan", ms=5)
    zoom.set_xlabel("x [au]")
    zoom.set_ylabel("y [au]")
    zoom.set_title("gas surface density around A")
    fig.colorbar(image, ax=zoom, label=r"$\Sigma$ [g/cm$^2$]", shrink=0.8)

    wide = axes[1]
    scatter = wide.scatter([], [], s=1, color="white", alpha=0.6)
    wide.plot(0, 0, marker="*", color="yellow", ms=12)
    wide_B, = wide.plot([], [], marker="*", color="orange", ms=12, ls="none")
    wide_orbit, = wide.plot([], [], color="orange", lw=0.6, alpha=0.5)
    wide.set_xlim(-overview_half_width, overview_half_width)
    wide.set_ylim(-overview_half_width, overview_half_width)
    wide.set_aspect("equal")
    wide.set_xlabel("x [au]")
    wide.set_ylabel("y [au]")
    wide.set_title("full system (A yellow, B orange)")

    history = axes[2]
    history.plot(d["h_time_yr"], d["h_planet_mass_mearth"], color="C0")
    marker, = history.plot([], [], "o", color="red")
    history.set_xlabel("time [yr]")
    history.set_ylabel(r"embryo mass [$M_\oplus$]")

    def update(i):
        image.set_data(np.where(sigma[i] > 0, sigma[i], np.nan))
        zoom_planet.set_data([planet[i, 0]], [planet[i, 1]])

        points = overview[i, :, :2]
        valid = np.all(np.isfinite(points), axis=1)
        scatter.set_offsets(points[valid])

        wide_B.set_data([star_B[i, 0]], [star_B[i, 1]])
        wide_orbit.set_data(star_B[:i + 1, 0], star_B[:i + 1, 1])
        marker.set_data([t[i]], [d["s_planet_mass_mearth"][i]])
        title.set_text(f"t = {t[i]:.1f} yr")

        return image, zoom_planet, scatter, wide_B, wide_orbit, marker

    anim = animation.FuncAnimation(
        fig, update, frames=len(t), blit=False
    )

    if animation.writers.is_available("ffmpeg"):
        out_file = out_path + ".mp4"
        anim.save(
            out_file,
            writer=animation.FFMpegWriter(fps=fps, bitrate=2500)
        )
    else:
        out_file = out_path + ".gif"
        anim.save(out_file, writer=animation.PillowWriter(fps=fps))

    plt.close(fig)
    return out_file


def make_all(npz_path, out_dir, animate=True, plot_radius=4.5):
    os.makedirs(out_dir, exist_ok=True)
    d = load_results(npz_path)

    plot_accretion(d, out_dir)
    plot_orbits(d, out_dir)
    plot_disk(d, out_dir)
    plot_disk_snapshots(d, out_dir, plot_radius=plot_radius)
    plot_health(d, out_dir)

    if animate:
        print("animation:", make_animation(
            d, os.path.join(out_dir, "system")
        ))


def compare_runs(paths, labels, out_dir, t_max=None):
    """Compare embryo growth, orbital evolution and gas depletion."""
    os.makedirs(out_dir, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    print(
        f"{'run':<12}{'dM_embryo[ME]':>15}{'N_acc':>8}"
        f"{'star[Msun]':>13}{'starB[Msun]':>13}"
        f"{'max|closure|':>14}"
    )

    for path, label in zip(paths, labels):
        d = load_results(path)
        t = d["h_time_yr"]
        keep = t <= (t_max if t_max is not None else t.max())

        if not np.any(keep):
            continue

        gain = d["h_planet_mass_mearth"] - d["h_planet_mass_mearth"][0]

        axes[0, 0].plot(t[keep], gain[keep], label=label)
        axes[0, 1].plot(t[keep], d["h_a_planet_au"][keep], label=label)
        axes[1, 0].plot(t[keep], d["h_e_planet"][keep], label=label)
        axes[1, 1].plot(
            t[keep],
            d["h_gas_mass_msun"][keep] / d["h_gas_mass_msun"][0],
            label=label
        )

        last = np.nonzero(keep)[0][-1]
        closure = np.max(
            np.abs(d["h_closure_gas_msun"][keep])
        ) / d["h_gas_mass_msun"][0]

        print(
            f"{label:<12}{gain[last]:>15.4f}"
            f"{int(d['h_n_embryo_accreted'][last]):>8d}"
            f"{d['h_m_star_accreted_msun'][last]:>13.3e}"
            f"{d['h_m_B_accreted_msun'][last]:>13.3e}"
            f"{closure:>14.1e}"
        )

    axes[0, 0].set_ylabel(r"embryo mass gain [$M_\oplus$]")
    axes[0, 1].set_ylabel("embryo a [au]")
    axes[1, 0].set_ylabel("embryo e")
    axes[1, 1].set_ylabel("gas mass / initial")

    for ax in axes.flat:
        ax.set_xlabel("time [yr]")

    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "comparison.png"), dpi=150)
    plt.close(fig)



# def plot_accretion_comparison(paths, initial_masses, out_dir, t_max=None, font_TNR=False):
#     os.makedirs(out_dir, exist_ok=True)
#     if font_TNR:
#         import matplotlib as mpl 
#         mpl.rcParams['font.family'] = "serif"
#         mpl.rcParams['font.serif'] = "Times New Roman"
#         mpl.rcParams['text.usetex'] = True

#     colors = ["deepskyblue", "firebrick", "darkgoldenrod"]

#     plt.rcParams.update({
#         "font.family": "serif",
#         "font.serif": ["Times New Roman"],
#         "mathtext.fontset": "custom",
#         "mathtext.rm": "Times New Roman",
#         "mathtext.it": "Times New Roman:italic",
#         "mathtext.bf": "Times New Roman:bold",
#         "font.size": 16,
#         "axes.labelsize": 16,
#         "axes.titlesize": 16,
#         "legend.fontsize": 14,
#         "xtick.labelsize": 14,
#         "ytick.labelsize": 14,
#         "axes.linewidth": 1,
#         "xtick.direction": "in",
#         "ytick.direction": "in",
#         "xtick.top": True,
#         "ytick.right": True,
#         "lines.linewidth": 2,
#     })

#     fig, axes = plt.subplots(1, 2, figsize=(10, 4))
#     for path, mass, color in zip(paths, initial_masses, colors):
#         d = load_results(path)
#         t = d["h_time_yr"]
#         gain = d["h_planet_mass_mearth"] - d["h_planet_mass_mearth"][0]
#         keep = t <= (t_max if t_max is not None else t.max())
#         t = t[keep]
#         gain = gain[keep]
#         if len(t) < 3:
#             continue
#         rate = np.gradient(gain, t)
#         # Smooth over a 1-year time window.
#         dt = np.median(np.diff(t))
#         window = max(1, int(round(3 / dt)))

#         # Ensure an odd window.
#         if window % 2 == 0:
#             window += 1

#         # Do not use a window larger than the available data.
#         window = min(window, len(t) if len(t) % 2 else len(t) - 1)

#         kernel = np.ones(window) / window
#         pad = window // 2

#         rate = np.convolve(
#             np.pad(rate, pad, mode="edge"),
#             kernel,
#             mode="valid"
#         )
#         average_rate = np.mean(rate)
#         print(f"Initial embryo mass {mass:g} Mearth: "
#       f"mean accretion rate = {average_rate:.4e} Mearth/yr")
#         label = rf"${mass:g}\,M_\oplus$"
#         axes[0].plot(t, gain, color=color, label=label)
#         axes[1].plot(t, rate, color=color, label=label)

#     axes[0].set_xlabel("Time [yr]")
#     axes[0].set_ylabel(r"Accreted mass [$M_\oplus$]")
#     axes[0].set_yscale("log")

#     axes[1].set_xlabel("Time [yr]")
#     axes[1].set_ylabel(r"Accretion rate [$M_\oplus\,\mathrm{yr}^{-1}$]")
#     axes[1].set_yscale("log")
#     for ax in axes:
#         ax.grid(False)
#         ax.margins(x=0.02)

#     # One shared legend.
#     handles, labels = axes[0].get_legend_handles_labels()
#     fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
#     fig.tight_layout(rect=[0, 0, 1, 0.91])
#     fig.savefig(os.path.join(out_dir, "accretion_comparison.pdf"), bbox_inches="tight")
#     plt.close(fig)

def plot_accretion_comparison(paths, initial_masses, out_dir, t_max=None, font_TNR=False):
    os.makedirs(out_dir, exist_ok=True)
    if font_TNR:
        import matplotlib as mpl
        mpl.rcParams['font.family'] = "serif"
        mpl.rcParams['font.serif'] = "Times New Roman"
        mpl.rcParams['text.usetex'] = True
    colors = ["deepskyblue", "firebrick", "darkgoldenrod"]
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold",
        "font.size": 16,
        "axes.labelsize": 16,
        "axes.titlesize": 16,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "axes.linewidth": 1,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "lines.linewidth": 3,
    })
    fig, ax = plt.subplots(figsize=(5, 4))
    for path, mass, color in zip(paths, initial_masses, colors):
        d = load_results(path)
        t = d["h_time_yr"]
        gain = d["h_planet_mass_mearth"] - d["h_planet_mass_mearth"][0]
        keep = t <= (t_max if t_max is not None else t.max())
        ax.plot(t[keep], gain[keep], color=color)
    ax.set_xlabel("Time [yr]")
    ax.set_ylabel(r"Accreted mass [$M_\oplus$]")
    ax.set_yscale("log")
    ax.grid(False)
    ax.margins(x=0.02)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "accretion_comparison.png"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def plot_orbits_comparison(paths, initial_masses, out_dir, t_max=None, font_TNR=False):
    """Compare embryo and binary orbital evolution across runs."""
    from matplotlib.lines import Line2D
    if font_TNR:
        import matplotlib as mpl 
        mpl.rcParams['font.family'] = "serif"
        mpl.rcParams['font.serif'] = "Times New Roman"
        mpl.rcParams['text.usetex'] = True

    os.makedirs(out_dir, exist_ok=True)

    colors = ["deepskyblue", "firebrick", "darkgoldenrod"]
    t_peri = 39.88

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold",
        "font.size": 18,
        "axes.labelsize": 18,
        "axes.titlesize": 18,
        "legend.fontsize": 17,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "axes.linewidth": 1,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "lines.linewidth": 1,
    })

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

    for path, mass, color in zip(paths, initial_masses, colors):
        d = load_results(path)
        t = d["h_time_yr"]
        keep = t <= (t_max if t_max is not None else t.max())
        if not np.any(keep):
            continue
        t = t[keep]
        axes[0].plot(t, d["h_a_planet_au"][keep], color=color, alpha=0.8)
        axes[1].plot(t, d["h_a_binary_au"][keep], color=color, alpha=0.8)
        axes[2].plot(t, d["h_e_planet"][keep], color=color, alpha=0.8)
    for ax in axes:
        ax.axvline(t_peri, color="0.25", ls="--", lw=1.3)
        ax.set_xlabel("Time [yr]")
        ax.grid(False)
        ax.margins(x=0.02)

    axes[0].set_ylabel(r"$a_{\mathrm{emb}}$ [AU]")
    axes[1].set_ylabel(r"$a_{\mathrm{bin}}$ [AU]")
    axes[2].set_ylabel(r"$e_{\mathrm{emb}}$")

    # Legend for initial embryo masses.
    mass_handles = [Line2D([0], [0], color=c, lw=2, label=rf"${m:g}\,M_\oplus$") for m, c in zip(initial_masses, colors)]
    peri_handle = Line2D([0], [0], color="0.25", ls="--", lw=1.3, label="Binary pericentre")

    fig.legend(handles=mass_handles + [peri_handle], loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    fig.savefig(os.path.join(out_dir, "orbital_comparison.pdf"), bbox_inches="tight")
    plt.close(fig)





def plot_disk_snapshots(d, out_dir, times=(0.0, 45.5, 90.0), stage_labels=("Initial disc", "First pericentre passage", "Post-pericentre evolution"), 
                        plot_radius=4.5):
    os.makedirs(out_dir, exist_ok=True)
    from matplotlib.colors import LinearSegmentedColormap
    import matplotlib as mpl
    mpl.rcParams["font.family"] = "serif"
    mpl.rcParams["font.serif"] = "Times New Roman"
    mpl.rcParams["text.usetex"] = True

    base = plt.get_cmap("inferno")
    colors = base(np.linspace(0, 1, 256))
    colors[:120] = np.linspace([1, 1, 1, 1], colors[120], 120)
    cmap = LinearSegmentedColormap.from_list("inferno_white", colors)

    t = d["s_time_yr"]
    sigma = d["s_sigma_map"]
    planet = d["s_planet_position"]
    half = float(d["p_map_half_width_au"])

    indices = [np.argmin(np.abs(t - target)) for target in times]
    positive = sigma[np.isfinite(sigma) & (sigma > 0)]
    if len(positive) == 0:
        raise ValueError("No positive surface-density values found.")
    vmin = np.percentile(positive, 2)
    vmax = np.percentile(positive, 99.9)
    norm = LogNorm(vmin=vmin, vmax=vmax)

    ny, nx = sigma.shape[1:]
    x = np.linspace(-half, half, nx)
    y = np.linspace(-half, half, ny)
    xx, yy = np.meshgrid(x, y)
    outside = xx**2 + yy**2 > plot_radius**2 if plot_radius is not None else np.zeros_like(xx, dtype=bool)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), facecolor="white")

    def add_glow(ax, x, y, color, layers):
        for size, alpha in layers:
            ax.scatter(x, y, s=size, color=color, alpha=alpha, edgecolors="none", zorder=5)

    for ax, i, stage in zip(axes, indices, stage_labels):
        ax.set_facecolor("white")
        current_sigma = np.ma.masked_where(outside | ~np.isfinite(sigma[i]) | (sigma[i] <= 0), sigma[i])
        image = ax.imshow(current_sigma, origin="lower", extent=[-half, half, -half, half], norm=norm, cmap=cmap, interpolation="bilinear")

        add_glow(ax, 0, 0, "#f5a623", [(1000, 0.035), (700, 0.07), (400, 0.13), (200, 0.25), (100, 0.5), (45, 1.0)])
        ax.scatter(0, 0, s=45, color="#fff4c2", edgecolors="#d18a16", linewidths=0.6, zorder=6)

        px, py = planet[i, 0], planet[i, 1]
        add_glow(ax, px, py, "#00bde8", [(700, 0.035), (450, 0.07), (250, 0.13), (120, 0.25), (65, 0.5), (30, 1.0)])
        ax.scatter(px, py, s=30, color="#e5fcff", edgecolors="#008eae", linewidths=0.8, zorder=6)

        ax.set_xlim(-half, half)
        ax.set_ylim(-half, half)
        ax.set_aspect("equal")
        ax.set_xlabel("$x$ [AU]", fontsize=18)
        ax.set_ylabel("$y$ [AU]", fontsize=18)
        ax.set_title(f"{stage}\n" + rf"$t = {t[i]:.1f}\,\mathrm{{yr}}$", fontsize=18, pad=12)
        ax.tick_params(axis="both", direction="in", top=True, right=True, labelsize=12)
        for spine in ax.spines.values():
            spine.set_linewidth(0.8)

    fig.subplots_adjust(left=0.06, right=0.89, bottom=0.13, top=0.85, wspace=0.25)
    cbar_ax = fig.add_axes([0.92, 0.17, 0.015, 0.66])
    cbar = fig.colorbar(image, cax=cbar_ax)
    cbar.set_label(r"$\Sigma$ [g cm$^{-2}$]", fontsize=14)
    cbar.ax.tick_params(labelsize=11)

    fig.savefig(os.path.join(out_dir, "disk_snapshots.pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
