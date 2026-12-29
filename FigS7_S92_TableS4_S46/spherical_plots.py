"""Plot the spherical studies from scores, summaries and display predictions.

The benchmark and saved-score reports share method names and ordering. Each
keeps its own axes and marker conventions. Model fitting and the numerical
tables live in the calling scripts.
"""

import json
import os

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize, SymLogNorm
from matplotlib.ticker import MaxNLocator, NullLocator
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

# Presentation order is independent of task IDs, fit order and column order.
METHOD_STYLE = {
    "boost": ("Boost", "#737373"),
    "rrb": ("RR Boost", "#0072B2"),
    "rre": ("RR Forest", "#009E73"),
    "spca": ("SPCA Forest", "#CC79A7"),
    "frechet_forest": ("Fréchet Forest", "#2166AC"),
    "frechet_boost": ("Fréchet Boost", "#B2182B"),
    "rr_frechet_forest": ("RR Fréchet Forest", "#388693"),
    "rr_frechet_boost": ("RR Fréchet Boost", "#DE754C"),
    "spherical_gp": ("Spherical GP", "#6A3D9A"),
    "spherical_krr": ("KRR", "#666666"),
    "ordinary_kriging": ("Kriging", "#D55E00"),
    "wahba_spline": ("TPS Wahba", "#4F613B"),
    "sphere_tps": ("TPS Chordal", "#A6761D"),
    "spherical_harmonic_regression": ("Harmonics", "#288FBE"),
}
METHOD_ORDER = tuple(METHOD_STYLE)
VARIANCE_COLOR = "#185D87"
BIAS_COLOR = "#E6A651"

# Fresh benchmark and coordinate-frame fits


def has_pair(wide):
    return "rrb" in wide and len(wide.columns) > 1


def paired_ticks(ax, threshold):
    """Keep zero and separate nearby labels using the displayed axis scale."""
    ax.axvline(0, color="#4b5563", linewidth=0.85)
    ax.set_xscale("symlog", linthresh=threshold)
    # Apply the margin in log display units so extreme markers stay inside the frame.
    ax.autoscale(enable=True, axis="x")
    ax.margins(x=0.055)
    lo, hi = ax.get_xlim()
    transform = ax.xaxis.get_transform()
    x0, x1 = transform.transform([lo, hi])
    # Choose powers of ten on the log branches and regular ticks in the center.
    candidates = list(ax.get_xticks())
    central = MaxNLocator(nbins=5).tick_values(max(lo, -threshold), min(hi, threshold))
    chosen = [0.0]
    gap = 52 / (72 * ax.get_window_extent().width / ax.figure.dpi)
    for tick in sorted(candidates, key=abs, reverse=True) + list(central):
        if lo < tick < hi:
            x = transform.transform([tick])[0]
            if all(abs(x - transform.transform([s])[0]) > gap * (x1 - x0) for s in chosen):
                chosen.append(tick)
    ax.set_xticks(sorted(chosen))
    ax.set_xlim(lo, hi)
    ax.xaxis.set_minor_locator(NullLocator())


def _panel(ax, wide, paired):
    methods = [m for m in wide if not paired or m != "rrb"]
    winner = wide.mean().idxmin()
    n = len(wide)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#d6dde2", lw=0.6)
    for i, method in enumerate(methods):
        values = (wide[method] - wide.rrb if paired else wide[method]).to_numpy()
        mean = values.mean()
        color = METHOD_STYLE[method][1]
        if method == winner and len(methods) > 1:
            ax.axhspan(i - 0.43, i + 0.43, color="#eaf2f6", zorder=0)
        if n > 1:
            ax.scatter(
                values,
                i + np.linspace(-0.23, 0.23, n),
                s=12,
                color=color,
                alpha=0.55,
                linewidth=0,
                zorder=2,
            )
            ax.errorbar(
                mean,
                i,
                xerr=np.std(values, ddof=1) / np.sqrt(n),
                fmt="none",
                color=color,
                lw=1.7,
                capsize=3,
                zorder=3,
            )
        ax.plot(
            mean,
            i,
            "D",
            color=color,
            ms=5.5,
            markeredgecolor="white",
            markeredgewidth=0.55,
            zorder=4,
        )
    ax.set_yticks(range(len(methods)), [METHOD_STYLE[m][0] for m in methods])
    ax.set_ylim(len(methods) - 0.5, -0.5)
    ax.tick_params(axis="y", labelright=True, length=0, pad=7, labelsize=9)
    ax.tick_params(axis="x", labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_color("#97a4ac")
        spine.set_linewidth(0.65)
    if paired:
        paired_ticks(ax, max(abs(wide.rrb.mean()) * 0.1, 1e-15))
        ax.set_xlabel("Method MSE − RR Boost MSE (symmetric log scale)", fontsize=9, labelpad=5)
    else:
        ax.margins(x=0.055)
        ax.set_xlim(left=0)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.set_title("Paired difference against RR Boost" if paired else "Test MSE", fontsize=11, pad=9)


def note(wide):
    if len(wide) > 1:
        key = (
            "Dots show individual results. Diamonds show means. Bars show ±1 MCSE (sample SD / √R)."
        )
    else:
        key = "Diamonds show individual results. MCSE is undefined for a single run."
    if has_pair(wide):
        key += " Positive differences favor RR Boost."
    return key


def heading(case, smoke, frame):
    cid = case["case_id"]
    if "_noise" in cid:
        signal, ratio = cid.split("_noise")
        title = f"{signal}   ·   Noise ratio {ratio}"
    else:
        title = case["title"].replace(" / ", "   ·   ")
    if frame:
        title += "   ·   Frame " + frame["frame"]
    return title + ("   ·   Reduced grid" if smoke else "")


def plot_mse(ax, wide):
    """Draw the test MSE for each fitted method in the supplied column order."""
    _panel(ax, wide, paired=False)


def plot_paired_differences(ax, wide):
    """Draw method minus RR Boost using matched replications."""
    if not has_pair(wide):
        raise ValueError("Paired differences require RR Boost and a comparator.")
    _panel(ax, wide, paired=True)


def plot_comparison(title, wide):
    """Create a benchmark page with an optional lower panel for paired differences."""
    paired = has_pair(wide)
    height = max(1.05, 0.275 * len(wide.columns))
    total = height * (1 + int(paired)) + (2.65 if paired else 1.60)
    fig = plt.figure(figsize=(11, total))
    fig.suptitle(f"{title}   ·   R = {len(wide)}", y=1 - 0.16 / total, fontsize=14)
    top = total - 0.88
    plot_mse(fig.add_axes([0.185, (top - height) / total, 0.63, height / total]), wide)
    if paired:
        plot_paired_differences(fig.add_axes([0.185, 0.99 / total, 0.63, height / total]), wide)
    fig.text(0.5, 0.13 / total, note(wide), fontsize=8.3, ha="center", color="#334155")
    return fig


def grid(reference, meta):
    if meta["mode"] == "exact_grid":
        return reference["longitude"], reference["latitude"], None, None
    lon, lat = np.meshgrid(np.linspace(-np.pi, np.pi, 361), np.linspace(-np.pi / 2, np.pi / 2, 181))
    if meta["mode"] == "exact_healpix":
        import healpy as hp

        pix = hp.ang2pix(
            meta["nside"], np.degrees(lon) % 360, np.degrees(lat), lonlat=True, nest=True
        )
        lookup = np.full(12 * meta["nside"] ** 2, -1, int)
        lookup[reference["pixel"]] = np.arange(len(reference["pixel"]))
        idx = lookup[pix]
        mask = idx < 0
        idx = np.maximum(idx, 0)
    else:
        X = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)
        dist, idx = cKDTree(reference["X"]).query(X.reshape(-1, 3))
        idx = idx.reshape(lon.shape)
        mask = (
            dist.reshape(lon.shape) > 2 * np.sin(np.radians(7.5) / 2)
            if meta["mode"] == "exact_locations"
            else None
        )
    return lon, lat, idx, mask


def plot_combined_comparison(root, case, tasks, wide, title):
    """Combine split-zero maps and the paired comparison across all available splits."""
    cid = case["case_id"]
    folder = root / "output/maps" / cid
    if not (folder / "reference.npz").exists():
        return None
    with np.load(folder / "reference.npz") as arrays:
        ref = dict(arrays)
    meta = json.loads((folder / "metadata.json").read_text())
    simulated = case["group"] == "Simulation"
    values = [ref["truth"]]
    titles = ["True signal" if simulated else "Observed field"]
    first = {t["method"]: t for t in tasks if t["case_id"] == cid and t["replication"] == 0}
    if not first:
        return None
    for method in wide:
        task = first[method]
        result = root / "results" / f"task-{task['task_id']:06d}"
        if meta["mode"] == "nearest_test":
            v = pd.read_csv(result / "predictions.csv").prediction.to_numpy()
        else:
            with np.load(result / "display_predictions.npz") as arrays:
                v = arrays["prediction"]
        if v.size != ref["truth"].size:
            raise ValueError("Display length mismatch")
        values.append(v)
        titles.append(METHOD_STYLE[method][0])
    # Reserve a separate band below every map, including the last cell of a 3 x 5 grid.
    cols = min(5, len(values))
    rows = (len(values) + cols - 1) // cols
    width = max(9.6, 2.65 * cols)
    map_height = (width - 1) / cols / 2 + 0.47
    paired = has_pair(wide)
    panel_height = max(1.0, 0.282 * (len(wide.columns) - 1)) if paired else 0
    bottom = (panel_height + 1.62) if paired else 0.24
    height = bottom + 0.77 + rows * map_height + 0.56
    fig = plt.figure(figsize=(width, height))
    fig.suptitle(
        (
            f"{title}   ·   Maps from replication 0"
            if simulated
            else f"{title}   ·   Maps from split 0"
        ),
        y=1 - 0.12 / height,
        fontsize=14,
    )
    layout = fig.add_gridspec(
        rows,
        cols,
        left=0.45 / width,
        right=1 - 0.45 / width,
        top=1 - 0.74 / height,
        bottom=(bottom + 0.77) / height,
        hspace=0.27,
        wspace=0.095,
    )
    im = plot_sphere_maps(fig, layout, ref, meta, values, titles, simulated)
    scale = fig.add_axes([0.275, (bottom + 0.44) / height, 0.45, 0.115 / height])
    bar = fig.colorbar(im, cax=scale, orientation="horizontal")
    bar.ax.tick_params(labelsize=8, length=3)
    bar.outline.set_linewidth(0.5)
    bar.set_label("Shared color scale", fontsize=9, labelpad=3)
    if paired:
        margin = 1.96 / width
        plot_paired_differences(
            fig.add_axes([margin, 1.00 / height, 1 - 2 * margin, panel_height / height]), wide
        )
        fig.text(0.5, 0.14 / height, note(wide), ha="center", fontsize=8.5, color="#334155")
    return fig


def plot_sphere_maps(fig, layout, ref, meta, values, titles, simulated):
    """Draw the Mollweide grid and return the image used by its shared color bar."""
    cols = layout.ncols
    lo = min(v.min() for v in values)
    hi = max(v.max() for v in values)
    norm = (
        Normalize(lo, hi)
        if simulated
        else SymLogNorm(max(np.std(ref["truth"]) * 0.1, 1e-12), vmin=lo, vmax=hi)
    )
    lon, lat, idx, mask = grid(ref, meta)
    for i, (v, label) in enumerate(zip(values, titles)):
        ax = fig.add_subplot(layout[i // cols, i % cols], projection="mollweide")
        z = v.reshape(lon.shape) if idx is None else v[idx]
        if mask is not None:
            z = np.ma.masked_where(mask, z)
        im = ax.pcolormesh(
            lon,
            lat,
            z,
            cmap="viridis" if simulated else "magma",
            norm=norm,
            shading="auto",
            rasterized=True,
        )
        ax.set_title(label, fontsize=9.5, pad=5)
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.grid(alpha=0.15)
        ax.spines["geo"].set_linewidth(0.6)
    return im


def write_benchmark_plots(root, pages, tasks, make_maps):
    """Save individual figures and the two benchmark collections."""
    out = root / "output"
    (out / "figures").mkdir(exist_ok=True)
    with (
        PdfPages(out / "comparisons.pdf") as book,
        PdfPages(out / "sphere_comparisons.pdf") as maps,
    ):
        for case, title, wide in pages:
            cid = case["case_id"]
            fig = plot_comparison(title, wide)
            book.savefig(fig)
            fig.savefig(out / "figures" / f"comparison_{cid}.pdf")
            plt.close(fig)
            if make_maps:
                fig = plot_combined_comparison(root, case, tasks, wide, title)
                if fig is not None:
                    maps.savefig(fig)
                    fig.savefig(out / "figures" / f"spheres_{cid}.pdf")
                    plt.close(fig)


# Reports from saved scores or a complete set of fresh fits


def plot_saved_comparisons(out, cases, delta, means):
    """Write one paired page per setting, using the report's supplied contrasts."""
    labels = {key: METHOD_STYLE[key][0] for key in METHOD_ORDER if key != "rrb"}
    with PdfPages(out / "paired_comparisons.pdf") as pdf:
        for cid in cases.index:
            d = delta.loc[cid, list(labels)].rename(columns=labels)
            fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
            for i, method in enumerate(d):
                v = d[method]
                ax.scatter(v, i + np.linspace(-0.16, 0.16, len(v)), s=10, color=".6")
                ax.errorbar(v.mean(), i, xerr=v.sem(), fmt="D", color="#154e76", capsize=3)
            ax.axvline(0, color="black", lw=0.7)
            ax.set_xscale("symlog", linthresh=max(means.at[cid, "rrb"] * 0.1, 1e-15))
            # Retain zero and thin labels in display space near the linear/log transition.
            lo, hi = ax.get_xlim()
            ticks = ax.get_xticks()
            transform = ax.xaxis.get_transform()
            x0, x1 = transform.transform([lo, hi])
            chosen = [0.0]
            for t in sorted(ticks, key=abs, reverse=True):
                if lo < t < hi and all(
                    abs(transform.transform([t])[0] - transform.transform([s])[0])
                    > 0.095 * (x1 - x0)
                    for s in chosen
                ):
                    chosen.append(t)
            ax.set_xticks(sorted(chosen))
            ax.set(
                yticks=range(len(d.columns)),
                yticklabels=d.columns,
                title=cid,
                xlabel="Comparator test MSE minus RR Boost. Diamonds show means and bars show ±1 MCSE.",
            )
            ax.tick_params(axis="y", labelright=True, right=True)
            ax.invert_yaxis()
            pdf.savefig(fig)
            plt.close(fig)


def plot_selected_learners(out, tree):
    """Use a local, seeded generator for the jitter in both learner-count plots."""
    rng = np.random.default_rng(20261215)
    for name, fields, subset in [
        ("overall", ["method"], tree),
        ("learning_rate", ["method", "learning_rate"], tree[tree.learning_rate.notna()]),
    ]:
        fig, ax = plt.subplots(figsize=(10, 7), layout="constrained")
        groups = list(subset.groupby(fields))
        ax.boxplot([v.n_estimators for _, v in groups], orientation="horizontal", showfliers=False)
        for i, (_, v) in enumerate(groups, 1):
            ax.scatter(
                v.n_estimators,
                i + rng.uniform(-0.12, 0.12, len(v)),
                s=4,
                alpha=0.22,
                color="#23658a",
            )
        ax.set_yticks(
            range(1, len(groups) + 1),
            [
                " ".join(str(v) for v in (g if isinstance(g, tuple) else (g,)))
                + f"   n={len(d)}, at 5,000={(d.n_estimators==5000).sum()}"
                for g, d in groups
            ],
        )
        ax.set_xscale("log")
        ax.set_xlabel("Selected learners")
        fig.savefig(out / f"selected_counts_{name}.pdf")
        plt.close(fig)


def plot_bias_variance(out, allrows):
    """Compare the three splitting rules at every fitted capacity."""
    with PdfPages(out / "bias_variance.pdf") as pdf:
        for (sig, rho), group in allrows.groupby(["signal", "noise_sd_ratio"]):
            fig, axes = plt.subplots(2, 4, figsize=(13, 5.7), layout="constrained")
            for row, model in enumerate(["Single tree", "RR Boost"]):
                current = group[group.model == model]
                for ax, (n, g) in zip(axes[row], current.groupby("n")):
                    capacity = sorted(g.L.unique())
                    labels = ["adapt", "balance", "balance4"]
                    for k, rule in enumerate(labels):
                        a = g[g.rule == rule].sort_values("L")
                        x = np.array([capacity.index(i) for i in a.L]) + (k - 1) * 0.27
                        # A signed correction can make squared bias slightly negative.
                        ax.bar(x, a.variance, 0.25, color=VARIANCE_COLOR)
                        ax.bar(x, a.squared_bias, 0.25, bottom=a.variance, color=BIAS_COLOR)
                        ax.scatter(x, a.mse, s=3, color="black")
                    ax.set_xticks(range(len(capacity)), capacity, fontsize=8, rotation=35)
                    ax.set_title(f"n = {n:,}", fontsize=10)
                    ax.grid(axis="y", alpha=0.15)
                    ax.set_ylim(bottom=0)
                    if ax == axes[row, 0]:
                        ax.set_ylabel(model + "\nTest MSE")
                    if row == 1:
                        ax.set_xlabel("Leaves per root")
            fig.suptitle(
                f"{sig}     ρ = {rho:g}     |     Left to right: adapt, balance, balance4     |     Blue: variance    Gold: squared bias    • total MSE",
                fontsize=11,
            )
            pdf.savefig(fig)
            plt.close(fig)


def plot_b3_shared_tree(out, summary, gains, interaction):
    """Plot the regional trajectories and paired interaction for the B3 diagnostic."""
    # Two MSE panels display the regional trajectories; the third shows the
    # primary paired interaction including one point for each independent design.
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.9), layout="constrained")
    stages = np.array([1, 5, 10])
    for ax, reg, title in zip(
        axes[:2],
        ["mixed", "single"],
        ["First leaf spans a jump", "First leaf has one signal level"],
    ):
        g = summary.xs(reg, level="region").loc[stages]
        for name, label, color, marker, offset in [
            ("fixed", "Fixed mesh", "#9b4723", "o", -0.10),
            ("rotated", "Rotate after stage 1", "#126b80", "s", 0.10),
        ]:
            ax.errorbar(
                stages + offset,
                g[name],
                yerr=g[name + "_mcse"],
                color=color,
                fmt=marker + "-",
                label=label,
                capsize=3,
                markersize=4,
                linewidth=1.6,
            )
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("Mean noiseless MSE")
        ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False, fontsize=8)
    ax = axes[2]
    ax.axhline(0, color=".4", lw=0.7)
    for stage in stages:
        z = gains.xs(stage, level="stage").mixed_minus_single
        ax.scatter(stage + np.linspace(-0.28, 0.28, len(z)), z, color="#657987", alpha=0.52, s=13)
    ax.errorbar(
        stages,
        interaction["mean"],
        yerr=interaction.paired_mcse,
        fmt="D-",
        color="#352e5c",
        capsize=4,
        lw=1.6,
        ms=5,
    )
    ax.set_title("Extra rotation gain in jump-spanning leaves", fontsize=10)
    ax.set_ylabel("Paired MSE gain, mixed minus single")
    for ax in axes:
        ax.set_xticks(stages)
        ax.set_xlim(0.4, 10.6)
        ax.set_xlabel("Boosting stage")
        ax.grid(axis="y", alpha=0.17)
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    fig.suptitle(
        "B3 at noise ratio 0.3   |   Shared first tree, 20 matched replications", fontsize=14
    )
    fig.savefig(out / "b3_shared_first_tree.pdf")
    fig.savefig(out / "b3_shared_first_tree.png", dpi=165)
    plt.close(fig)
