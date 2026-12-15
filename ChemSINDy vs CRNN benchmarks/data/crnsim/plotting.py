"""
    Plotting routines for CRNSim.
    Consumes the data dictionary returned by simulation.sim_crn.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import LogNorm
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter

# MEAN family — blue (base = FLCA, lighter = SSA)
COL_FLCA_MEAN   = "#2E5E8C"  # Steel blue (deep)
COL_SSA_MEAN    = "#8FB4D6"  # Powder blue (light)

# MEDIAN family — teal/green (base = FLCA, lighter = SSA)
COL_FLCA_MEDIAN = "#2F7D6D"  # Pine teal (deep)
COL_SSA_MEDIAN  = "#8CC4B4"  # Sage teal (light)

# Single-series methods
COL_MF          = "#6E7B4E"  # Olive green 
COL_MOMENTS     = "#A64B6E"  # Rose / raspberry 
COL_SSA         = "#C9A227"  # Goldenrod (warm accent, pops on gray cmap)

def _add_ca_colorbar(fig, cax, cmap):
    """
    Add a colourbar to cax, labelled for the CA spectrum.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure to which the colourbar belongs.
    cax : matplotlib.axes.Axes
        The dedicated axes for the colourbar.
    cmap : str or matplotlib.colors.Colormap
        The colourmap used for the CA spectrum (must match the one
        passed to plot_crn as ca_cmap).
    """
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=mcolors.Normalize(0, 1))
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label("CA spectrum (log scale)", fontsize=11)

def _add_flux_colorbar(fig, cax, cmap, flux):
    """
    Add a colourbar to cax, labelled for the flux attractor.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure to which the colourbar belongs.
    cax : matplotlib.axes.Axes
        The dedicated axes for the colourbar.
    cmap : str or matplotlib.colors.Colormap
        The colourmap used for the flux attractor.
    flux : str
        "in" or "out", used in the label.
    """
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=mcolors.Normalize(0, 1))
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label(f"Flux attractor ({flux})", fontsize=11)

def _build_legend(mf_res, ca_res, ssa_res, mom_res, stat_lines,
                  show_paths=True):
    """
    Build the list of legend handles based on which results are present.
    Only line-based entries are included; the flux attractor is shown
    in its own colourbar and is not represented in the legend.

    Parameters
    ----------
    mf_res, ca_res, ssa_res, mom_res : dict or None
        The result dicts returned by sim_crn, or None if that method
        was not run.
    stat_lines : bool
        Whether FLCA/SSA mean and median lines were drawn.
    show_paths : bool
        If True, include the "SSA paths" entry. Set to False in plots
        that do not draw individual trajectories (e.g. plot_crn_SSAstats).

    Returns
    -------
    list of matplotlib.lines.Line2D
        Handles to pass to axes.legend or fig.legend.
    """
    legend_elements = []
    if ssa_res is not None and show_paths:
        legend_elements.append(Line2D([0], [0], color=COL_SSA,
                                      lw=1.0, label="SSA paths"))
    if ca_res is not None and stat_lines:
        legend_elements.append(Line2D([0], [0], color=COL_FLCA_MEAN,
                                      lw=1.2, label="FLCA mean"))
    if ssa_res is not None and stat_lines:
        legend_elements.append(Line2D([0], [0], color=COL_SSA_MEAN,
                                      lw=1.0, ls="--", label="SSA ensemble mean"))
    if ca_res is not None and stat_lines:
        legend_elements.append(Line2D([0], [0], color=COL_FLCA_MEDIAN,
                                      lw=1.2, label="FLCA median"))
    if ssa_res is not None and stat_lines:
        legend_elements.append(Line2D([0], [0], color=COL_SSA_MEDIAN,
                                      lw=1.0, ls="--", label="SSA ensemble median"))
    if mf_res is not None:
        legend_elements.append(Line2D([0], [0], color=COL_MF,
                                      lw=1.0, ls=":", label="Mean-field"))
    if mom_res is not None:
        legend_elements.append(Line2D([0], [0], color=COL_MOMENTS,
                                      lw=1.0, ls="-.", label="Moment closure"))
    return legend_elements

def plot_crn(data, species_idx=[0, 1], title_str="comp_plot",
             stat_lines=True,
             ca_vmin=1e-7, ca_cmap="gray", ca_alpha=1.0,
             flux=None, flux_cmap="hot", flux_alpha=0.5,
             chunk_size=2000):
    """
    Generate the multi-panel FLCA/SSA/Mean-field comparison plot.

    Parameters
    ----------
    data : dict
        The data dict returned by sim_crn.
    species_idx : list of int
        The species indices to plot (one row per species).
    title_str : str
        The title of the figure, also used as the output filename.
    stat_lines : bool
        If True, overlay FLCA/SSA mean and median lines.
    ca_vmin : float
        Lower clip value for the CA spectrum (log scale).
    ca_cmap : str or matplotlib.colors.Colormap
        Colourmap for the CA spectrum heatmap. Default is "gray", which
        leaves the coloured overlay lines (SSA, mean-field, etc.)
        clearly visible on top.
    ca_alpha : float
        Opacity of the CA overlay. Default 1.0.
    flux : str or None
        If "in" or "out", overlay the corresponding flux attractor
        from data["flux_res"] as a hot colourmap on top of the CA
        spectrum. The flux array must be present in the data dict,
        i.e. "Flux" must have been passed to sim_crn.
    flux_cmap : str or matplotlib.colors.Colormap
        Colourmap for the flux attractor. Default is "hot".
    flux_alpha : float
        Opacity of the flux overlay. Default 0.5.
    chunk_size : int
        Number of frames to render at once, to avoid matplotlib timeouts
        on large spectra.
    """
    crn = data["crn"]
    N_total = data["N_total"]
    n_ssa = data["n_ssa"]
    dt = data["dt"]
    t_grid = data["t_grid"]
    n_steps = len(t_grid) - 1

    mf_res = data.get("mf_res")
    mom_res = data.get("mom_res")
    ca_res = data.get("ca_res")
    ssa_res = data.get("ssa_res")
    flux_res = data.get("flux_res")

    # Validate that the flux overlay was requested correctly
    if flux is not None and flux_res is None:
        raise ValueError(
            f"flux={flux!r} was requested, but data['flux_res'] is "
            f"missing. Run sim_crn with methods including 'Flux'."
        )
    if flux is not None and flux not in ("in", "out"):
        raise ValueError(f"flux must be 'in', 'out', or None, got {flux!r}.")

    n_species = len(species_idx)

    # Column configuration: three columns if SSA is available, otherwise one
    if ssa_res is not None:
        n_configs = [1, n_ssa // 10, n_ssa]
        n_cols = 3
    else:
        n_configs = [1]
        n_cols = 1

    # Number of colourbar slots on the right margin
    n_cbar = 0
    if ca_res is not None:
        n_cbar += 1
    if flux_res is not None and flux is not None:
        n_cbar += 1
    n_cbar = max(n_cbar, 1)

    print("Plotting...")
    fig = plt.figure(figsize=(7 * n_cols, 5 * n_species))
    width_ratios = [1] * n_cols + [0.05] * n_cbar
    gs = GridSpec(n_species, n_cols + n_cbar, figure=fig,
                  width_ratios=width_ratios,
                  wspace=0.5, hspace=0.3)

    axes = np.array([[fig.add_subplot(gs[r, c]) for c in range(n_cols)]
                     for r in range(n_species)])
    if n_species == 1 and n_cols == 1:
        axes = axes.reshape(1, 1)

    cbar_axes = []
    for i in range(n_cbar):
        cbar_axes.append(fig.add_subplot(gs[:, n_cols + i]))

    steps_axis = np.arange(n_steps + 1)

    for row, sp_idx in enumerate(species_idx):
        sp_name = crn.species[sp_idx]

        for col, n_paths in enumerate(n_configs):
            ax = axes[row, col]

            if ssa_res is not None:
                label = f"{n_paths} SSA path" + ("" if n_paths == 1 else "s")
            else:
                label = "CA spectrum"

            # Flux attractor, drawn first so it sits under the CA
            # spectrum and the coloured overlay lines.
            if flux_res is not None and flux is not None:
                key = "F_in" if flux == "in" else "F_out"
                flux_slice = flux_res[key][sp_idx, :, :]
                fvmax = max(flux_slice.max(), 1e-12)
                ax.imshow(flux_slice, cmap=flux_cmap,
                          norm=mcolors.Normalize(0, fvmax),
                          origin="lower", aspect="auto", alpha=flux_alpha,
                          extent=[0, n_steps, 0, N_total],
                          rasterized=True)

            # CA spectrum as a heatmap (rendered in chunks).
            if ca_res is not None:
                ca_slice = np.clip(ca_res["ca_1d"][sp_idx, :, :], ca_vmin, None)
                vmax = ca_slice.max()
                for start in range(0, n_steps + 1, chunk_size):
                    end = min(start + chunk_size, n_steps + 1)
                    ax.imshow(ca_slice[:, start:end], cmap=ca_cmap,
                              norm=LogNorm(vmin=ca_vmin, vmax=vmax),
                              origin="lower", aspect="auto", alpha=ca_alpha,
                              extent=[start, end, 0, N_total],
                              rasterized=True)

            # SSA trajectories as step functions
            if ssa_res is not None:
                alpha = 1.0 if n_paths == 1 else (0.7 if n_paths <= 20 else 0.2)
                lw    = 1.5 if n_paths == 1 else (0.7 if n_paths <= 20 else 0.2)
                for k in range(min(n_paths, n_ssa)):
                    traj_t = ssa_res["times"][k]
                    traj_s = ssa_res["states"][k]
                    ax.step(traj_t / dt, traj_s[:, sp_idx], where="post",
                            color=COL_SSA, lw=lw, alpha=alpha)

            # Statistic lines (FLCA and SSA means/medians)
            if stat_lines:
                if ca_res is not None:
                    ax.plot(steps_axis, ca_res["mean"][:, sp_idx],
                            color=COL_FLCA_MEAN, lw=1.2, label="FLCA mean")
                    ax.plot(steps_axis, ca_res["median"][:, sp_idx],
                            color=COL_FLCA_MEDIAN, lw=1.2, label="FLCA median")
                if ssa_res is not None:
                    ax.plot(steps_axis, ssa_res["mean"][:, sp_idx],
                            color=COL_SSA_MEAN, lw=1.0, ls="--", label="SSA ensemble mean")
                    ax.plot(steps_axis, ssa_res["median"][:, sp_idx],
                            color=COL_SSA_MEDIAN, lw=1.0, ls="--", label="SSA ensemble median")

            # Mean-field and moment-closure curves
            if mf_res is not None:
                ax.plot(t_grid / dt, mf_res["traj"][sp_idx],
                        color=COL_MF, lw=1.0, ls=":",
                        label="Mean-field")
            if mom_res is not None:
                ax.plot(t_grid / dt, mom_res["traj"][sp_idx],
                        color=COL_MOMENTS, lw=1.0, ls="-.",
                        label="Moment closure")

            ax.set_xlim(0, n_steps)
            ax.set_ylim(0, N_total)
            ax.set_xlabel("step (t / dt)")
            ax.set_ylabel(f"$n_{{{sp_name}}}$")
            ax.set_title(f"{sp_name} — {label}")

            formatter = ScalarFormatter(useMathText=True)
            formatter.set_scientific(True)
            formatter.set_powerlimits((-2, 3))
            ax.xaxis.set_major_formatter(formatter)
            ax.xaxis.get_offset_text().set_fontsize(9)

    # Colourbars, in order: CA first (if present), then flux (if present)
    slot = 0
    if ca_res is not None:
        _add_ca_colorbar(fig, cbar_axes[slot], ca_cmap)
        slot += 1
    if flux_res is not None and flux is not None:
        _add_flux_colorbar(fig, cbar_axes[slot], flux_cmap, flux)
        slot += 1

    # plot_crn keeps the horizontal single-line legend below the panels.
    legend_elements = _build_legend(
        mf_res, ca_res, ssa_res, mom_res, stat_lines, show_paths=True,
    )
    if legend_elements:
        fig.legend(handles=legend_elements, loc="lower center",
                   ncol=len(legend_elements),
                   bbox_to_anchor=(0.5, 0.02),
                   fontsize=9, facecolor="#222", labelcolor="white",
                   framealpha=0.9)

    fig.subplots_adjust(bottom=0.15, top=0.9)

    try:
        fig.savefig(f"{title_str}.pdf", dpi=200)
    except Exception as e:
        print(f"PDF save failed ({e}); saving PNG instead.")
        fig.savefig(f"{title_str}.png", dpi=200)

    plt.show()
    plt.close(fig)

def plot_crn_SSAstats(data, species_idx=[0, 1], title_str="ssa_stats",
                      stat_lines=True,
                      ca_vmin=1e-7, ca_cmap="gray", ca_alpha=1.0,
                      flux=None, flux_cmap="hot", flux_alpha=0.5,
                      chunk_size=2000):
    """
    Generate a single-column summary plot of SSA statistics against FLCA,
    flux, mean-field, and moment-closure results.

    Unlike plot_crn, this function does not draw individual SSA paths
    or the ensemble columns. Each species gets a single panel showing
    only the summary statistics (mean and median, if stat_lines=True),
    together with the FLCA heatmap, the flux attractor overlay, and the
    mean-field and moment-closure curves.

    Parameters
    ----------
    data : dict
        The data dict returned by sim_crn.
    species_idx : list of int
        The species indices to plot (one row per species).
    title_str : str
        The title of the figure, also used as the output filename.
    stat_lines : bool
        If True, overlay the mean and median lines (FLCA and SSA).
    ca_vmin : float
        Lower clip value for the CA spectrum (log scale).
    ca_cmap : str or matplotlib.colors.Colormap
        Colourmap for the CA spectrum heatmap.
    ca_alpha : float
        Opacity of the CA overlay. Default 1.0.
    flux : str or None
        If "in" or "out", overlay the corresponding flux attractor from
        data["flux_res"]. Requires "Flux" in the sim_crn methods.
    flux_cmap : str or matplotlib.colors.Colormap
        Colourmap for the flux attractor. Default "hot".
    flux_alpha : float
        Opacity of the flux overlay. Default 0.5.
    chunk_size : int
        Number of frames to render at once, to avoid matplotlib timeouts
        on large spectra.
    """
    crn = data["crn"]
    N_total = data["N_total"]
    dt = data["dt"]
    t_grid = data["t_grid"]
    n_steps = len(t_grid) - 1

    mf_res = data.get("mf_res")
    mom_res = data.get("mom_res")
    ca_res = data.get("ca_res")
    ssa_res = data.get("ssa_res")
    flux_res = data.get("flux_res")

    # Validate that the flux overlay was requested correctly
    if flux is not None and flux_res is None:
        raise ValueError(
            f"flux={flux!r} was requested, but data['flux_res'] is "
            f"missing. Run sim_crn with methods including 'Flux'."
        )
    if flux is not None and flux not in ("in", "out"):
        raise ValueError(f"flux must be 'in', 'out', or None, got {flux!r}.")

    n_species = len(species_idx)

    # Number of colourbar slots on the right margin
    n_cbar = 0
    if ca_res is not None:
        n_cbar += 1
    if flux_res is not None and flux is not None:
        n_cbar += 1
    n_cbar = max(n_cbar, 1)

    print("Plotting...")
    fig = plt.figure(figsize=(7, 5 * n_species))
    width_ratios = [1] + [0.05] * n_cbar
    gs = GridSpec(n_species, 1 + n_cbar, figure=fig,
                  width_ratios=width_ratios,
                  wspace=0.5, hspace=0.3)

    axes = np.array([[fig.add_subplot(gs[r, 0])] for r in range(n_species)])
    if n_species == 1:
        axes = axes.reshape(1, 1)

    cbar_axes = []
    for i in range(n_cbar):
        cbar_axes.append(fig.add_subplot(gs[:, 1 + i]))

    steps_axis = np.arange(n_steps + 1)

    for row, sp_idx in enumerate(species_idx):
        sp_name = crn.species[sp_idx]
        ax = axes[row, 0]

        # Flux attractor, drawn first so it sits under the CA spectrum
        # and the coloured overlay lines.
        if flux_res is not None and flux is not None:
            key = "F_in" if flux == "in" else "F_out"
            flux_slice = flux_res[key][sp_idx, :, :]
            fvmax = max(flux_slice.max(), 1e-12)
            ax.imshow(flux_slice, cmap=flux_cmap,
                      norm=mcolors.Normalize(0, fvmax),
                      origin="lower", aspect="auto", alpha=flux_alpha,
                      extent=[0, n_steps, 0, N_total],
                      rasterized=True)

        # CA spectrum as a heatmap (rendered in chunks).
        if ca_res is not None:
            ca_slice = np.clip(ca_res["ca_1d"][sp_idx, :, :], ca_vmin, None)
            vmax = ca_slice.max()
            for start in range(0, n_steps + 1, chunk_size):
                end = min(start + chunk_size, n_steps + 1)
                ax.imshow(ca_slice[:, start:end], cmap=ca_cmap,
                          norm=LogNorm(vmin=ca_vmin, vmax=vmax),
                          origin="lower", aspect="auto", alpha=ca_alpha,
                          extent=[start, end, 0, N_total],
                          rasterized=True)

        # Statistic lines (FLCA and SSA means/medians). No individual
        # SSA trajectories are drawn in this plot.
        if stat_lines:
            if ca_res is not None:
                ax.plot(steps_axis, ca_res["mean"][:, sp_idx],
                        color=COL_FLCA_MEAN, lw=1.2, label="FLCA mean")
                ax.plot(steps_axis, ca_res["median"][:, sp_idx],
                        color=COL_FLCA_MEDIAN, lw=1.2, label="FLCA median")
            if ssa_res is not None:
                ax.plot(steps_axis, ssa_res["mean"][:, sp_idx],
                        color=COL_SSA_MEAN, lw=1.0, ls="--", label="SSA ensemble mean")
                ax.plot(steps_axis, ssa_res["median"][:, sp_idx],
                        color=COL_SSA_MEDIAN, lw=1.0, ls="--", label="SSA median")

        # Mean-field and moment-closure curves
        if mf_res is not None:
            ax.plot(t_grid / dt, mf_res["traj"][sp_idx],
                    color=COL_MF, lw=1.0, ls=":",
                    label="Mean-field")
        if mom_res is not None:
            ax.plot(t_grid / dt, mom_res["traj"][sp_idx],
                    color=COL_MOMENTS, lw=1.0, ls="-.",
                    label="Moment closure")

        ax.set_xlim(0, n_steps)
        ax.set_ylim(0, N_total)
        ax.set_xlabel("step (t / dt)")
        ax.set_ylabel(f"$n_{{{sp_name}}}$")
        ax.set_title(f"{sp_name} — SSA statistics")

        formatter = ScalarFormatter(useMathText=True)
        formatter.set_scientific(True)
        formatter.set_powerlimits((-2, 3))
        ax.xaxis.set_major_formatter(formatter)
        ax.xaxis.get_offset_text().set_fontsize(9)

    # Colourbars, in order: CA first (if present), then flux (if present)
    slot = 0
    if ca_res is not None:
        _add_ca_colorbar(fig, cbar_axes[slot], ca_cmap)
        slot += 1
    if flux_res is not None and flux is not None:
        _add_flux_colorbar(fig, cbar_axes[slot], flux_cmap, flux)
        slot += 1

    # plot_crn_SSAstats uses the boxed in-panel legend, without the
    # "SSA paths" entry (no individual trajectories are drawn).
    legend_elements = _build_legend(
        mf_res, ca_res, ssa_res, mom_res, stat_lines, show_paths=False,
    )
    if legend_elements:
        axes[0, 0].legend(handles=legend_elements, loc="upper right",
                          fontsize=8, facecolor="#222", labelcolor="white",
                          framealpha=0.9)

    fig.subplots_adjust(bottom=0.1, top=0.9)

    try:
        fig.savefig(f"{title_str}_stats.pdf", dpi=200)
    except Exception as e:
        print(f"PDF save failed ({e}); saving PNG instead.")
        fig.savefig(f"{title_str}_stats.png", dpi=200)

    plt.show()
    plt.close(fig)