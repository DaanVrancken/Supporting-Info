#!/usr/bin/env python3
"""
Combined band structure (left) and projected DOS (right) figure.

Inputs
------
    --gpw    converged GPAW ground-state file (used for the DOS / PDOS)
    --bands  npz written by compute_bands.py (DFT bands, optionally Wannier bands)

Usage
-----
    python plot_bands_dos.py --gpw energies.gpw --bands bands.npz --out bandstructure_dos.pdf

Notes on the PDOS
-----------------
GPAW's PDOS is a projection onto PAW projector functions inside each atom's
augmentation sphere. The spheres overlap, so the sum of all PDOS curves is not
equal to the total DOS, and weight on cations such as Li can be tail weight of
the neighbouring anion states. Treat the PDOS as qualitative.
"""
import argparse

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from gpaw import GPAW

# ─── Style ────────────────────────────────────────────────────────────────────

base_linewidth = 0.75                      # scales all line widths
wan_linewidth = base_linewidth * 2.0
fermi_linewidth = base_linewidth * 0.9
dos_linewidth = base_linewidth * 1.2

# Figure width in mm (single-column width in the manuscript); fixed aspect ratio
fig_width_mm = 64.0
aspect = 3.0 / 4.2
fig_width_in = fig_width_mm / 25.4
fig_height_in = fig_width_in * aspect

fontsize = 8          # axis labels
tick_fontsize = 6     # tick labels and legends
mpl.rcParams.update({
    'font.size': fontsize,
    'axes.labelsize': fontsize,
    'xtick.labelsize': tick_fontsize,
    'ytick.labelsize': tick_fontsize,
    'legend.fontsize': tick_fontsize,
    'axes.linewidth': fermi_linewidth,
    'xtick.major.width': fermi_linewidth,
    'xtick.minor.width': fermi_linewidth,
    'ytick.major.width': fermi_linewidth,
    'ytick.minor.width': fermi_linewidth,
    'mathtext.fontset': 'cm',
    'pdf.fonttype': 42,
})

cu_color = (217 / 255, 154 / 255, 43 / 255)   # copper
li_color = (101 / 255, 84 / 255, 192 / 255)   # purple
o_color = (181 / 255, 31 / 255, 69 / 255)     # deep red
cu_linestyle = 'solid'
o_linestyle = '--'
li_linestyle = (0, (3, 1, 1, 1))

# Real-harmonic ordering of the l=2 (d) channel in GPAW
D_ORBITALS = {0: 'xy', 1: 'yz', 2: 'z^2', 3: 'xz', 4: 'x^2-y^2'}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpw", required=True, help="ground-state .gpw file")
    p.add_argument("--bands", required=True, help="npz file from compute_bands.py")
    p.add_argument("--out", default="bandstructure_dos.pdf", help="output figure")
    p.add_argument("--emin", type=float, default=-3.0, help="lower energy limit [eV]")
    p.add_argument("--emax", type=float, default=3.0, help="upper energy limit [eV]")
    p.add_argument("--dos-xmax", type=float, default=10.0, help="upper DOS axis limit")
    p.add_argument("--dos-width", type=float, default=0.1, help="Gaussian broadening [eV]")
    p.add_argument("--dos-npoints", type=int, default=1000, help="number of energy points")
    p.add_argument("--cu-m", type=int, default=1,
                   help="m index of the Cu d orbital to plot (0..4, see D_ORBITALS); "
                        "use -1 to sum all five d orbitals")
    p.add_argument("--show", action="store_true", help="open an interactive window")
    return p.parse_args()


def prettify(label):
    return label.replace('G', 'Γ')


def main():
    args = parse_args()
    emin, emax = args.emin, args.emax
    cu_m = None if args.cu_m < 0 else args.cu_m

    # ─── Load bands ───────────────────────────────────────────────────────────
    data = np.load(args.bands, allow_pickle=True)
    dft_energies = data["dft_energies"]        # (nspins, nkpts, nbands)
    dft_kcoords = data["dft_kcoords"]
    dft_kinks_x = data["dft_kinks_x"]
    dft_kink_labels = list(data["dft_kink_labels"])
    ef = float(data["ef"])
    has_wannier = all(k in data.files for k in ("wan_energies", "wan_kcoords"))
    if has_wannier:
        wan_energies = data["wan_energies"]    # (nbands, nkpts)
        wan_kcoords = data["wan_kcoords"]

    # ─── Load ground state and build atom index lists from the calculation ───
    calc = GPAW(args.gpw, txt=None)
    symbols = calc.get_atoms().get_chemical_symbols()
    idx = {s: [i for i, x in enumerate(symbols) if x == s] for s in set(symbols)}
    for s in ("Cu", "Li", "O"):
        if s not in idx:
            raise SystemExit(f"No {s} atoms found in {args.gpw}: {symbols}")
    cu_indices, li_indices, o_indices = idx["Cu"], idx["Li"], idx["O"]
    print("Cu atom indices:", cu_indices)
    print("Li atom indices:", li_indices)
    print("O  atom indices:", o_indices)

    ef_calc = float(calc.get_fermi_level())
    if abs(ef_calc - ef) > 1e-3:
        print(f"WARNING: Fermi level in {args.gpw} ({ef_calc:.4f} eV) differs from "
              f"the one stored with the bands ({ef:.4f} eV)")

    # ─── PDOS ─────────────────────────────────────────────────────────────────
    dos = calc.dos()          # energies are relative to the Fermi level
    dos_energies = np.linspace(emin, emax, args.dos_npoints)
    nspins = calc.get_number_of_spins()

    def summed_pdos(atom_list, ls, spin, m=None):
        """Sum raw_pdos over atoms and angular momenta ls (optionally one m)."""
        total = np.zeros_like(dos_energies)
        for a in atom_list:
            for l in ls:
                kw = dict(a=a, l=l, spin=spin, width=args.dos_width)
                if m is not None:
                    kw['m'] = m
                total += dos.raw_pdos(dos_energies, **kw)
        return total

    # ─── Figure ───────────────────────────────────────────────────────────────
    fig, (ax_bands, ax_dos) = plt.subplots(
        1, 2, figsize=(fig_width_in, fig_height_in), sharey=True,
        gridspec_kw={'width_ratios': [2.4, 1]},
        layout='constrained',
    )
    fig.get_layout_engine().set(w_pad=1 / 72, h_pad=1 / 72, wspace=0.02)

    # DFT bands
    nspins_b, _, nbands_dft = dft_energies.shape
    for spin in range(nspins_b):
        ls = '-' if spin == 0 else '--'
        for band_idx in range(nbands_dft):
            e = dft_energies[spin, :, band_idx] - ef
            if ((e >= emin - 0.5) & (e <= emax + 0.5)).any():   # skip far-away bands
                ax_bands.plot(dft_kcoords, e, color='black', lw=base_linewidth, ls=ls,
                              label='DFT' if (spin == 0 and band_idx == 0) else None)

    # Wannier bands (only if present in the npz)
    if has_wannier:
        for band_idx in range(wan_energies.shape[0]):
            e = wan_energies[band_idx] - ef
            if ((e >= emin - 0.5) & (e <= emax + 0.5)).any():
                ax_bands.plot(wan_kcoords, e, color='tab:red', lw=wan_linewidth, ls=':',
                              label='MLWF' if band_idx == 0 else None)

    # Fermi level and high-symmetry lines
    ax_bands.axhline(0, color='#6B7280', lw=fermi_linewidth, ls=':', zorder=0)
    for x_pos in dft_kinks_x:
        if np.isclose(x_pos, dft_kcoords[0]) or np.isclose(x_pos, dft_kcoords[-1]):
            continue    # first/last point coincide with the frame
        ax_bands.axvline(x_pos, color='#6B7280', lw=base_linewidth, ls='-', zorder=0)

    ax_bands.set_xticks(dft_kinks_x)
    ax_bands.set_xticklabels([prettify(l) for l in dft_kink_labels])
    ax_bands.set_xlim(dft_kcoords[0], dft_kcoords[-1])
    ax_bands.set_ylim(emin, emax)
    ax_bands.set_ylabel(r'$E - E_\mathrm{F}$ [eV]')
    ax_bands.yaxis.set_minor_locator(ticker.AutoMinorLocator(2))
    ax_bands.tick_params(axis='y', which='both', direction='in', right=False)
    ax_bands.minorticks_on()
    ax_bands.tick_params(axis='x', which='both', length=0)

    legend_kw = dict(frameon=True, edgecolor='black', borderpad=0.3,
                     handlelength=1.2, handletextpad=0.4, labelspacing=0.2,
                     fontsize=tick_fontsize)
    handles, labels_leg = ax_bands.get_legend_handles_labels()
    by_label = dict(zip(labels_leg, handles))
    ax_bands.legend(by_label.values(), by_label.keys(), loc='upper right', **legend_kw)

    # DOS panel (energy on the shared y-axis)
    if cu_m is None:
        cu_label = 'Cu 3d'
    else:
        cu_label = r'Cu 3d$_\mathregular{%s}$' % D_ORBITALS[cu_m].replace('^2', '²')
    cu_ls, o_ls, li_ls = [2], [1], [0, 1]       # Cu d, O p, Li s+p

    spin_list = [(0, 1), (1, -1)] if nspins == 2 else [(None, 1)]
    for k, (spin, sign) in enumerate(spin_list):
        first = (k == 0)
        total = sign * dos.raw_dos(dos_energies, spin=spin, width=args.dos_width)
        cu_d = sign * summed_pdos(cu_indices, cu_ls, spin, m=cu_m)
        o_p = sign * summed_pdos(o_indices, o_ls, spin)
        li_sp = sign * summed_pdos(li_indices, li_ls, spin)

        ax_dos.fill_betweenx(dos_energies, total, color='lightgrey',
                             label='Total' if first else None, zorder=0)
        ax_dos.plot(li_sp, dos_energies, color=li_color, lw=dos_linewidth,
                    ls=li_linestyle, label='Li s+p' if first else None)
        ax_dos.plot(o_p, dos_energies, color=o_color, lw=dos_linewidth,
                    ls=o_linestyle, label='O 2p' if first else None)
        ax_dos.plot(cu_d, dos_energies, color=cu_color, lw=dos_linewidth,
                    ls=cu_linestyle, label=cu_label if first else None)

    if nspins == 2:
        ax_dos.axvline(0, color='k', lw=base_linewidth)
        ax_dos.set_xlim(-args.dos_xmax, args.dos_xmax)
    else:
        ax_dos.set_xlim(0.0, args.dos_xmax)

    ax_dos.axhline(0, color='#6B7280', lw=fermi_linewidth, ls=':', zorder=0)
    ax_dos.set_xlabel('DOS')
    ax_dos.set_ylim(emin, emax)
    ax_dos.tick_params(axis='y', which='both', left=True, labelleft=False, direction='in')
    ax_dos.tick_params(axis='x', which='both', direction='in')
    ax_dos.legend(loc='upper center', **legend_kw)

    # No bbox_inches='tight': the PDF keeps exactly the requested figure width.
    fig.savefig(args.out)
    print(f"Saved combined figure to {args.out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
