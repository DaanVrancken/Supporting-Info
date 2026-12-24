#!/usr/bin/env python3
"""
Compute the DFT band structure along a high-symmetry path from a converged
GPAW ground-state file and save everything needed for plotting to an .npz.

Usage
-----
    python compute_bands.py --gpw energies.gpw --structure POSCAR

Output
------
    bands.npz  with keys
        dft_energies    (nspins, nkpts, nbands)  absolute eigenvalues [eV]
        dft_kcoords     (nkpts,)                 linear k-axis
        dft_kinks_x     (nspecial,)              k-axis positions of special points
        dft_kink_labels (nspecial,)              special-point labels
        ef              Fermi level of the ground-state calculation [eV]
    path.json   the ASE BandPath that was used (re-use it for the Wannier interpolation)

Optional: if you have Wannier-interpolated bands on the SAME k-path, pass
--wannier wannier_bands.npz (keys: wan_energies (nbands, nkpts), wan_kcoords,
wan_kinks_x) and they are merged into the output file.
"""
import argparse

import numpy as np
import ase.io
from gpaw import GPAW


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpw", required=True, help="converged ground-state .gpw file")
    p.add_argument("--structure", default="POSCAR", help="structure file readable by ASE")
    p.add_argument("--path", default="GRSTUXYZ", help="high-symmetry path string")
    p.add_argument("--density", type=float, default=10, help="k-point density along the path")
    p.add_argument("--nbands", type=int, default=64, help="number of bands to compute")
    p.add_argument("--converge-bands", type=int, default=50,
                   help="number of bands that must be converged")
    p.add_argument("--out", default="bands.npz", help="output npz file")
    p.add_argument("--wannier", default=None,
                   help="optional npz with Wannier bands on the same path")
    p.add_argument("--quick-plot", action="store_true",
                   help="also write a quick bandstructure.png with ASE")
    return p.parse_args()


def main():
    args = parse_args()

    atoms = ase.io.read(args.structure)
    print(atoms.cell.get_bravais_lattice().description())

    path = atoms.cell.bandpath(args.path, density=args.density)
    path.write("path.json")
    print(path)

    # Fermi level of the self-consistent calculation (the reference for plotting)
    scf = GPAW(args.gpw, txt=None)
    ef = float(scf.get_fermi_level())

    # Non-self-consistent bands along the path
    calc = scf.fixed_density(
        nbands=args.nbands,
        txt="bands.txt",
        eigensolver="dav",
        symmetry="off",
        kpts=path,
        convergence={"bands": args.converge_bands},
    )
    bs = calc.band_structure()

    if args.quick_plot:
        bs.plot(filename="bandstructure.png", show=False, emin=0.0, emax=8.0)

    x, kinks_x, labels = path.get_linear_kpoint_axis()
    out = dict(
        dft_energies=np.asarray(bs.energies),   # (nspins, nkpts, nbands)
        dft_kcoords=np.asarray(x),
        dft_kinks_x=np.asarray(kinks_x),
        dft_kink_labels=np.array(labels, dtype=str),
        ef=ef,
    )

    if args.wannier is not None:
        w = np.load(args.wannier)
        for key in ("wan_energies", "wan_kcoords", "wan_kinks_x"):
            out[key] = w[key]

    np.savez(args.out, **out)
    print(f"Saved bands to {args.out}")


if __name__ == "__main__":
    main()
