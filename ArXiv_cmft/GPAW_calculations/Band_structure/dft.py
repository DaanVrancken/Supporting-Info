import ase
import numpy as np
import sys
from gpaw import GPAW, FermiDirac, PW, Mixer, Davidson

# --- 0. Parameters ---
# Usage: python dft.py <nkx> <nky> <nkz> <ecut> <bands> <spinpol>
#   nkx, nky, nkz: number of k-points along x, y, z for the Brillouin-zone sampling
#   ecut: plane-wave energy cutoff in eV
#   bands: number of bands to include in the DFT calculation
#   spinpol: whether to perform a spin-polarized calculation (True or False)
kpts = (int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
ecut = int(sys.argv[4])
bands = int(sys.argv[5])
spinpol = sys.argv[6] == "True"

# --- 1. Load structure from POSCAR ---
struct = ase.io.read("POSCAR")

if spinpol:
    magmoms = np.zeros(10, float) 
    m = 1.3
    magmoms[0] = m
    magmoms[1] = -m
    struct.set_initial_magnetic_moments(magmoms)

# --- 2. Set up GPAW calculator ---
params = dict(
    mode=PW(ecut),
    nbands=bands,
    mixer=Mixer(0.04, 6, 100),
    xc="PBE",
    kpts=kpts,
    occupations=FermiDirac(0.01),
    spinpol=spinpol,
    txt="log_scf.txt",
    eigensolver=Davidson(8),
    convergence={"bands": bands},
    parallel={"domain": 1},
    symmetry={"point_group": True, "time_reversal": True},
    maxiter=600,
)
calc = GPAW(**params)

# Attach calculator and compute ground state
struct.calc = calc
energy = struct.get_potential_energy()
ef = calc.get_fermi_level()
calc.write("energies.gpw", mode="all")

# --- 3. Exact diagonalization ---
calc.new(
    nbands=bands,
    convergence={'bands': bands},
    eigensolver='rmm-diis',
    txt="log_ed.txt",
)

calc.diagonalize_full_hamiltonian()
calc.write("energies_ED.gpw", mode="all")