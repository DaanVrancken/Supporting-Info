from gpaw import GPAW
import ase

# Load data
path_scf = f"./energies_ED.gpw"    # Path to ground state file

# Define k-path
atoms = ase.io.read("POSCAR")
lat = atoms.cell.get_bravais_lattice()
print(lat.description())

path = atoms.cell.bandpath('GRSTUXYZ', density=10)
path.write('path.json')
print(path)

# Load SCF calculation
calc = GPAW(path_scf).fixed_density(
    nbands=64,  # Number of bands
    txt="bands.txt",
    eigensolver="dav",
    symmetry="off",
    kpts=path,
    convergence={'bands': 50}
)

# Compute bands and plot
bs = calc.band_structure()
bs.plot(filename='bandstructure.png', show=True, emin=0.0, emax=8.0)
