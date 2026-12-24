import numpy as np
from ase.io import read, write
from ase import Atoms
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS
from ase.optimize.bfgslinesearch import BFGSLineSearch
from ase.io.trajectory import Trajectory
from ase.calculators.mixing import SumCalculator
from ase.dft import monkhorst_pack
from gpaw import PW, GPAW, FermiDirac, Davidson, Mixer
from dftd3.ase import DFTD3
from ase.constraints import FixSymmetry
import os

# Helper functions
def get_calculator(settings: dict, d3: bool = False):
    """Create a GPAW calculator, optionally using D3 dispersion correction"""
    calc = GPAW(**settings)
    if d3:
        calc = SumCalculator([calc, DFTD3(method=settings['xc'], damping='d3bj')])
    return calc

def make_restart_callback(atoms, settings, d3, restart_file):
    """
    Returns a callback that saves a .gpw restart file after each ionic step
    and re-attaches a fresh calculator initialised from that restart file.
    """
    def callback():
        # Pull the *bare* GPAW calc out of a possible SumCalculator
        raw_calc = atoms.calc
        if isinstance(raw_calc, SumCalculator):
            gpaw_calc = next(c for c in raw_calc.calcs if isinstance(c, GPAW))
        else:
            gpaw_calc = raw_calc

        gpaw_calc.write(restart_file, mode='all')

        # Build a fresh calculator that reads the restart file
        restart_settings = {**settings, 'restart': restart_file}
        new_calc = get_calculator(restart_settings, d3=d3)
        
        atoms.calc = new_calc

    return callback

def opt_with_symmetry(
        atoms_in,
        calculator,
        settings: dict,
        d3: bool = False,
        fix_symmetry: bool = False,
        fix_volume: bool = False,
        hydrostatic_strain: bool = False,
        restart_file: str = 'restart.gpw'
    ):
    atoms = atoms_in.copy()
    atoms.calc = calculator
    
    if fix_symmetry:
        atoms.set_constraint([FixSymmetry(atoms)])
    
    ecf = FrechetCellFilter(atoms, hydrostatic_strain=hydrostatic_strain, constant_volume=fix_volume)
    opt = BFGS(ecf, logfile='bfgs.txt', restart='qn.json')

    def write_contcar():
        atoms.write('CONTCAR', format='vasp', direct=True)

    restart_callback = make_restart_callback(atoms, settings, d3, restart_file)

    # write_contcar first, then save restart so the new calc is ready for
    # the *next* force evaluation
    opt.attach(write_contcar, interval=1)
    
    opt.run(fmax=0.001)

    cell_diff = (atoms.cell.cellpar() / atoms_in.cell.cellpar() - 1.0) * 100
    print("Optimized Cell         :", atoms.cell.cellpar())
    print("Optimized Cell diff (%):", cell_diff)
    print("Scaled positions       :\n", atoms.get_scaled_positions())
    print(f"Epot after opt: {atoms.get_potential_energy()} eV")
    
    return atoms

# Initialize atoms object
atoms = read('POSCAR')

# Set magnetic moments
magmoms = np.zeros(len(atoms), float)
m = 1.2
magmoms[0] = m
magmoms[1] = -m
atoms.set_initial_magnetic_moments(magmoms)

# Calculator settings
settings = dict(
    txt='opt.txt',
    xc='PBE',
    parallel={'sl_auto': True},
    convergence={'energy': 1.0e-8, 'density': 1.0e-8, 'forces': 1.0e-4, 'eigenstates': 1.0e-7},
    mode=PW(800),
    eigensolver='rmm-diis',
    mixer=Mixer(0.1, 3, 50.0),
    kpts={'size': (7, 9, 3)},
    occupations=FermiDirac(0.01),
)

calc = get_calculator(settings, d3=True)

# Run optimization — pass settings + d3 flag so the callback can rebuild the calc
new = opt_with_symmetry(
    atoms, calc,
    settings=settings,
    d3=True,
    fix_symmetry=True,
    hydrostatic_strain=False,
    fix_volume = False
)
new.write('CONTCAR', format='vasp', direct=True)