import numpy as np
import sire as sr
from sire.legacy.IO import createChlorineIon

from loch import GCMCSampler


def test_perturbable_water_excluded(water_box):
    """
    A perturbable water, e.g. an alchemical ion, isn't a GCMC water.
    """
    mols = water_box[0].clone()
    num_waters = len(mols["water"].molecules())
    num_ghosts = 4

    # Convert a water to an alchemical ion.
    water = mols["water"].molecules()[5]
    ion = createChlorineIon(water["element O"].coordinates(), "tip3p")
    ion = sr.morph.merge(water, ion, map={"as_new_molecule": False})
    mols.update(sr.morph.link_to_reference(ion))

    template = mols["water and not property is_perturbable"][0]
    system, water_indices, water_residues = GCMCSampler._prepare_system(
        mols, template, np.random.default_rng(42), num_ghosts
    )

    assert len(water_indices) == num_waters - 1 + num_ghosts
    assert len(water_residues) == len(water_indices)

    ion_atoms = system.atoms().find(system["property is_perturbable"].atoms())
    assert not np.isin(ion_atoms, water_indices).any()

    # The atom and residue indices refer to the same waters.
    atoms = system.atoms()
    residues = system.residues()
    for i in (0, 4, 5, len(water_indices) - 1):
        atom = atoms[int(water_indices[i])]
        residue = residues[int(water_residues[i])]
        assert atom.element().symbol() == "O"
        assert atom.residue() == residue
