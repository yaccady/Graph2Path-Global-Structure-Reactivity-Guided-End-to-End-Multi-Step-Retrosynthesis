from typing import Any, List, Set, Union, Tuple
from rdkit import Chem

ATOM_SYMBOL_LIST = ['C', 'N', 'O', 'S', 'F', 'Cl', 'Br', 'H', 'Si', 'P', 'B', 'I', 'Li', 'Na', 'K', 'Ca',
                    'Mg', 'Al', 'Cu', 'Zn', 'Sn', 'Se', 'Ti', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'As', 'Bi', 'Te', 'Sb',
                    'Ba', 'Mo', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd', 'Pt', 'Au', 'Pb', 'Cs', 'Sm', 'Os', 'Ir', '*', 'unk']

DEGREES = list(range(10))
FORMAL_CHARGE = [-1, -2, 1, 2, 0]
VALENCE = [0, 1, 2, 3, 4, 5, 6]
NUM_Hs = [0, 1, 2, 3, 4]
CHIRALTAG = [0, 1, 2, 3]
HYBRIDIZATION = [Chem.rdchem.HybridizationType.SP,
                 Chem.rdchem.HybridizationType.SP2,
                 Chem.rdchem.HybridizationType.SP3,
                 Chem.rdchem.HybridizationType.SP3D,
                 Chem.rdchem.HybridizationType.SP3D2]

ATOM_MAP_NUMS = list(range(200)) + ['unk']

BOND_TYPES = [Chem.rdchem.BondType.SINGLE, Chem.rdchem.BondType.DOUBLE,
              Chem.rdchem.BondType.TRIPLE, Chem.rdchem.BondType.AROMATIC]
BONDSTEREO = list(range(6))

RXN_CLASSES = list(range(10))
ATOM_FDIM = len(ATOM_SYMBOL_LIST) + len(DEGREES) + len(FORMAL_CHARGE) + \
    len(VALENCE) + len(NUM_Hs) + len(CHIRALTAG) + len(HYBRIDIZATION) + 1 + len(ATOM_MAP_NUMS)
BOND_FDIM = len(BOND_TYPES) + len(BONDSTEREO) + 2


def bond_type_to_char(bond_type):
    """Converts an RDKit bond type to a character representation."""
    if bond_type == Chem.rdchem.BondType.SINGLE:
        return '-'
    elif bond_type == Chem.rdchem.BondType.DOUBLE:
        return '='
    elif bond_type == Chem.rdchem.BondType.TRIPLE:
        return '#'
    elif bond_type == Chem.rdchem.BondType.AROMATIC:
        return '~'
    return '?'


def one_of_k_encoding(x: Any, allowable_set: Union[List, Set]) -> List:
    """Converts x to one hot encoding."""
    if x not in allowable_set:
        x = allowable_set[-1]
    return list(map(lambda s: float(x == s), allowable_set))


def get_atom_features(atom: Chem.Atom, electronegativity_map: dict, rxn_class: int = None, use_rxn_class: bool = False, atom_map_num: int = 0) -> Tuple[List[int], List[float]]:
    """
    Returns a tuple of (categorical feature indices, continuous features).
    """
    def get_index(x, allowable_set):
        try:
            return allowable_set.index(x)
        except ValueError:
            if isinstance(allowable_set[-1], str) and allowable_set[-1] == 'unk':
                return len(allowable_set) - 1
            else:
                return min(range(len(allowable_set)), key=lambda i: abs(allowable_set[i]-x))

    features_cat = [
        get_index(atom.GetSymbol(), ATOM_SYMBOL_LIST),
        get_index(atom.GetDegree(), DEGREES),
        get_index(atom.GetFormalCharge(), FORMAL_CHARGE),
        get_index(atom.GetHybridization(), HYBRIDIZATION),
        get_index(atom.GetTotalValence(), VALENCE),
        get_index(atom.GetTotalNumHs(), NUM_Hs),
        get_index(int(atom.GetChiralTag()), CHIRALTAG),
        int(atom.GetIsAromatic()),
        get_index(atom_map_num, ATOM_MAP_NUMS)
    ]
    if use_rxn_class:
        features_cat.append(get_index(rxn_class, RXN_CLASSES))
    
    # Continuous features
    if electronegativity_map:
        chi = electronegativity_map.get(atom.GetSymbol(), 2.55) # Default to Carbon
    else:
        chi = 2.55 # Default if no map is provided
    features_cont = [chi]

    return features_cat, features_cont



def get_bond_features(bond: Chem.Bond, bond_energy_map: dict) -> Tuple[List[int], List[float]]:
    """
    Returns a tuple of (categorical feature indices, continuous features).
    """
    def get_index(x, allowable_set):
        try:
            return allowable_set.index(x)
        except ValueError:
            return min(range(len(allowable_set)), key=lambda i: abs(allowable_set[i]-x))

    features_cat = [
        get_index(bond.GetBondType(), BOND_TYPES),
        get_index(int(bond.GetStereo()), BONDSTEREO),
        int(bond.GetIsConjugated()),
        int(bond.IsInRing())
    ]

    # Continuous features
    bond_energy = None
    if bond_energy_map:
        atom1 = bond.GetBeginAtom()
        atom2 = bond.GetEndAtom()
        symbols = sorted([atom1.GetSymbol(), atom2.GetSymbol()])
        bond_char = bond_type_to_char(bond.GetBondType())
        key = f"{symbols[0]}{bond_char}{symbols[1]}"
        
        bond_energy = bond_energy_map.get(key)
        if bond_energy is None and bond.GetIsAromatic():
            fallback_key = f"{symbols[0]}-{symbols[1]}"
            bond_energy = bond_energy_map.get(fallback_key)

    bde = bond_energy if bond_energy is not None else 0.0
    features_cont = [bde / 400.0] # Normalize BDE value by a reasonable constant

    return features_cat, features_cont
