import hashlib
import json
from itertools import combinations
from typing import Dict, List, Set, Tuple

from rdkit import Chem
from rdkit.Chem import rdchem, rdChemReactions

# --- Clamping and Normalization Helpers ---

def _get_clamped_degree(atom: Chem.Atom) -> int:
    """Get atom degree and clamp it at 3 (0, 1, 2, >=3)."""
    return min(atom.GetDegree(), 3)

def _get_hetero_neighbors(atom: Chem.Atom) -> int:
    """Count heteroatom neighbors (not C or H) and clamp at 3."""
    return min(sum(1 for n in atom.GetNeighbors() if n.GetAtomicNum() not in (1, 6)), 3)

def _is_in_ring(atom: Chem.Atom) -> bool:
    """Check if an atom is in a ring."""
    return atom.IsInRing()

def _get_clamped_charge(atom: Chem.Atom) -> int:
    """Get formal charge and clamp to -1, 0, or 1."""
    charge = atom.GetFormalCharge()
    return max(-1, min(1, charge))

def _get_bond_order_str(bond: Chem.Bond) -> str:
    """Canonical string representation for bond type for the new signature."""
    if bond is None: return "NONE"
    bond_type = bond.GetBondType()
    if bond.GetIsAromatic() or bond_type == rdchem.BondType.AROMATIC:
        return "A"
    elif bond_type == rdchem.BondType.SINGLE:
        return "S"
    elif bond_type == rdchem.BondType.DOUBLE:
        return "D"
    elif bond_type == rdchem.BondType.TRIPLE:
        return "T"
    return "O" # Other

# --- New Helper Functions for Bond Change Detection ---

def _find_bond_between_map_nums(mols: List[Chem.Mol], map_num1: int, map_num2: int) -> Chem.Bond:
    """Finds a bond between two atoms specified by their map numbers across a list of molecules."""
    for mol in mols:
        atom1, atom2 = None, None
        for atom in mol.GetAtoms():
            if atom.GetAtomMapNum() == map_num1:
                atom1 = atom
            elif atom.GetAtomMapNum() == map_num2:
                atom2 = atom
            if atom1 and atom2:
                break
        
        if atom1 and atom2:
            bond = mol.GetBondBetweenAtoms(atom1.GetIdx(), atom2.GetIdx())
            if bond:
                return bond
    return None

# --- Main Signature Generation Function (Refactored) ---

def generate_signature(rxn: rdChemReactions.ChemicalReaction, center_map_nums: Set[int]) -> Dict:
    """
    Generates a signature for the reaction center based on the new schema.
    - Atom signatures are based on their state in the PRODUCTS.
    - Bond signatures describe the CHANGE from REACTANTS to PRODUCTS.
    """
    if not center_map_nums:
        return None

    products = rxn.GetProducts()
    reactants = rxn.GetReactants()

    # 1. Generate atom signatures from the product side.
    sig_atoms = {}
    product_map_to_atom = {atom.GetAtomMapNum(): atom for m in products for atom in m.GetAtoms()}
    
    for map_num in sorted(list(center_map_nums)):
        atom = product_map_to_atom.get(map_num)
        if not atom:
            # This can happen if a center atom is consumed in the reaction.
            # We can decide to skip, or represent it differently. For now, we skip.
            continue
        
        sig_atoms[map_num] = {
            "elem": atom.GetSymbol(),
            "deg": _get_clamped_degree(atom),
            "arom": atom.GetIsAromatic(),
            "ring": _is_in_ring(atom),
            "chg": _get_clamped_charge(atom),
            "hnbr": _get_hetero_neighbors(atom),
            "role": "center",
            "orig_idx": atom.GetIdx(), # Note: this index is relative to its own molecule
        }

    # 2. Generate bond signatures by comparing reactants and products.
    sig_bonds = {}
    if len(center_map_nums) >= 2:
        reactant_map_to_atom = {atom.GetAtomMapNum(): atom for m in reactants for atom in m.GetAtoms()}

        for map1, map2 in combinations(sorted(list(center_map_nums)), 2):
            bond_before = _find_bond_between_map_nums(reactants, map1, map2)
            bond_after = _find_bond_between_map_nums(products, map1, map2)
            
            str_before = _get_bond_order_str(bond_before)
            str_after = _get_bond_order_str(bond_after)

            if str_before != str_after:
                # The bond has changed (formed, broken, or changed type)
                atom1_symbol = product_map_to_atom.get(map1, reactant_map_to_atom.get(map1)).GetSymbol()
                atom2_symbol = product_map_to_atom.get(map2, reactant_map_to_atom.get(map2)).GetSymbol()
                
                bond_key = f"{map1}-{map2}"
                sig_bonds[bond_key] = {
                    "elem": tuple(sorted((atom1_symbol, atom2_symbol))),
                    "order": (str_before, str_after), # Now a tuple describing the change
                }
    
    # If there are no atoms (e.g., all were consumed), the signature is invalid.
    if not sig_atoms:
        return None

    signature = {
        "center_atoms": sig_atoms,
        "center_bonds": sig_bonds,
    }

    return signature
