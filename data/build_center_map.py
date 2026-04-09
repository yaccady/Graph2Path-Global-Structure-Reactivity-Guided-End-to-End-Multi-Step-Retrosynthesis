import argparse
import json
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdChemReactions
from tqdm import tqdm
import warnings
from collections import Counter

# Import the new signature generation function
from signature_utils import generate_signature

# Suppress RDKit warnings to keep the output clean
warnings.filterwarnings("ignore", category=UserWarning)

# --- Robust Sanitization Helpers ---

def _apply_nitro_fix(mol: Chem.Mol):
    """
    A "chemical first-aid" function to fix common non-standard representations
    of nitro groups that cause RDKit's SanitizeMol to fail.
    It finds 4-valent, 0-charge nitrogens and sets their charge to +1,
    and also sets the charge of a neighboring singly-bonded oxygen to -1.
    """
    mol_copy = Chem.RWMol(mol)
    for atom in mol_copy.GetAtoms():
        if atom.GetSymbol() == 'N' and atom.GetExplicitValence() == 4 and atom.GetFormalCharge() == 0:
            atom.SetFormalCharge(1)
            # Find a singly-bonded oxygen neighbor to set to -1
            for neighbor in atom.GetNeighbors():
                if neighbor.GetSymbol() == 'O' and neighbor.GetExplicitValence() == 1 and neighbor.GetFormalCharge() == 0:
                    neighbor.SetFormalCharge(-1)
                    break
    return mol_copy.GetMol()

def sanitize_mol_robust(mol: Chem.Mol):
    """
    A robust version of SanitizeMol that attempts to fix common valence issues
    (like nitro groups) before giving up. Returns the sanitized molecule and a success flag.
    """
    try:
        Chem.SanitizeMol(mol)
        return mol, True
    except Chem.rdchem.AtomValenceException:
        fixed_mol = _apply_nitro_fix(mol)
        try:
            Chem.SanitizeMol(fixed_mol)
            return fixed_mol, True
        except Exception:
            return mol, False

def find_reaction_center_map_nums(rxn: rdChemReactions.ChemicalReaction):
    """
    Finds the map numbers of atoms that are part of the reaction center using a
    three-tiered approach to ensure maximum robustness.
    """
    changed_atom_map_nums = set()
    try:
        sanitized_reactants, sanitized_products = [], []
        for mol in rxn.GetReactants():
            sanitized_mol, success = sanitize_mol_robust(mol)
            if not success: return None
            sanitized_reactants.append(sanitized_mol)
        for mol in rxn.GetProducts():
            sanitized_mol, success = sanitize_mol_robust(mol)
            if not success: return None
            sanitized_products.append(sanitized_mol)

        reactant_maps = {atom.GetAtomMapNum(): atom for m in sanitized_reactants for atom in m.GetAtoms() if atom.GetAtomMapNum() > 0}
        product_maps = {atom.GetAtomMapNum(): atom for m in sanitized_products for atom in m.GetAtoms() if atom.GetAtomMapNum() > 0}
        all_map_nums = set(reactant_maps.keys()) | set(product_maps.keys())

        # Tier 1: Direct Bond Change Analysis
        reactant_bonds = {
            tuple(sorted((b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum()))): b.GetBondType()
            for m in sanitized_reactants for b in m.GetBonds()
            if b.GetBeginAtom().GetAtomMapNum() > 0 and b.GetEndAtom().GetAtomMapNum() > 0
        }
        product_bonds = {
            tuple(sorted((b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum()))): b.GetBondType()
            for m in sanitized_products for b in m.GetBonds()
            if b.GetBeginAtom().GetAtomMapNum() > 0 and b.GetEndAtom().GetAtomMapNum() > 0
        }
        all_bond_keys = set(reactant_bonds.keys()) | set(product_bonds.keys())
        for key in all_bond_keys:
            if reactant_bonds.get(key) != product_bonds.get(key):
                changed_atom_map_nums.add(key[0])
                changed_atom_map_nums.add(key[1])

        # Tier 2 & 3: Per-atom Connectivity and Property Analysis
        for map_num in all_map_nums:
            if map_num in changed_atom_map_nums: continue
            atom_r, atom_p = reactant_maps.get(map_num), product_maps.get(map_num)
            if not atom_r or not atom_p:
                changed_atom_map_nums.add(map_num)
                continue
            
            # Tier 2: Dual connectivity signature analysis
            mapped_neighbors_r = {n.GetAtomMapNum() for n in atom_r.GetNeighbors() if n.GetAtomMapNum() > 0}
            mapped_neighbors_p = {n.GetAtomMapNum() for n in atom_p.GetNeighbors() if n.GetAtomMapNum() > 0}
            unmapped_neighbors_r = Counter(n.GetSymbol() for n in atom_r.GetNeighbors() if n.GetAtomMapNum() == 0)
            unmapped_neighbors_p = Counter(n.GetSymbol() for n in atom_p.GetNeighbors() if n.GetAtomMapNum() == 0)
            if mapped_neighbors_r != mapped_neighbors_p or unmapped_neighbors_r != unmapped_neighbors_p:
                changed_atom_map_nums.add(map_num)
                continue

            # Tier 3: Fallback to atom-only property changes
            if atom_r.GetFormalCharge() != atom_p.GetFormalCharge() or \
               atom_r.GetChiralTag() != atom_p.GetChiralTag() or \
               atom_r.GetTotalNumHs() != atom_p.GetTotalNumHs():
                changed_atom_map_nums.add(map_num)
    except Exception:
        return None
    return changed_atom_map_nums


def build_signature_library(templates_path: str, output_path: str):
    """
    Builds and saves a library mapping template hash to its new, unified signature.
    """
    print(f"Loading templates from {templates_path}...")
    try:
        templates_df = pd.read_pickle(templates_path)
        smarts_col = "smiles" if "smiles" in templates_df.columns else "smarts"
        if smarts_col not in templates_df.columns or "hash" not in templates_df.columns:
            raise ValueError("Templates file must contain 'smiles'/'smarts' and 'hash' columns.")
    except Exception as e:
        print(f"Error loading templates file: {e}")
        return

    signature_library = {}
    
    print("Generating signatures and building the library...")
    processed_count = 0
    for _, row in tqdm(templates_df.iterrows(), total=len(templates_df)):
        template_smarts = row[smarts_col]
        template_hash = row["hash"]
        
        try:
            rxn = rdChemReactions.ReactionFromSmarts(template_smarts)
            rxn.Initialize()

            
            center_map_nums = find_reaction_center_map_nums(rxn)
            if not center_map_nums:
                continue
            signature = generate_signature(rxn, center_map_nums)
            
            
            if signature:
                signature_library[template_hash] = signature
                processed_count += 1

        except Exception:
            continue

    print(f"\n--- Statistics ---")
    print(f"Successfully generated signatures for {processed_count} out of {len(templates_df)} templates.")
    print(f"Saving signature library to {output_path}...")
    try:
        with open(output_path, 'w') as f:
            json.dump(signature_library, f, indent=2)
        print(f"Signature library successfully saved.")
    except Exception as e:
        print(f"Error saving signature library: {e}")


def main():
    parser = argparse.ArgumentParser(description='Build a signature library for template retrieval.')
    parser.add_argument('--templates_path', type=str, default='data/6000s/uspto_routes_top6000_general_templates.pickle', help='Path to the input templates pickle file.')
    parser.add_argument('--output_path', type=str, default='data/6000s/center_signatures.json', help='Path for the output JSON signature library file.')
    args = parser.parse_args()
    build_signature_library(args.templates_path, args.output_path)

if __name__ == "__main__":
    main()
