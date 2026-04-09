# canonicalize_for_reaction.py
from __future__ import annotations
from rdkit import Chem
import json, argparse
from typing import Dict
from tqdm import tqdm

def canonicalize(smiles: str) -> str:
    try:
        m = Chem.MolFromSmiles(smiles)
    except Exception:
        return smiles
    if m is None:
        return smiles
    m = Chem.RemoveHs(m)
    for a in m.GetAtoms():
        a.ClearProp('molAtomMapNumber')
    return Chem.MolToSmiles(m)

def canonicalize_prod(p: str) -> str:
    p_can = canonicalize(p)
    pmol = Chem.MolFromSmiles(p_can)
    if pmol is None:
        return p
    for atom in pmol.GetAtoms():
        atom.SetAtomMapNum(atom.GetIdx() + 1)
    return Chem.MolToSmiles(pmol)

def fix_charge(mol: Chem.Mol) -> Chem.Mol:
    for atom in mol.GetAtoms():
        explicit_hs = atom.GetNumExplicitHs()
        charge = atom.GetFormalCharge()
        bond_vals = int(sum(b.GetBondTypeAsDouble() for b in atom.GetBonds()))
        sym = atom.GetSymbol()
        if sym == 'O' and bond_vals == 1 and charge == -1 and explicit_hs == 0:
            if atom.GetNeighbors() and atom.GetNeighbors()[0].GetSymbol() != 'N':
                atom.SetFormalCharge(0); atom.SetNumExplicitHs(1)
        if sym == 'N' and bond_vals == 1 and charge == 1 and explicit_hs == 3:
            atom.SetFormalCharge(0); atom.SetNumExplicitHs(2)
        if sym == 'N' and bond_vals == 0 and charge == 1 and explicit_hs == 4:
            atom.SetFormalCharge(0); atom.SetNumExplicitHs(3)
        if sym == 'N' and bond_vals == 2 and charge == 1 and explicit_hs == 2:
            atom.SetFormalCharge(0); atom.SetNumExplicitHs(1)
        if sym == 'S' and charge == -1 and explicit_hs == 0 and bond_vals == 1:
            atom.SetNumExplicitHs(1); atom.SetFormalCharge(0)
    return mol

def infer_correspondence(p: str) -> Dict[int, int]:
    """基于产物建立 old_map -> new_map 对应（只在内部使用，不写出）。"""
    orig_mol = Chem.MolFromSmiles(p)
    canon_mol = Chem.MolFromSmiles(canonicalize_prod(p))
    if orig_mol is None or canon_mol is None:
        return {}
    matches = list(canon_mol.GetSubstructMatches(orig_mol))
    idx_to_map = {a.GetIdx(): a.GetAtomMapNum() for a in orig_mol.GetAtoms()}
    corr: Dict[int,int] = {}
    if matches:
        for idx, match_idx in enumerate(matches[0]):
            new_map = canon_mol.GetAtomWithIdx(match_idx).GetAtomMapNum()
            old_map = idx_to_map.get(idx, 0)
            if old_map:
                corr[old_map] = new_map
    return corr

def remap_rxn_smi(rxn_smi: str) -> str:
    parts = rxn_smi.split(">>")
    if len(parts) != 2:
        return rxn_smi
    r, p = parts
    corr = infer_correspondence(p)

    rmol = Chem.MolFromSmiles(r)
    if rmol is None:
        return rxn_smi
    for atom in rmol.GetAtoms():
        amap = atom.GetAtomMapNum()
        if amap in corr:
            atom.SetAtomMapNum(corr[amap])

    # 填补未映射原子
    max_map = max((a.GetAtomMapNum() for a in rmol.GetAtoms()), default=0)
    for a in rmol.GetAtoms():
        if a.GetAtomMapNum() == 0:
            max_map += 1
            a.SetAtomMapNum(max_map)

    rmol = fix_charge(rmol)
    pmol = Chem.MolFromSmiles(canonicalize_prod(p))
    if pmol is None:
        return rxn_smi
    pmol = fix_charge(pmol)

    r_out = Chem.MolToSmiles(Chem.MolFromSmiles(Chem.MolToSmiles(rmol)))
    p_out = Chem.MolToSmiles(pmol)
    return f"{r_out}>>{p_out}"

CANDIDATE_KEYS = ("original_reaction", "original smiles", "original_smiles")

def get_original(step: dict):
    for k in CANDIDATE_KEYS:
        if k in step and step[k]:
            return k, step[k]
    return None, None

def process_json(in_path: str, out_path: str) -> None:
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    all_steps = [
        step
        for path_item in data.get("reaction", [])
        for step in path_item.get("reactions", [])
    ]
    
    done = 0
    error_count = 0
    for step in tqdm(all_steps, desc="Canonicalizing reactions"):
        try:
            key, orig = get_original(step)
            if not orig:
                continue
            step["canonicalize_for_reaction"] = remap_rxn_smi(orig)
            done += 1
        except Exception as e:
            error_count += 1
            # Try to get original smiles for logging
            _key, original_smiles = get_original(step)
            tqdm.write(f"\n--- ERROR ---")
            tqdm.write(f"Skipping reaction due to error: {original_smiles}")
            tqdm.write(f"  Details: {e}")
            tqdm.write(f"---------------")


    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        
    print(f"\nProcessing complete. Output -> {out_path}")
    print(f"  - Successfully processed: {done}/{len(all_steps)} steps.")
    if error_count > 0:
        print(f"  - WARNING: Encountered and skipped {error_count} errors.")

def main():
    ap = argparse.ArgumentParser(description="Canonicalize reactions in JSON (no map saved).")
    ap.add_argument("-i", "--input", required=True)
    ap.add_argument("-o", "--output", required=True)
    args = ap.parse_args()
    process_json(args.input, args.output)

if __name__ == "__main__":
    main()
