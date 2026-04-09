from __future__ import annotations
from hmac import new
from typing import Dict, List, Tuple, Any
import json
from rdkit import Chem
from tqdm import tqdm
# -----------------------------------------------------------------------------#
# 0. 全局登记表（新增）
# -----------------------------------------------------------------------------#
# 记录：InChIKey(前 14 位) → 去映射、去显氢后的 canonical SMILES
KEY2SMI: Dict[str, str] = {}

# -----------------------------------------------------------------------------#
# 1. 通用工具
# -----------------------------------------------------------------------------#

def canonicalize_prod(p: str) -> str:
    """对产物做 canonical SMILES＋重新编号（1‑based atom‑map）。"""
    p_mol = Chem.MolFromSmiles(canonicalize(p))
    for atom in p_mol.GetAtoms():
        atom.SetAtomMapNum(atom.GetIdx() + 1)
    return Chem.MolToSmiles(p_mol)


def canonicalize(smiles: str) -> str:
    """去显式氢、去 atom‑map，再 canonical SMILES。"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles
    mol = Chem.RemoveHs(mol)
    [a.ClearProp("molAtomMapNumber") for a in mol.GetAtoms()]
    return Chem.MolToSmiles(mol)



def _strip_mapnum(smi: str) -> str:
    """去掉所有 atom‑map 标签后返回 canonical SMILES。"""
    mol = Chem.MolFromSmiles(smi, sanitize=False)
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=True)


def stable_key(smi: str) -> str:
    """
    把任何 SMILES 变成『稳定键』：去 atom‑map → canonical SMILES → InChIKey 前 14 位。
    并登记到全局 KEY2SMI 表。
    """
    smi_no_map = _strip_mapnum(smi)
    ikey = Chem.MolToInchiKey(Chem.MolFromSmiles(smi_no_map))
    key14 = ikey.split("-")[0]           # 连接层
    if key14 not in KEY2SMI:
        KEY2SMI[key14] = smi
    return key14


def infer_correspondence(prod_smi: str) -> Dict[int, int]:
    """
    产物重新编号前后 (old → new) 的 atom‑map 对应关系。
    """
    orig_mol = Chem.MolFromSmiles(prod_smi)
    canon_mol = Chem.MolFromSmiles(canonicalize_prod(prod_smi))
    matches = list(canon_mol.GetSubstructMatches(orig_mol))
    idx2anum = {a.GetIdx(): a.GetAtomMapNum() for a in orig_mol.GetAtoms()}

    mapping: Dict[int, int] = {}
    if matches:
        for idx, new_idx in enumerate(matches[0]):
            old_num = idx2anum[idx]
            new_num = canon_mol.GetAtomWithIdx(new_idx).GetAtomMapNum()
            mapping[old_num] = new_num
    return mapping


def reactions_block_to_records(block: Any) -> List[Dict]:
    """
    把 path['reactions'] 统一转成 List[Dict] 方便后续处理。
    """
    if isinstance(block, list):
        return block
    if isinstance(block, dict):
        return [v for k, v in sorted(block.items(), key=lambda kv: int(kv[0]))]
    raise TypeError(f"`reactions` 字段类型不支持: {type(block)}")


# -----------------------------------------------------------------------------#
# 2. 单步反应重映射
# -----------------------------------------------------------------------------#

def remap_rxn_smi_for_head(rxn_smi: str) -> Tuple[str, Dict[str, Dict[int, int]]]:
    """处理路径首反应，生成新 SMILES + 初始化 global_map。"""
    reactant_smis, prod_smi = rxn_smi.split(">>")
    prod_key = stable_key(prod_smi)

    # 1) 处理产物
    prod_map: Dict[int, int] = {}       # old→new
    prod_mol = Chem.MolFromSmiles(prod_smi)
    for atom in prod_mol.GetAtoms():
        prod_map[atom.GetIdx()] = atom.GetAtomMapNum()

    # 2) 处理反应物
    reactant_map_global: Dict[str, Dict[int, int]] = {prod_key: prod_map}
    new_reactant_smis: List[str] = []

    for orig_smi in reactant_smis.split("."):
        reactant_map= {}
        mol = Chem.MolFromSmiles(orig_smi)
        if mol is None or mol.GetNumAtoms() <= 1:
            new_reactant_smis.append(orig_smi)
            continue
        for atom in mol.GetAtoms():
            reactant_map[atom.GetIdx()] = atom.GetAtomMapNum()
        reactant_map_global[stable_key(orig_smi)] = reactant_map

    return rxn_smi, reactant_map_global


def remap_rxn_smi_for_other(
    rxn_smi: str,
    global_map: Dict[str, Dict[int, int]],
) -> Tuple[str, Dict[str, Dict[int, int]]]:
    """处理路径中的非首反应。"""

    reactant_smis, prod_smi_new = rxn_smi.split(">>")
    prod_key = stable_key(prod_smi_new)

    if prod_key not in global_map:
        raise ValueError(f"产品 {prod_smi_new} 尚未映射，路径顺序可能有误")

    # 1) 用已知映射修正产物
    index_old2map_num_right = global_map[prod_key]
    #产物分子                    # old→new
    prod_mol_new = Chem.MolFromSmiles(prod_smi_new)
    prod_mol_old = Chem.MolFromSmiles(KEY2SMI[prod_key])

    index_new2index_old = list(prod_mol_old.GetSubstructMatches(prod_mol_new))
    index_new2map_num_wrong : Dict[int, int] = {}
    map_num_wrong2map_num_right : Dict[int, int] = {}
    for atom in prod_mol_new.GetAtoms():
        index_new2map_num_wrong[atom.GetIdx()] = atom.GetAtomMapNum()
    for index_new, index_old in enumerate(index_new2index_old[0]):
        map_num_wrong2map_num_right[index_new2map_num_wrong[index_new]] = index_old2map_num_right[index_old]
    


    # 2) 统计全局已用最大编号，为新原子继续递增
    cur_max = max(v for m in global_map.values() for v in (m.values() or [0]))
    next_num = cur_max + 1

    new_reactant_smis: List[str] = []
    new_maps: Dict[str, Dict[int, int]] = {}
    
    for orig_smi in reactant_smis.split("."):
        mol = Chem.MolFromSmiles(orig_smi)
        if mol is None or mol.GetNumAtoms() == 0:
            new_reactant_smis.append(orig_smi)
            continue

        mapping: Dict[int, int] = {}
        for atom in mol.GetAtoms():
            old_num = atom.GetAtomMapNum()
            if old_num in map_num_wrong2map_num_right and old_num != 0:
                new_num = map_num_wrong2map_num_right[old_num]
            else:
                new_num = next_num
                next_num += 1
            atom.SetAtomMapNum(new_num)
            mapping[atom.GetIdx()] = new_num
        new_smi = Chem.MolToSmiles(mol,canonical=False)
        new_reactant_smis.append(new_smi)
        new_maps[stable_key(new_smi)] = mapping

    rxn_smi_new = ".".join(new_reactant_smis) + ">>" + KEY2SMI[prod_key]
    return rxn_smi_new, new_maps


# -----------------------------------------------------------------------------#
# 3. 整条路径
# -----------------------------------------------------------------------------#

def remap_path(
    reactions_in_path: List[str],
) -> Tuple[List[str], Dict[str, Dict[int, int]]]:
    """对整条路径进行重新编号，返回新反应串列表 + 全局映射表。"""

    # ★ 每条路径开始前，清空 KEY2SMI，避免被其他路径“先占权威写法”
    global KEY2SMI
    KEY2SMI.clear()

    global_map: Dict[str, Dict[int, int]] = {}
    new_path: List[str] = []

    # 首反应
    rxn0_new, map0 = remap_rxn_smi_for_head(reactions_in_path[0])
    new_path.append(rxn0_new)
    global_map.update(map0)

    # 后续反应
    for rxn in reactions_in_path[1:]:
        rxn_new, new_maps = remap_rxn_smi_for_other(rxn, global_map)
        new_path.append(rxn_new)
        global_map.update(new_maps)

    return new_path, global_map


# -----------------------------------------------------------------------------#
# 4. 主流程
# -----------------------------------------------------------------------------#

def main(
    infile: str = "all_routes/can_only.json",
    outfile: str = "all_routes/extracted_reactions_with_new_path.json",
):
    with open(infile, "r", encoding="utf-8") as f:
        data = json.load(f)

    success_count = 0
    error_count = 0
    error_paths_indices = []
    
    paths_to_process = data.get("reaction", [])
    for path_index, path in enumerate(tqdm(paths_to_process, desc="Processing paths")):
        try:
            records = reactions_block_to_records(path.get("reactions", [])
            )
            # 字段名按实际调整, 并检查key是否存在
            original_smiles_list = [
                rec["canonicalize_for_reaction"] 
                for rec in records if "canonicalize_for_reaction" in rec
            ]
            
            if not original_smiles_list:
                continue

            new_path, global_map = remap_path(original_smiles_list)
            path["new_path"] = {
                "reactions": new_path,
                "map": global_map,
            }
            success_count += 1
        except Exception as e:
            error_count += 1
            error_paths_indices.append(path_index)
            tqdm.write(f"\n--- ERROR ---")
            tqdm.write(f"Skipping path index {path_index} due to error.")
            tqdm.write(f"  Details: {e}")
            tqdm.write(f"---------------")
            continue
        
    with open(outfile, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    total_paths = len(paths_to_process)
    print(f"\nProcessing complete. Output -> {outfile}")
    print(f"  - Total paths to process: {total_paths}")
    print(f"  - Successfully processed: {success_count}")
    if error_count > 0:
        print(f"  - WARNING: Encountered and skipped {error_count} errors.")
        if len(error_paths_indices) < 20:
            print(f"  - Failed path indices: {error_paths_indices}")


if __name__ == "__main__":
    main()
