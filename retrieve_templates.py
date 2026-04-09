import json
import argparse
import pandas as pd
from collections import defaultdict
from typing import Dict, List

from rdkit import Chem
import warnings

# Import the new unified signature generation logic
from signature_utils_for_retrieve_templates import generate_signature

# Suppress RDKit warnings to keep the output clean
warnings.filterwarnings("ignore", category=UserWarning)

class TemplateRetriever:
    """
    Retrieves and ranks retrosynthesis templates based on a product SMILES and
    predicted reaction center indices, using a dynamic, multi-level matching approach.
    """
    def __init__(self, signature_path, templates_path):
        print("Initializing TemplateRetriever...")
        self._load_templates(templates_path)
        self._load_signature_library(signature_path)
        print("Initialization complete.")

    def _load_templates(self, templates_path):
        """Loads the template dataframe and hash-to-smarts mapping."""
        print(f"Loading template data from: {templates_path}")
        self.templates_df = pd.read_pickle(templates_path)
        smarts_col = "smiles" if "smiles" in self.templates_df.columns else "smarts"
        self.hash_to_smarts = pd.Series(
            self.templates_df[smarts_col].values, index=self.templates_df.hash
        ).to_dict()
        self.id_to_hash = pd.Series(
            self.templates_df.hash.values, index=self.templates_df.index
        ).to_dict()

    def _load_signature_library(self, signature_path):
        """Loads the pre-computed signature library for all templates."""
        print(f"Loading signature library from: {signature_path}")
        try:
            with open(signature_path, 'r') as f:
                # Keys are strings in JSON, convert tpl_atom keys back to int for matching
                raw_lib = json.load(f)
                self.signature_library = {}
                for h, sig in raw_lib.items():
                    if "center_atoms" in sig:
                        sig["center_atoms"] = {int(k): v for k, v in sig["center_atoms"].items()}
                    self.signature_library[h] = sig
        except FileNotFoundError:
            print(f"FATAL: Signature library not found at {signature_path}. Please generate it first.")
            self.signature_library = {}

    def _match_atoms(self, tpl_atom_sig: Dict, query_atom_sig: Dict) -> bool:
        """Helper to check if a template atom's properties match a query atom's properties."""
        # Per user request, Level 1 match ignores 'deg', 'orig_idx', and 'role'.
        # 'orig_idx' and 'role' are already not checked. We just need to remove 'deg'.
        return all(tpl_atom_sig.get(key) == query_atom_sig.get(key) for key in [
            "elem", "arom", "ring", "chg", "hnbr"
        ])

    def retrieve(self, product_smiles: str, center_indices: List[int], top_k=50):
        """
        Main retrieval method implementing the 3-level dynamic matching logic.
        """
        if not center_indices:
            return []

        # 1. Generate the signature for the current query
        try:
            mol = Chem.MolFromSmiles(product_smiles)
            if not mol: raise ValueError("Invalid product SMILES")
            query_sig = generate_signature(mol, center_indices)
        except Exception as e:
            print(f"Warning: Could not generate query signature for {product_smiles}. Error: {e}")
            return []

        if not query_sig or not query_sig.get("center_atoms"):
            return []

        query_atoms = query_sig["center_atoms"]
        query_elems = {atom_data['elem'] for atom_data in query_atoms.values()}
        
        level1_matches, level2_matches, level3_matches = [], [], []

        # 2. Iterate through all templates in the library and perform matching
        for tpl_hash, tpl_sig in self.signature_library.items():
            tpl_atoms = tpl_sig.get("center_atoms")
            if not tpl_atoms:
                continue
            
            # --- Level 1 Match ---
            # Condition: Template indices are a subset of query indices, AND properties match (ignoring deg).
            tpl_atom_indices = set(tpl_atoms.keys())
            query_atom_indices = set(query_atoms.keys())

            if tpl_atom_indices.issubset(query_atom_indices):
                matched_fully = True
                for tpl_idx, tpl_atom_data in tpl_atoms.items():
                    # Both tpl_idx and query_atoms keys are integers
                    if tpl_idx not in query_atoms or not self._match_atoms(tpl_atom_data, query_atoms[tpl_idx]):
                        matched_fully = False
                        break
                if matched_fully:
                    level1_matches.append({"hash": tpl_hash, "level": 1, "score": len(tpl_atoms)})
                    continue # Matched at L1, go to next template

            # --- Level 2 Match ---
            # Condition: The set of template elements is a subset of the set of query elements.
            tpl_elems = {atom_data['elem'] for atom_data in tpl_atoms.values()}
            if tpl_elems.issubset(query_elems):
                level2_matches.append({"hash": tpl_hash, "level": 2, "score": len(tpl_atoms)})
                continue # Matched at L2, go to next template

            # --- Level 3 Match ---
            # Condition: The intersection of template elements and query elements is not empty.
            if tpl_elems.intersection(query_elems):
                level3_matches.append({"hash": tpl_hash, "level": 3, "score": len(tpl_atoms)})

        # 3. Combine and rank results
        level1_matches.sort(key=lambda x: x['score'], reverse=True)
        level2_matches.sort(key=lambda x: x['score'], reverse=True)
        level3_matches.sort(key=lambda x: x['score'], reverse=True)

        all_matches = level1_matches + level2_matches + level3_matches
        
        for r in all_matches:
            r["smarts"] = self.hash_to_smarts.get(r["hash"], "N/A")

        return all_matches[:top_k]


def main():
    parser = argparse.ArgumentParser(description="Validate the new template retrieval method.")
    parser.add_argument('--signature_path', type=str, default='data/6000s/center_signatures.json', help='Path to the signature library JSON file.')
    parser.add_argument('--templates_path', type=str, default='data/6000s/uspto_routes_top6000_general_templates.pickle', help='Path to the templates pickle file.')
    parser.add_argument('--dataset_path', type=str, default='data/final_data/6000_uspto_routes_processed_center.json', help='Path to the processed dataset.')
    parser.add_argument('--top_k', type=int, default=None)
    parser.add_argument('--num_routes', type=int, default=None)
    # --- NEW: Add argument for log file path ---
    parser.add_argument('--log_path', type=str, default='retrieval_log.json', help='Path to save the detailed JSON log file.')
    # --- NEW: Add argument for failures log file path ---
    parser.add_argument('--failures_log_path', type=str, default='retrieval_failures.json', help='Path to save the detailed JSON log file for failed matches.')
    # --- NEW: Add argument for stats output path ---
    parser.add_argument('--stats_path', type=str, default='retrieval_stats.json', help='Path to save the final statistics JSON file.')

    args = parser.parse_args()

    retriever = TemplateRetriever(args.signature_path, args.templates_path)
    
    print(f"\nLoading dataset from: {args.dataset_path}")
    df = pd.read_json(args.dataset_path)
    dataset = df.to_dict(orient='records')
    
    if args.num_routes and args.num_routes < len(dataset):
        dataset = dataset[:args.num_routes]
    print(f"Processing {len(dataset)} routes...")

    # Simplified stats dictionaries
    matches_per_level = defaultdict(int)
    correct_per_level = defaultdict(int)
    stats = defaultdict(int)
    # --- NEW: Specific counters for skipped steps ---
    skipped_no_hash = 0
    skipped_no_center = 0
    # --- NEW: Counter for cases where the true template has no signature ---
    skipped_no_true_signature = 0
    # --- NEW: Initialize list for detailed logging ---
    log_data = []
    # --- NEW: List to store match counts for summary statistics ---
    all_match_counts = []

    from tqdm import tqdm
    for route in tqdm(dataset, desc="Validating routes"):
        stats['total_steps'] += len(route.get('actions', []))

        for t in range(len(route['actions'])):
            # --- NEW: Initialize log entry for the current step ---
            step_log = {}

            product_smiles = route['states'][t][0]
            center_indices = route['reaction_centers'][t]
            true_action_id = route['actions'][t]
            true_hash = retriever.id_to_hash.get(true_action_id)
            
            # --- UPDATED: Split the skip logic for detailed counting ---
            if not true_hash:
                skipped_no_hash += 1
                stats['skipped_steps'] += 1
                # Log minimal info for this skipped case
                step_log.update({
                    'product_smiles': product_smiles,
                    'reason_skipped': 'true_hash_not_found'
                })
                log_data.append(step_log)
                continue

            if not center_indices:
                skipped_no_center += 1
                stats['skipped_steps'] += 1
                step_log.update({
                    'product_smiles': product_smiles,
                    'center_indices': center_indices,
                    'reason_skipped': 'center_indices_empty'
                })
                log_data.append(step_log)
                continue

            # --- NEW: Check if the true template itself has a signature ---
            true_template_signature = retriever.signature_library.get(true_hash, None)
            step_log['true_template_signature'] = true_template_signature
            if not true_template_signature:
                skipped_no_true_signature += 1
                stats['skipped_steps'] += 1
                step_log['reason_skipped'] = 'true_template_has_no_signature'
                log_data.append(step_log)
                continue

            # --- NEW: Populate log with basic info ---
            step_log['product_smiles'] = product_smiles
            # --- ADDED: Explicitly log the center indices ---
            step_log['center_indices'] = center_indices
            if t + 1 < len(route['states']):
                reactants_smiles = ".".join(route['states'][t+1])
                step_log['reaction_smiles'] = f"{reactants_smiles}>>{product_smiles}"
            else:
                step_log['reaction_smiles'] = f">>{product_smiles}"

            step_log['true_template_smiles'] = retriever.hash_to_smarts.get(true_hash, "N/A")
            step_log['true_template_signature'] = retriever.signature_library.get(true_hash, None)

            # --- Generate and log the query signature ---
            # This block now also handles potential data inconsistencies where center_indices
            # might be out of bounds for the given molecule.
            try:
                mol = Chem.MolFromSmiles(product_smiles)
                if not mol: raise ValueError("Invalid SMILES")
                
                # Pre-check if indices are valid before calling generate_signature
                max_idx = mol.GetNumAtoms()
                for idx in center_indices:
                    if idx >= max_idx:
                        raise IndexError(f"Center index {idx} is out of bounds for molecule with {max_idx} atoms.")

                query_sig = generate_signature(mol, center_indices)
                step_log['query_signature'] = query_sig
            except Exception as e:
                # This will now catch both SMILES parsing errors and index errors.
                step_log['query_signature'] = f"GENERATION_FAILED ({type(e).__name__})"
                stats['skipped_steps'] += 1
                log_data.append(step_log)
                continue # Gracefully skip this step

            results = retriever.retrieve(product_smiles, center_indices, top_k=args.top_k)

            # Log the number of matches for this step
            num_matches_for_step = len(results)
            step_log['num_matches'] = num_matches_for_step
            if results:
                all_match_counts.append(num_matches_for_step)

            if not results:
                stats['no_match_found'] += 1
                step_log['matched_anything'] = False
                step_log['is_hit'] = False
                step_log['best_match_level'] = None
                step_log['matched_templates'] = []
                log_data.append(step_log)
                continue
            
            step_log['matched_anything'] = True
            
            best_level = results[0]['level']
            matches_per_level[best_level] += 1
            
            retrieved_hashes = {res['hash'] for res in results}
            is_hit = true_hash in retrieved_hashes
            step_log['is_hit'] = is_hit

            if is_hit:
                correct_per_level[best_level] += 1
                # Find the actual best level for the true hash
                for res in results:
                    if res['hash'] == true_hash:
                        step_log['best_match_level'] = res['level']
                        break
                # For successful hits, we don't need to log all matched templates
                step_log['matched_templates'] = []
            else:
                step_log['best_match_level'] = None
                # For failures, log the top 10 matched templates for debugging
                matched_templates_log = []
                for res in results[:10]: # Log only top 10 for failures
                    tpl_hash = res['hash']
                    matched_templates_log.append({
                        'hash': tpl_hash,
                        'smiles': res['smarts'],
                        'level': res['level'],
                        'signature': retriever.signature_library.get(tpl_hash)
                    })
                step_log['matched_templates'] = matched_templates_log
            
            log_data.append(step_log)

    # --- Print Final Report in the new, clear format ---
    print("\n" + "="*60)
    print("      Template Retrieval Validation Report")
    print("="*60)
    
    total_evaluated = stats['total_steps'] - stats['skipped_steps']
    
    # --- UPDATED: Print detailed skipped reasons BEFORE the early exit ---
    print(f"Total Routes Processed: {len(dataset)}")
    print(f"Total Reaction Steps: {stats['total_steps']}")
    print(f"Skipped Steps (Total): {stats['skipped_steps']}")
    if stats['skipped_steps'] > 0:
        print(f"  - Reason: True Hash Not Found = {skipped_no_hash}")
        print(f"  - Reason: Center Indices Empty = {skipped_no_center}")
        print(f"  - Reason: True Template Has No Signature = {skipped_no_true_signature}")
    print(f"Total Steps Evaluated: {total_evaluated}")
    print("-" * 60)

    if total_evaluated == 0:
        print("No valid steps were evaluated.")
        # --- NEW: Add a suggestion for the most likely fix ---
        if skipped_no_true_signature > 0 and skipped_no_true_signature == stats['skipped_steps']:
             print("\n💡 HINT: It seems all steps were skipped because the true template signatures were not found.")
             print("   This usually means the `center_signatures.json` file is outdated.")
             print("   Please re-run `python data/build_center_map.py` to regenerate the signature library with the latest logic.")
        return
        
    # Level 1
    l1_matches = matches_per_level.get(1, 0)
    l1_correct = correct_per_level.get(1, 0)
    l1_match_rate = (l1_matches / total_evaluated) * 100 if total_evaluated > 0 else 0
    l1_recall = (l1_correct / total_evaluated) * 100 if total_evaluated > 0 else 0
    print("🟢 Level 1 (强匹配) 结果:")
    print(f"  - 匹配成功步骤数 = {l1_matches}")
    print(f"  - 真模板命中 = {l1_correct}")
    print(f"  - 匹配成功率 = {l1_match_rate:.2f}% ({l1_matches}/{total_evaluated})")
    print(f"  - 召回率 = {l1_recall:.2f}% ({l1_correct}/{total_evaluated})")
    print("-" * 20)

    # Level 2
    l2_matches = matches_per_level.get(2, 0)
    l2_correct = correct_per_level.get(2, 0)
    l2_match_rate = (l2_matches / total_evaluated) * 100 if total_evaluated > 0 else 0
    l2_recall = (l2_correct / total_evaluated) * 100 if total_evaluated > 0 else 0
    print("🟡 Level 2 (弱匹配) 结果:")
    print(f"  - 匹配成功步骤数 = {l2_matches}")
    print(f"  - 真模板命中 = {l2_correct}")
    print(f"  - 匹配成功率 = {l2_match_rate:.2f}% ({l2_matches}/{total_evaluated})")
    print(f"  - 召回率 = {l2_recall:.2f}% ({l2_correct}/{total_evaluated})")
    print("-" * 20)

    # Level 3
    l3_matches = matches_per_level.get(3, 0)
    l3_correct = correct_per_level.get(3, 0)
    l3_match_rate = (l3_matches / total_evaluated) * 100 if total_evaluated > 0 else 0
    l3_recall = (l3_correct / total_evaluated) * 100 if total_evaluated > 0 else 0
    print("🔴 Level 3 (最弱匹配) 结果:")
    print(f"  - 匹配成功步骤数 = {l3_matches}")
    print(f"  - 真模板命中 = {l3_correct}")
    print(f"  - 匹配成功率 = {l3_match_rate:.2f}% ({l3_matches}/{total_evaluated})")
    print(f"  - 召回率 = {l3_recall:.2f}% ({l3_correct}/{total_evaluated})")
    print("-" * 60)

    # Failures
    no_match_count = stats.get('no_match_found', 0)
    print("⚫ 失败步骤:")
    print(f"  - 无任何匹配的步骤数 = {no_match_count}")
    print("="*60)

    # --- NEW: Add statistics on the number of matches per step ---
    if all_match_counts:
        import numpy as np
        print("\n" + "-"*60)
        print("--- 每步匹配到的候选模板数量统计 ---")
        print(f"  - 平均数量: {np.mean(all_match_counts):.2f}")
        print(f"  - 最少数量: {np.min(all_match_counts)}")
        print(f"  - 最多数量: {np.max(all_match_counts)}")
        print("="*60)

    # --- NEW: Save the final statistics to a JSON file ---
    stats_summary = {
        'total_steps': stats['total_steps'],
        'skipped_steps': stats['skipped_steps'],
        'total_evaluated': total_evaluated,
        'level1_matches': l1_matches,
        'level1_correct': l1_correct,
        'level2_matches': l2_matches,
        'level2_correct': l2_correct,
        'level3_matches': l3_matches,
        'level3_correct': l3_correct,
        'no_match_found': no_match_count
    }
    print(f"\nSaving final statistics to {args.stats_path}...")
    try:
        with open(args.stats_path, 'w') as f:
            json.dump(stats_summary, f, indent=2)
        print("Statistics file saved successfully.")
    except Exception as e:
        print(f"Error saving statistics file: {e}")

    # --- NEW: Save the detailed log to a JSON file ---
    print(f"\nSaving detailed log to {args.log_path}...")
    try:
        with open(args.log_path, 'w') as f:
            json.dump(log_data, f, indent=2)
        print("Log file saved successfully.")
    except Exception as e:
        print(f"Error saving log file: {e}")

    # --- NEW: Filter and save only the failed cases to a separate file ---
    failed_log_data = [entry for entry in log_data if not entry.get('is_hit', False)]
    
    print(f"\nSaving {len(failed_log_data)} failed match examples to {args.failures_log_path}...")
    try:
        with open(args.failures_log_path, 'w') as f:
            json.dump(failed_log_data, f, indent=2)
        print("Failures log file saved successfully.")
    except Exception as e:
        print(f"Error saving failures log file: {e}")


if __name__ == "__main__":
    main()
