import json
import pandas as pd
import math
from tqdm import tqdm
import sys

# Increase recursion limit for deeply nested JSON structures
sys.setrecursionlimit(2000)

# Global dictionary to store the minimum depth found for each molecule (SMILES)
# This acts as a cache (memoization) to avoid re-computing depths.
molecule_info = {}

def get_mol_depth(node):
    """
    Recursively calculates the minimum synthesis depth for a molecule node.
    - Depth 0 for in-stock molecules.
    - Depth of a product is 1 + max(depth of its precursors).
    The function updates the global `molecule_info` dictionary.
    """
    if node.get("type") != "mol":
        return -1 # Should only be called on molecule nodes

    smiles = node["smiles"]

    # Base case: If molecule is in stock, its depth is 0.
    if node.get("in_stock"):
        if smiles not in molecule_info or molecule_info[smiles]['depth'] > 0:
            molecule_info[smiles] = {'depth': 0, 'in_stock': True}
        return 0

    # If the molecule is not in stock but we have already computed its depth,
    # we can return the cached value.
    if smiles in molecule_info:
        return molecule_info[smiles]['depth']

    # Recursive step: If not in stock, its depth depends on its children.
    if "children" not in node or not node["children"]:
        return float('inf') # Not in stock and no synthesis route

    reaction_node = node["children"][0]
    precursors = reaction_node.get("children", [])
    if not precursors:
        return float('inf') # Reaction with no precursors

    max_precursor_depth = -1
    for precursor_node in precursors:
        depth = get_mol_depth(precursor_node)
        if depth > max_precursor_depth:
            max_precursor_depth = depth

    if max_precursor_depth == float('inf'):
        current_depth = float('inf')
    else:
        current_depth = 1 + max_precursor_depth

    # Update the global dictionary with the minimum depth found so far.
    if smiles not in molecule_info or current_depth < molecule_info[smiles]['depth']:
        molecule_info[smiles] = {'depth': current_depth, 'in_stock': False}
        
    return current_depth


def main():
    """
    Main function to load data, process all routes, and save the dataset.
    """
    input_file = "reward/all_routes.json"
    output_file = "reward/accessibility_dataset.csv"

    print(f"Loading {input_file}... (This may take a while for a 1.3GB file)")
    try:
        with open(input_file, 'r') as f:
            all_routes = json.load(f)
    except FileNotFoundError:
        print(f"Error: {input_file} not found. Please make sure the file is in the correct directory.")
        return
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from {input_file}. The file might be corrupted.")
        return
    print("JSON file loaded successfully.")

    print("Processing synthesis routes to calculate minimum depths...")
    for route in tqdm(all_routes, desc="Routes"):
        get_mol_depth(route)
    print("Finished processing routes.")
    
    # Convert the results to a list of dictionaries for DataFrame creation
    records = []
    for smiles, data in molecule_info.items():
        if data['depth'] != float('inf'):
            records.append({
                'SMILES': smiles,
                'depth': data['depth'],
                'in_stock': data['in_stock']
            })
    
    print(f"Found {len(records)} unique molecules with finite synthesis depths.")

    if not records:
        print("No molecules found. Exiting.")
        return

    # Create a pandas DataFrame from the results
    df = pd.DataFrame(records)
    
    # --- Calculate Accessibility Score ---
    alpha = 0.2
    
    def calculate_score(depth):
        return math.exp(-alpha * depth)

    print(f"Calculating accessibility scores with alpha={alpha}...")
    df['accessibility_score'] = df['depth'].apply(calculate_score)
    
    # Save the final dataset to a CSV file.
    df.to_csv(output_file, index=False)
    
    print(f"\nDataset successfully saved to {output_file}")
    print("\n--- Dataset Preview ---")
    print(df.head())
    print("\n--- Depth Distribution ---")
    print(df['depth'].value_counts().sort_index().head(10))


if __name__ == "__main__":
    main()
