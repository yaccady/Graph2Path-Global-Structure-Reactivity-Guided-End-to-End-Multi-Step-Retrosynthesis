import json
import os
import argparse
from tqdm import tqdm

def clean_bond_signatures(input_path: str, output_path: str):
    """
    Reads a signature library with dynamic bond orders (e.g., ("S", "D")) and
    converts it to a static library by only keeping the product's bond state (the second element).
    """
    print(f"--- Starting Signature Cleaning Process ---")
    
    # --- 1. Load the dynamic signature library ---
    try:
        print(f"Loading dynamic signatures from: {input_path}")
        with open(input_path, 'r') as f:
            dynamic_signatures = json.load(f)
        print(f"Successfully loaded {len(dynamic_signatures)} signatures.")
    except FileNotFoundError:
        print(f"FATAL: Input signature file not found at {input_path}")
        return
    except json.JSONDecodeError as e:
        print(f"FATAL: Error decoding JSON from {input_path}. Details: {e}")
        return

    # --- 2. Create the new static signature library ---
    static_signatures = {}
    print("Converting signatures to static format...")

    for tpl_hash, signature in tqdm(dynamic_signatures.items(), desc="Cleaning Signatures"):
        new_signature = {
            "center_atoms": signature.get("center_atoms", {})
        }
        
        # --- 3. Clean the center_bonds ---
        new_bonds = {}
        if "center_bonds" in signature:
            for bond_key, bond_data in signature["center_bonds"].items():
                new_bond_data = bond_data.copy()
                order = new_bond_data.get("order")
                
                # The core logic: if order is a list/tuple, keep the second element.
                if isinstance(order, (list, tuple)) and len(order) == 2:
                    new_bond_data["order"] = order[1] # Keep the product's state
                
                new_bonds[bond_key] = new_bond_data
        
        new_signature["center_bonds"] = new_bonds
        static_signatures[tpl_hash] = new_signature

    # --- 4. Save the new static signature library ---
    print(f"\nSaving cleaned static signatures to: {output_path}")
    try:
        # Ensure the output directory exists
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(static_signatures, f, indent=2)
        print("Successfully saved the cleaned signature library.")
    except Exception as e:
        print(f"FATAL: Could not save the output file. Details: {e}")

    print("\n--- Cleaning Process Complete ---")

def main():
    parser = argparse.ArgumentParser(description="Clean a dynamic signature library into a static one.")
    parser.add_argument(
        '--input_path', 
        type=str, 
        default='data/1000s_new/center_signatures.json',
        help='Path to the input signature library with dynamic bond orders (tuples).'
    )
    parser.add_argument(
        '--output_path', 
        type=str, 
        default='data/1000s_new/center_signatures_static.json',
        help='Path to save the cleaned, static signature library.'
    )
    args = parser.parse_args()
    
    clean_bond_signatures(args.input_path, args.output_path)

if __name__ == "__main__":
    main()
