import argparse
import sys
import re

try:
    from rdkit import Chem
    from rdkit.Chem import Draw
    from rdkit.Chem import rdChemReactions
except ImportError:
    print("RDKit is not installed. Please install it using 'pip install rdkit-pypi'", file=sys.stderr)
    sys.exit(1)

def visualize_item(item_string, output_file, add_indices=False):
    """
    Generates an image of a molecule or a reaction.
    Single molecules are rendered in black and white. Reactions will use default RDKit colors
    due to a limitation in the high-level drawing function.
    Atom map numbers are automatically removed for a cleaner visualization.

    Args:
        item_string (str): The molecule or reaction SMILES/SMARTS string.
        output_file (str): The path to save the output image.
        add_indices (bool): Whether to display atom indices on the molecule.
    """
    try:
        # Remove atom map numbers (e.g., ":1", ":2") for a clean visualization
        clean_item_string = re.sub(r':\d+', '', item_string)

        if ">>" in clean_item_string:
            # Handle as a reaction.
            # Note: ReactionToImage does not easily support custom color palettes,
            # so it will be rendered with default RDKit colors.
            rxn = rdChemReactions.ReactionFromSmarts(clean_item_string, useSmiles=True)
            rxn.Validate()
            img = Draw.ReactionToImage(rxn, subImgSize=(400, 400))
            print(f"Reaction image saved to {output_file}")
        else:
            # Handle as a single molecule
            mol = Chem.MolFromSmiles(clean_item_string)
            if mol is None:
                mol = Chem.MolFromSmarts(clean_item_string)
            
            if mol is None:
                raise ValueError("Failed to parse molecule string. Please check if it is a valid SMILES or SMARTS.")

            draw_options = Draw.MolDrawOptions()
            draw_options.addAtomIndices = add_indices
            draw_options.bondLineWidth = 1.8
            draw_options.fixedBondLength = 25
            
            # Robustly create a black palette for all atoms present in the molecule
            # This avoids issues with changing attribute names across RDKit versions.
            black_palette = {}
            for atom in mol.GetAtoms():
                black_palette[atom.GetAtomicNum()] = (0, 0, 0) # Set color to black
            draw_options.updateAtomPalette(black_palette)

            img = Draw.MolToImage(mol, size=(500, 500), options=draw_options)
            print(f"Molecule image saved to {output_file}")
        
        img.save(output_file)
        
    except Exception as e:
        print(f"Error processing string: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Visualize a molecule or reaction from a SMILES/SMARTS string and save it as an image.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "item_string", 
        type=str, 
        help="The molecule or reaction string in SMILES or SMARTS format.\n"
             "Example (Molecule): 'CCO' for ethanol\n"
             "Example (Reaction): '[CH3:1][C:2](=[O:3])[OH:4].[CH3:5][NH2:6]>>[CH3:1][C:2](=[O:3])[NH:6][CH3:5].[H:4][OH]'"
    )
    parser.add_argument(
        "-o", "--output", 
        type=str, 
        default="molecule.png", 
        help="Output image file path (e.g., molecule.png). Supported formats depend on Pillow (e.g., png, jpg)."
    )
    
    parser.add_argument(
        "-i", "--indices",
        action="store_true",
        help="Display atom indices on the molecule (not supported for reactions)."
    )
    
    args = parser.parse_args()
    
    visualize_item(args.item_string, args.output, args.indices)
