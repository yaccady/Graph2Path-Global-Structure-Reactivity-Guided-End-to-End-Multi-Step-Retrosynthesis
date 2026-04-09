import pickle
import random
import re
import traceback
from collections import namedtuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm
from retrosynformer.utils import reward_functions
from .environment import RetroGymEnvironment
from .utils import utils
from retrosynformer.utils import canonicalize_prod
from retrosynformer.can import canonicalize_prod_for_tree as CanTree

# 我们需要从 g2e_mol_features 导入图特征提取函数, 但不再需要 BOND_FDIM
from .utils.g2e_mol_features import get_atom_features, get_bond_features
import networkx as nx


import os
import sys
# This line must be before any imports from numpy, scipy, torch, etc.
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from reward.train_accessibility_predictor import AccessibilityPredictor


from rdkit import Chem
from torch_geometric.data import Data, Batch
import rdchiral.main as rdchiral
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*') # Suppress RDKit warnings for cleaner output


def rdkit_mol_to_networkx_graph(mol):
    """Converts an RDKit molecule to a NetworkX graph."""
    G = nx.Graph()
    for atom in mol.GetAtoms():
        G.add_node(atom.GetIdx())
    for bond in mol.GetBonds():
        G.add_edge(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
    return G


def mol_to_pyg_graph(mol: Chem.Mol, atom_activity_scores: list = None, center_bonds_indices: list = None, tau: float = 2.0, dataset=None):
    """
    Converts an RDKit Mol object into a torch_geometric.data.Data object,
    and adds atom/bond activity fields based on pre-calculated scores.
    """
    if mol is None:
        return None
    
    num_atoms = mol.GetNumAtoms()

    # --- NEW: Directly use the pre-calculated graded activity scores ---
    if atom_activity_scores is not None and len(atom_activity_scores) == num_atoms:
        # The scores are pre-calculated, just convert them to a tensor.
        # The scores are integers, but activity is usually float for the model.
        atom_activities = torch.tensor(atom_activity_scores, dtype=torch.float32)
    else:
        # Fallback for cases where scores are not provided or have a mismatch.
        atom_activities = torch.zeros(num_atoms, dtype=torch.float32)

    # Get node features
    # NOTE: The original version of the file separated categorical and continuous features.
    # We are now assuming a simplified feature extraction that was present in other versions.
    # If get_atom_features returns a tuple, this will need to be adjusted.
    # For now, we revert to the most complex version's feature extraction which separates cat/cont.
    atom_features_cat, atom_features_cont = [], []
    for atom in mol.GetAtoms():
        # Passing None for electronegativity_map as it's no longer loaded.
        # The feature extraction function should handle this gracefully.
        cat, cont = get_atom_features(atom, electronegativity_map=None)
        atom_features_cat.append(cat)
        atom_features_cont.append(cont)
    
    x_cat = torch.tensor(atom_features_cat, dtype=torch.long)
    x_cont = torch.tensor(atom_features_cont, dtype=torch.float32)

    # Get edge features, edge index, and NEW bond activities
    edge_indices, edge_features_cat, edge_features_cont, edge_activities = [], [], [], []

    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edge_indices.extend([(i, j), (j, i)])
        
        # Passing None for bond_energy_map as it's no longer loaded.
        cat, cont = get_bond_features(bond, bond_energy_map=None)
        edge_features_cat.extend([cat, cat])
        edge_features_cont.extend([cont, cont])

        bond_activity = (atom_activities[i] + atom_activities[j]) / 2.0
        edge_activities.extend([bond_activity, bond_activity])
    
    if not edge_indices:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr_cat = torch.empty((0, len(edge_features_cat[0]) if edge_features_cat else 4), dtype=torch.long)
        edge_attr_cont = torch.empty((0, len(edge_features_cont[0]) if edge_features_cont else 1), dtype=torch.float32)
        edge_activity = torch.empty((0,), dtype=torch.float32)
    else:
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_attr_cat = torch.tensor(edge_features_cat, dtype=torch.long)
        edge_attr_cont = torch.tensor(edge_features_cont, dtype=torch.float32)
        edge_activity = torch.tensor(edge_activities, dtype=torch.float32)
    
    graph_obj = Data(smiles=Chem.MolToSmiles(mol),
                     num_nodes=num_atoms,
                     x_cat=x_cat, x_cont=x_cont,
                     edge_index=edge_index,
                     edge_attr_cat=edge_attr_cat, edge_attr_cont=edge_attr_cont)
    graph_obj.atom_activity = atom_activities.unsqueeze(-1)
    graph_obj.edge_activity = edge_activity.unsqueeze(-1)
    
    return graph_obj


def smiles_to_pyg_graph(smiles: str, atom_activity_scores: list = None, center_bonds_indices: list = None, tau: float = 2.0, dataset=None):
    """
    Converts a SMILES string into a torch_geometric.data.Data object by
    first converting it to an RDKit Mol and then calling mol_to_pyg_graph.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return mol_to_pyg_graph(mol, atom_activity_scores, center_bonds_indices, tau, dataset)

##############################################################


class RouteDatasetTorch(Dataset):
    def __init__(
        self,
        data,
        reward_col,
        action_dim,
        shuffle=False,
        drop_duplicates=True,
        config = None,
    ):
        self.data_full = data
        self.config = config # Store config
        self.tau = self.config["model"]["tau"]
        self._ccdr_exception_printed = False
        print(self.data_full.columns)
        if drop_duplicates:
            self.data = self.data_full.drop_duplicates(subset=["target"])
        else:
            self.data = self.data_full

        # --- FIX: Filter out rows with invalid targets (e.g., empty lists) ---
        # A target is problematic if it's a list instead of a SMILES string.
        # We found this happens for some routes and causes a ValueError during comparison.
        # This code identifies and removes these malformed rows.
        is_problematic_mask = self.data['target'].apply(lambda t: isinstance(t, list))
        num_problematic = is_problematic_mask.sum()

        if num_problematic > 0:
            print(f"\n[Data Warning] Found and skipped {num_problematic} route(s) with invalid, list-like 'target' values to prevent a crash.\n")
            self.data = self.data[~is_problematic_mask].reset_index(drop=True)

        if shuffle:
            random.shuffle(self.data)
        
        self.raw_states = self.data.states.tolist()

        '''
        self.target_routes = [
            self.data_full[self.data_full["target"] == target]["dict"].tolist()
            for target in self.data["target"].tolist()
        ]
        '''

        self.target_routes = [
            self.data_full[self.data_full["target"] == target]["dict"].tolist()
            for target in self.data["target"].tolist()
        ]




        self.action_labels = self.data.actions.tolist()
        self.actions = [
            torch.nn.functional.one_hot(torch.tensor(actions), action_dim)
            for actions in self.data.actions.tolist()
        ]

        # --- NEW: Load reaction center indices, replacing multi-hot labels ---
        self.reaction_center_atoms_indices = []
        if "reaction_centers_atom" in self.data.columns:
            self.reaction_center_atoms_indices = self.data.reaction_centers_atom.tolist()
        else:
            self.reaction_center_atoms_indices = [[] for _ in range(len(self.data))]

        self.reaction_center_edges_indices = []
        if "reaction_centers_edge" in self.data.columns:
            self.reaction_center_edges_indices = self.data.reaction_centers_edge.tolist()
        else:
            # Create a placeholder if the column doesn't exist
            self.reaction_center_edges_indices = [[] for _ in range(len(self.data))]
        ##############################################################
        # 为每个状态中的所有分子（最多2个）创建图
        ##############################################################
        self.states = []
        self.num_mols_per_state = []

        for i, state_sequence in enumerate(tqdm(self.raw_states, desc="Converting SMILES to graphs")):
            graph_sequence = []
            num_mols_in_seq = []
            for j, molecules_in_state in enumerate(state_sequence):
                count = 0
                if molecules_in_state:
                    for mol_idx, smiles in enumerate(molecules_in_state[:2]): # 最多取2个分子
                        if smiles:
                            center_atoms_for_mol = []
                            center_bonds_for_mol = []
                            # Reaction center labels only apply to the product of the reaction, 
                            # which is assumed to be the first molecule in the state list.
                            if mol_idx == 0:
                                if self.reaction_center_atoms_indices and i < len(self.reaction_center_atoms_indices) and j < len(self.reaction_center_atoms_indices[i]):
                                    center_atoms_for_mol = self.reaction_center_atoms_indices[i][j]
                                if self.reaction_center_edges_indices and i < len(self.reaction_center_edges_indices) and j < len(self.reaction_center_edges_indices[i]):
                                    center_bonds_for_mol = self.reaction_center_edges_indices[i][j]
                            
                            graph = smiles_to_pyg_graph(
                                smiles, 
                                atom_activity_scores=center_atoms_for_mol,
                                center_bonds_indices=center_bonds_for_mol,
                                tau=self.tau,
                                dataset=self
                            )
                            if graph:
                                graph_sequence.append(graph)
                                count += 1
                num_mols_in_seq.append(count)
            self.states.append(graph_sequence)
            self.num_mols_per_state.append(num_mols_in_seq)
        if self.config and self.config['train']['use_learned_reward']:
            print("Using learned accessibility model for reward calculation...")
            device = torch.device(self.config["train"]["device"])
            
            # Load the trained accessibility predictor model
            predictor_path = self.config['train']['accessibility_predictor_path']
            self.accessibility_predictor = AccessibilityPredictor().to(device)
            self.accessibility_predictor.load_state_dict(torch.load(predictor_path, map_location=device))
            self.accessibility_predictor.eval()

            self.rewards = self._calculate_learned_rewards()
        else:
            print("Using original reward column from dataset.")
            self.rewards = [
                torch.tensor(reward).unsqueeze(-1)
                for reward in self.data[reward_col].tolist()
            ]
        # 时间步和掩码必须基于状态的数量，而不是图的数量
        self.timesteps = [
            torch.arange(len(state_sequence)).unsqueeze(1) for state_sequence in self.raw_states
        ]
        self.attention_mask = [
            torch.ones(len(state_sequence)).unsqueeze(1) for state_sequence in self.raw_states
        ]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, key):
        """
        Returns a tuple of the following:
        (states, actions, rewards, timesteps, attention_mask, action_labels, labels, num_mols_per_state)
        """
        # --- MODIFIED: Removed reaction_center_labels ---
        return (
            self.states[key],
            self.actions[key],
            self.rewards[key],
            self.timesteps[key],
            self.attention_mask[key],
            self.action_labels[key],
            self.target_routes[key],
            self.num_mols_per_state[key],
        )
    def _calculate_learned_rewards(self):
        """
        Calculates rewards for each step in each route using the learned model.
        """
        new_rewards_list = []
        device = next(self.accessibility_predictor.parameters()).device

        with torch.no_grad():
            for state_sequence in tqdm(self.raw_states, desc="Calculating learned rewards"):
                sequence_rewards = []
                # The first state is the final target, reward is not as meaningful.
                # We can assign a default or calculate it. Let's calculate it.
                for i, molecules_in_state in enumerate(state_sequence):
                    if not molecules_in_state or not molecules_in_state[0]:
                        # Handle empty states if they exist
                        sequence_rewards.append(0.0)
                        continue

                    # The "reward" for a state is the accessibility of the molecule(s) in it.
                    # The first molecule is the primary one to consider.
                    target_mol_smiles = molecules_in_state[0]
                    
                    # We pass dummy indices here because this is just for reward calculation
                    graph = smiles_to_pyg_graph(
                        target_mol_smiles, 
                        center_atom_indices=[], 
                        center_bonds_indices=[],
                        tau=self.config["model"]["tau"], # Pass tau directly
                        dataset=self
                    )
                    if graph is None:
                        sequence_rewards.append(0.0) # Assign 0 if molecule can't be processed
                        continue
                    
                    batch = Batch.from_data_list([graph]).to(device)
                    score = self.accessibility_predictor(batch).item()
                    sequence_rewards.append(score)

                # For Decision Transformer, we often care about the reward *obtained* after an action.
                # A common setup is that the reward at timestep t is for the state at t.
                # Here, we directly use the state's value as its reward.
                new_rewards_list.append(torch.tensor(sequence_rewards).unsqueeze(-1))
                
        return new_rewards_list

    def get_all_target_routes(self, target):
        return self.data_full[self.data_full["target"] == target]["dict"].tolist()


def collate_fn(data):
    """
    一个自定义的collate函数，现在可以处理：
    1. 将一批中的所有图打包成一个大的图。
    2. 创建一个指示器，标记哪些图属于哪个状态。
    3. 填充常规的张量数据。
    """
    (
        states_list,
        actions_list,
        rewards_list,
        timesteps_list,
        attention_mask_list,
        action_labels,
        labels,
        num_mols_per_state_list,
    ) = zip(*data)

    # 1. 将所有序列中的所有图展平成一个列表
    flat_graphs = [graph for seq in states_list for graph in seq]
    states_batch = Batch.from_data_list(flat_graphs)

    # 2. 创建状态指示器
    state_idx = 0
    state_indicator_list = []
    for num_mols_in_seq in num_mols_per_state_list:
        for num_mols in num_mols_in_seq:
            # 如果一个状态有 num_mols 个分子，我们重复 state_idx num_mols 次
            state_indicator_list.extend([state_idx] * num_mols)
            state_idx += 1
    state_indicator = torch.tensor(state_indicator_list, dtype=torch.long)

    # 3. 填充张量数据
    max_len = max(len(s) for s in actions_list)

    def pad_and_stack(tensor_list, max_len):
        padded_tensors = []
        for t in tensor_list:
            pad_size = max_len - t.shape[0]
            if pad_size > 0:
                padding = torch.zeros(pad_size, *t.shape[1:], dtype=t.dtype)
                padded_tensors.append(torch.cat([t, padding], dim=0))
            else:
                padded_tensors.append(t)
        return torch.stack(padded_tensors)

    actions_batch = pad_and_stack(actions_list, max_len)
    rewards_batch = pad_and_stack(rewards_list, max_len)
    timesteps_batch = pad_and_stack(timesteps_list, max_len)
    attention_mask_batch = pad_and_stack(attention_mask_list, max_len)


    # 4. 重新组装批次
    return (
        states_batch,
        state_indicator,
        actions_batch,
        rewards_batch,
        timesteps_batch,
        attention_mask_batch,
        action_labels,
        labels,
    )


class RouteDataset:
    def __init__(
        self, routes_path, building_block_path, templates_path, template_library
    ):
        self.building_blocks = set(
            pd.read_csv(building_block_path)["inchi_key"].tolist()
        )
        #self.templates_df存储模板信息,存储的是整个templates_path
        self.templates_df = pd.read_pickle(templates_path)
        #templates存储的df的smiles信息，也就是模板的smiles
        self.templates = list(self.templates_df["smiles"])
        print("n templates: ", len(self.templates))
        print("n templates_df: ", len(self.templates_df))

        #开始提取library
        template_library = pd.read_csv(template_library, sep=",")
        #library的c存储小数据集的模板哈希
        self.template_library = template_library[
            template_library["template_hash_corr"].isin(list(self.templates_df["hash"]))
        ]
        if type(routes_path) == str:
            with open(routes_path, "rb") as file:
                self.routes = pickle.load(file)
        else:
            for r_path in routes_path:
                with open(routes_path, "rb") as file:
                    self.routes = pickle.load(file)

        self.Route = namedtuple(
            "Route",
            "dict reconstructed_dict target states actions reward_general reward_specific depth",
        )

        #先从library中提取出reaction_hash到template_corr_hash的映射
        self.reaction_hash2template_general_hash = (
            get_reaction_hash2template_general_hash(self.template_library)
        )

        #再从templates_path中提取出template_corr_hash到template_corr的映射
        self.template_general_hash2template_general = (
            get_template_general_hash2template_general(self.templates_df)
        )
        #最后形成
        self.corr_hash2idx = {
            row["hash"]: idx for idx, row in self.templates_df.iterrows()
        }
        #建立一个快速查询的映射表，把模板的哈希（hash）映射为它在模板列表中的 索引编号（动作编号）。这就是你后续在 actions 列中保存的「动作 ID」
        #需要注意，这里是从templates_path提取出的，需要关注相应的文件结构
        self.max_steps = 10


    #正式进入数据的处理阶段，核心就是 用 RetroGymEnvironment 重播整条路线，一边播放一边记录 state / action / depth。
    #即把“树”转成“序列”

    def create_route_data(self):
        self.Route = namedtuple(
            "Route",
            "dict reconstructed_dict target states actions reaction_centers_atom reaction_centers_edge reaction_centers_atom_map reward_general depth",
        )
        self.data, self.invalid_routes = [], []
        invalid_routes_count = 0


        class Node:
            """Represents a molecule in the synthesis tree."""
            def __init__(self, smiles: str, parent: 'Node' = None):
                self.smiles = smiles
                self.stable_key = CanTree.stable_key(smiles)
                self.parent = parent
                self.children: list['Node'] = []
                self.is_leaf = False

            def __repr__(self):
                return f"Node({self.smiles[:30]}...)"

        def _build_enhanced_tree(reactions: list[str], building_blocks_keys: set[str]):
            """Builds a tree from a list of reaction SMILES."""
            if not reactions:
                return None, {}

            key_to_node_map = {}
            
            def get_or_create_node(smi):
                key = CanTree.stable_key(smi)
                if key not in key_to_node_map:
                    key_to_node_map[key] = Node(smiles=smi)
                return key_to_node_map[key]

            for rxn_smi in reactions:
                reactants_smi, product_smi = rxn_smi.split(">>")
                product_node = get_or_create_node(product_smi)
                
                for reactant_smi in reactants_smi.split("."):
                    reactant_node = get_or_create_node(reactant_smi)
                    reactant_node.parent = product_node
                    if reactant_node not in product_node.children:
                        product_node.children.append(reactant_node)
            
            # The root of the tree is the product of the first reaction in the pre-ordered list
            root_smi = reactions[0].split(">>")[1]
            root_node = get_or_create_node(root_smi)

            # Post-process to set the is_leaf flag
            for node in key_to_node_map.values():
                if Chem.inchi.MolToInchiKey(Chem.MolFromSmiles(node.smiles)) in building_blocks_keys:
                    node.is_leaf = True
            
            return root_node, key_to_node_map

        def _get_descendant_leaves_smiles(node: Node) -> list[str]:
            """Recursively finds all leaf node SMILES in the subtree of the given node."""
            if node.is_leaf:
                return [node.smiles]
            leaves_smiles = []
            for child in node.children:
                leaves_smiles.extend(_get_descendant_leaves_smiles(child))
            # Use dict.fromkeys to get unique SMILES strings while preserving order
            return list(dict.fromkeys(leaves_smiles))


        # --- NEW HELPER FUNCTION TO COMPUTE REACTION CENTERS ---
        def get_reaction_center(rxn_smi: str):
            """
            Analyzes a reaction SMILES and returns the atom map numbers of the atoms and bonds
            that form the reaction center.
            """
            #print(f"[DEBUG] Getting reaction center for reaction: {rxn_smi}")
            r, p = rxn_smi.split(">>")
            react_mol = Chem.MolFromSmiles(r)
            prod_mol = Chem.MolFromSmiles(p)

            if react_mol is None or prod_mol is None:
                #print(f"[DEBUG] RDKit could not parse SMILES in get_reaction_center. Reactant: '{r}', Product: '{p}'")
                return None, None

            # --- Step 1: Standardize atom maps (same as original) ---
            max_amap = 0
            for mol in [react_mol, prod_mol]:
                for atom in mol.GetAtoms():
                    if atom.GetAtomMapNum() > max_amap:
                        max_amap = atom.GetAtomMapNum()

            for mol in [react_mol, prod_mol]:
                for atom in mol.GetAtoms():
                    if atom.GetAtomMapNum() == 0:
                        max_amap += 1
                        atom.SetAtomMapNum(max_amap)

            # --- Step 2: Extract atom and bond info (same as original) ---
            prod_bonds = utils.get_bond_info(prod_mol)
            react_bonds = utils.get_bond_info(react_mol)
            prod_atoms = utils.get_atom_info(prod_mol)
            react_atoms = utils.get_atom_info(react_mol)

            # --- Step 3: Identify changed atoms and bonds ---
            center_atoms = set()
            center_bonds = [] # Store as tuples of atom map numbers

            # Bonds that are deleted or changed
            for bond_atoms, prod_bond_type in prod_bonds.items():
                if bond_atoms not in react_bonds or prod_bond_type != react_bonds[bond_atoms]:
                    a1, a2 = bond_atoms
                    center_atoms.add(a1)
                    center_atoms.add(a2)
                    center_bonds.append(tuple(sorted(bond_atoms)))

            # Bonds that are added
            '''
            for bond_atoms in react_bonds:
                if bond_atoms not in prod_bonds:
                    a1, a2 = bond_atoms
                    center_atoms.add(a1)
                    center_atoms.add(a2)
                    center_bonds.append(tuple(sorted(bond_atoms)))
            '''
            # Atoms that change properties (charge, chirality, etc.)
            for atom_amap, prod_atom_info in prod_atoms.items():
                if atom_amap in react_atoms and prod_atom_info != react_atoms[atom_amap]:
                    center_atoms.add(atom_amap)
            '''
            # Atoms that are part of leaving groups (only in reactants)
            for atom_amap in react_atoms:
                if atom_amap not in prod_atoms:
                    center_atoms.add(atom_amap)
            '''
            # Atoms that are new in the product (should be rare in retro, but for completeness)
            for atom_amap in prod_atoms:
                if atom_amap not in react_atoms:
                    center_atoms.add(atom_amap)

            # --- Convert map numbers to atom indices of the product molecule ---
            mapnum_to_idx = {atom.GetAtomMapNum(): atom.GetIdx() for atom in prod_mol.GetAtoms()}

            center_atom_indices = sorted([mapnum_to_idx[m] for m in center_atoms if m in mapnum_to_idx])
            
            center_bond_indices = []
            # Use set to handle potential duplicates before creating index-based tuples
            for bond_mapnums in set(center_bonds):
                m1, m2 = bond_mapnums
                if m1 in mapnum_to_idx and m2 in mapnum_to_idx:
                    idx1 = mapnum_to_idx[m1]
                    idx2 = mapnum_to_idx[m2]
                    center_bond_indices.append(tuple(sorted((idx1, idx2))))

            # Return sorted lists of unique indices and bond tuples
            return center_atom_indices, sorted(list(set(center_bond_indices))), sorted(list(center_atoms))


        #接受一个全是反应的列表，返回一个全是反应的列表，每个反应都是整体归一的反应    
        def can_for_tree(reactions_can_for_one_reaction):

            reactions_can_for_tree = []
            reactions_can_for_tree, global_map = CanTree.remap_path(reactions_can_for_one_reaction)
            

            return reactions_can_for_tree



        def get_product_to_centers_map(route_dict, template_lookup):
            product_to_centers_atom = {}
            product_to_centers_edge = {}
            product_to_centers_atom_map = {}
            product_ori_to_canproduct = {}
            product_no_MMP_to_product_ori = {}
            '''
            roduct_to_centers_atom: 产物SMILES -> 单步反应中心原子索引列表
            product_to_centers_edge: 产物SMILES -> 单步反应中心化学键索引列表
            product_to_centers_atom_map: 产物SMILES -> 单步反应中心原子映射编号列表
            product_ori_to_canproduct: 原始产物SMILES -> 规范化产物SMILES
            product_no_MMP_to_product_ori: 无需MMP的产物SMILES -> 原始产物SMILES
            '''

            reactions_can_for_one_reaction = []
            try:
                reactions = utils.route_to_list(route_dict)
                #遍历每一条反应,为每一个反应进行单独的归一化   
                for reaction in reactions:
                    r, p = reaction['smiles'].split(">>")
                    #r,p是反应中直接提取的反应物和产物
                    #r_no_MMP,p_no_MMP = reaction['reaction_smiles'].split(">>")
                    canon_mol = Chem.MolFromSmiles(canonicalize_prod.canonicalize_prod111(p))
                    
                    correspondence = canonicalize_prod.infer_correspondence(p)
                    
                    rmol = Chem.MolFromSmiles(r)
                    #进行单步反应的归一化
                    for atom in rmol.GetAtoms():
                        atomnum = atom.GetAtomMapNum()
                        if atomnum in correspondence:
                            newatomnum = correspondence[atomnum]
                            atom.SetAtomMapNum(newatomnum)
                    max_amap = max([atom.GetAtomMapNum() for atom in rmol.GetAtoms()])
                    for atom in rmol.GetAtoms():
                        if atom.GetAtomMapNum() == 0:
                            atom.SetAtomMapNum(max_amap + 1)
                            max_amap += 1
                            

                    rmol = Chem.MolFromSmiles(Chem.MolToSmiles(rmol))
                    rxn_smi_new = Chem.MolToSmiles(rmol) + ">>" + Chem.MolToSmiles(canon_mol)
                    reaction['can_for_one_reaction'] = rxn_smi_new
                    reactions_can_for_one_reaction.append(rxn_smi_new)
                #遍历每一条反应,为每一个反应进行单独的归一化 
                
                #将反应单独提取，并进行整体归一
                can_for_whole_tree_reactions = []
                can_for_whole_tree_reactions = can_for_tree(reactions_can_for_one_reaction)
                #截止到现在，can_for_whole_tree_reactions存储了当前路径所有路径统一后的反应
                #得到每个分子的在库原料分子必须从这里动手
                
                building_blocks = self.building_blocks
                root_node, key_to_node_map = _build_enhanced_tree(can_for_whole_tree_reactions, building_blocks)
                #截止到现在，root_node是树的根节点，key_to_node_map是每个分子对应的节点

                # For each non-leaf node, find all its descendant leaves' SMILES.
                # --- NEW LOGIC: Group descendant nodes into layers based on their distance from the leaves ---
                def _get_descendants_layered_by_depth_from_leaves(start_node):
                    """
                    Traverses the subtree from start_node and groups all descendant nodes
                    (including start_node) into layers based on their height from the furthest leaf.
                    Returns a list of lists, where list[0] are the leaves, list[1] are their parents, etc.
                    """
                    # 1. Collect all nodes in the subtree using BFS to ensure parent-before-child order
                    nodes_in_subtree = []
                    queue = [start_node]
                    visited = {start_node.stable_key}
                    while queue:
                        current = queue.pop(0)
                        nodes_in_subtree.append(current)
                        for child in current.children:
                            if child.stable_key not in visited:
                                queue.append(child)
                                visited.add(child.stable_key)

                    # 2. Calculate height for each node (distance to furthest leaf)
                    # A post-order traversal (iterating reversed BFS list) ensures children are processed before parents
                    node_heights = {}
                    for node in reversed(nodes_in_subtree):
                        if node.is_leaf:
                            node_heights[node.stable_key] = 0
                        else:
                            # All children heights are guaranteed to be computed at this point
                            max_child_height = max([node_heights.get(child.stable_key, -1) for child in node.children] or [-1])
                            node_heights[node.stable_key] = 1 + max_child_height

                    # 3. Group node SMILES by their calculated height
                    layers_dict = {}
                    for node in nodes_in_subtree:
                        height = node_heights.get(node.stable_key)
                        if height is not None:
                            if height not in layers_dict:
                                layers_dict[height] = []
                            # Ensure unique SMILES per layer
                            if node.smiles not in layers_dict[height]:
                                 layers_dict[height].append(node.smiles)

                    if not layers_dict:
                        return []

                    # 4. Convert the dictionary to a list of lists, ordered by height from 0 (leaves) up
                    max_height = max(layers_dict.keys())
                    layered_list = [layers_dict.get(h, []) for h in range(max_height + 1)]

                    return layered_list

                node_to_leaves_map = {}
                for node in key_to_node_map.values():
                    if not node.is_leaf:
                        node_to_leaves_map[node.smiles] = _get_descendants_layered_by_depth_from_leaves(node)
                #截止到现在，node_to_leaves_map是每个分子对应的原料分子列表（smiles）

                


                for reaction in reactions:
                    #将整体归一后的反应存回reaction，并进行提取反应中
                    r, p = reaction['smiles'].split(">>")
                    for product_can1 in node_to_leaves_map:
                        if CanTree.stable_key(product_can1) == CanTree.stable_key(p):
                            product_can = product_can1
                    #r,p是反应中直接提取的反应物和产物
                    if Chem.inchi.MolToInchiKey(Chem.MolFromSmiles(p)) in building_blocks:
                        product_can = p
                        continue
                    '''        
                    if product_can == p:
                        continue
                    '''
                    # --- NEW: Logic to calculate integer-graded reaction centers based on synthesis depth ---

                    # Initialize containers to store integer scores for the current product 'p'
                    mol_can = Chem.MolFromSmiles(product_can)
                    # Use integer type for scores, as requested
                    atom_scores = np.zeros(mol_can.GetNumAtoms(), dtype=int) if mol_can else np.array([])
                    bond_scores = {}
                    map_scores = {}

                    # The layers are ordered from leaves (height 0) up to direct precursors.
                    layered_reactants = node_to_leaves_map.get(product_can, [])

                    for i, reactants_layer in enumerate(layered_reactants):
                        # The score is the layer index + 1 (leaves are layer 0 -> score 1)
                        score = i + 1

                        # Construct the reaction SMILES for this layer
                        reaction_smi = ".".join(reactants_layer) + ">>" + product_can
                        
                        # Get the reaction centers for this specific hierarchical reaction
                        center_atoms, center_bonds, center_maps = get_reaction_center(reaction_smi)
                        
                        # Set scores. Since we iterate from leaves upwards, this will effectively
                        # assign the score of the highest-level reaction an atom/bond participates in.
                        if center_atoms and mol_can:
                            valid_indices = [idx for idx in center_atoms if idx < len(atom_scores)]
                            atom_scores[valid_indices] = score
                        
                        if center_bonds:
                            for bond_tuple in center_bonds:
                                bond_scores[bond_tuple] = score
                        
                        if center_maps:
                             for map_num in center_maps:
                                map_scores[map_num] = score

                    # After iterating all layers, store the final graded scores.
                    # Note: This changes the data structure to a list/dict of integer scores.
                    # Downstream code must be adapted to handle this.
                    product_to_centers_atom[p] = list(atom_scores) # np.array to list for pd.DataFrame
                    product_to_centers_edge[p] = bond_scores
                    product_to_centers_atom_map[p] = map_scores
                    
                    r_no_MMP,p_no_MMP = reaction['reaction_smiles'].split(">>")
                    product_ori_to_canproduct[p] = product_can
                    product_no_MMP_to_product_ori[p_no_MMP] = p

                return product_to_centers_atom,product_to_centers_edge,product_to_centers_atom_map,product_ori_to_canproduct,product_no_MMP_to_product_ori





                '''
                for reaction, product_can in zip(reactions,  node_to_leaves_map):
                    #将整体归一后的反应存回reaction，并进行提取反应中心
                    reaction['can_for_whole_tree_reaction'] = ".".join(node_to_leaves_map[product_can]) + ">>" + product_can

                    r, p = reaction['smiles'].split(">>")
                    #r,p是反应中直接提取的反应物和产物
                    r_no_MMP,p_no_MMP = reaction['reaction_smiles'].split(">>")
                    p_can = product_can
                    reaction_center_atoms, reaction_center_bonds, reaction_center_atom_maps = get_reaction_center(reaction['can_for_whole_tree_reaction'])
                    product_to_centers_atom[p] = reaction_center_atoms
                    product_to_centers_edge[p] = reaction_center_bonds
                    product_to_centers_atom_map[p] = reaction_center_atom_maps
                    product_ori_to_canproduct[p] = p_can
                    product_no_MMP_to_product_ori[p_no_MMP] = p

                return product_to_centers_atom,product_to_centers_edge,product_to_centers_atom_map,product_ori_to_canproduct,product_no_MMP_to_product_ori
                '''

                    
            except Exception as e:
                # Print a detailed error message to know which route failed and why
                import traceback
                problematic_smiles = route_dict.get('smiles', 'Unknown SMILES')
                print(f"\n[DEBUG] Error processing reaction centers for route: {problematic_smiles}")
                print(f"      Reason: {e}")
                print("      Full traceback:")
                traceback.print_exc()
                pass
            return product_to_centers_atom,product_to_centers_edge,product_to_centers_atom_map,product_ori_to_canproduct,product_no_MMP_to_product_ori
        # --- END HELPER FUNCTION ---

        if (
            "reaction_hash"
            in self.routes[0]["route"]["children"][0]["metadata"].keys()
        ):

            key_in_route = "reaction_hash"
        elif (
            "template_hash_corr"
            in self.routes[0]["route"]["children"][0]["metadata"].keys()
        ):
            key_in_route = "template_hash_corr"
        
        #开始每一条路径的重建
        #for i in tqdm(range(0, len(self.routes))):

        for i in tqdm(range(0, len(self.routes))):
            
            route = self.routes[i]["route"]
            # --- NEW: Pre-calculate reaction centers for the entire route ---
            product_to_centers_atom,product_to_centers_edge,product_to_centers_atom_map,product_ori_to_canproduct,product_no_MMP_to_product_ori = get_product_to_centers_map(route, self.template_general_hash2template_general)
            #print(f"[DEBUG] product_to_centers_atom: {product_to_centers_atom}")
            #print(f"[DEBUG] product_to_centers_edge: {product_to_centers_edge}")
            #print(f"[DEBUG] product_to_canproduct: {product_to_canproduct}")    
            #使用utils.py中的函数，提取出route中的反应物和产物和反应的哈希值
            product2reactants = utils.get_product2reactants(route)
            product2reaction_hash = utils.get_product2reaction_hash(
                route, hash_col=key_in_route
            )

            #rxn_in_route是一个列表，存储了四个反应信息
            rxn_in_route = utils.route_to_list(route)

            try:
                if key_in_route == "reaction_hash":
                    #收集整条路线上的反应哈希
                    hash_in_route = [r["hash"] for r in rxn_in_route]
                    #把反应哈希映射成模板哈希
                    template_hash_in_route = [
                        self.reaction_hash2template_general_hash[hash]
                        for hash in hash_in_route
                    ]
                    #把模板哈希翻译成实际的模板smiles
                    template_in_route = [
                        self.template_general_hash2template_general[hash]
                        for hash in template_hash_in_route
                    ]
                    #拿第一步反应（树的顶端）的模板哈希，用于环境初始化
                    template_hash = self.reaction_hash2template_general_hash[
                        route["children"][0]["metadata"]["reaction_hash"]
                    ]
                elif key_in_route == "template_hash_corr":
                    template_hash = route["children"][0]["metadata"][
                        "template_hash_corr"
                    ]

                reaction_list = []
                target = route["smiles"]
                #初始化模板
                template = self.template_general_hash2template_general[template_hash]
                

                config = utils.read_config("results2/config.yaml")
                reward_mapping = reward_functions.get_reward_mapping(config)
                env = RetroGymEnvironment(
                    self.building_blocks,
                    self.templates_df,
                    reward_mapping,
                    self.max_steps,
                    process_routes=True,
                )
                env.set_target_compound(target)
                route_done, route_solved, _ = env._check_if_done()
                states_smiles = [[target]]
                actions_route = []
                depths_in_route = [0]

                # 逐步回放
                while not route_done:
                    ################################
                    
                    ################################
                    if key_in_route == "reaction_hash":
                        #product2reaction_hash[]是不同的产物和下面带的反应哈希，template_from_route是反应哈希对应的模板哈希
                        template_from_route = self.reaction_hash2template_general_hash[
                            product2reaction_hash[target]
                        ]
                    elif key_in_route == "template_hash_corr":
                        try:
                            template_from_route = product2reaction_hash[target]
                        except:
                            template_from_route = None
                            route_done = True
                    #重申，template_from_route是这一步反应的模板哈希


                    #最重要的就是这个地方
                    if template_from_route:
                        #根据target取出反应物
                        reactants = product2reactants[target]
                        #根据反应物，调用环境的函数，更新env的奖励，并且调换反应物的位置
                        ordered_reactants, reward, _ = env.step_from_reactants(
                            reactants=reactants
                        )
                        route_done, _, _ = env._check_if_done()
                    #为states添加前两个反应物，更新深度
                    #if not route_done:
                        #states_smiles.append(ordered_reactants[0:2])
                        #depths_in_route.append(env.current_depth)
                    
                    
                    if template_from_route:
                        #如果现在的有针对的模板，也就是还在看反应，就把反映的序号添加到action里面，还有Reactionlist
                        action_idx = self.corr_hash2idx[template_from_route]
                        actions_route.append(action_idx)

                        reaction_list.append(
                            get_reaction_string(ordered_reactants, target)
                        )
                    
                    #如果还没结束，先吧target更新，然后更新一下reconstructed_route

                    if not route_done:
                        target = env.state[-1][0]

                        if len(env.state) >= 2:
                            prev, curr = env.state[-2], env.state[-1]   # 都是子列表
                            if (prev[0] != "<" and env.state_length[-1] == env.state_length[-2]):
                                states_smiles.append([curr[0], prev[0]])  # 注意取索引 0
                                depths_in_route.append(env.current_depth)
                            else:
                                states_smiles.append([curr[0]])
                                depths_in_route.append(env.current_depth)
                        else:
                            states_smiles.append([env.state[-1][0]])
                            depths_in_route.append(env.current_depth)    
                        reconstructed_route = utils.list2route(reaction_list).reaction_tree
                    
                    else:
                        # --- NEW: Build the final reaction_centers list, aligned with states ---
                        reaction_centers_route_atom = []
                        reaction_centers_route_edge = []
                        reaction_centers_route_atom_map = []
                        canproduct_route = []
                        states_canproduct = []
                        for state_mols in states_smiles:
                            # The reaction center corresponds to the primary molecule in the state
                            primary_mol = state_mols[0] if state_mols else None
                            if primary_mol:
                                # Retrieve the pre-calculated centers, default to empty list
                                reaction_centers_route_atom.append(product_to_centers_atom.get(product_no_MMP_to_product_ori.get(primary_mol, ''), []))
                                reaction_centers_route_edge.append(product_to_centers_edge.get(product_no_MMP_to_product_ori.get(primary_mol, ''), []))
                                reaction_centers_route_atom_map.append(product_to_centers_atom_map.get(product_no_MMP_to_product_ori.get(primary_mol, ''), []))
                            else:
                                reaction_centers_route_atom.append([])
                                reaction_centers_route_edge.append([])
                                reaction_centers_route_atom_map.append([])
                        for state_mols in states_smiles:
                            canproduct_route = []
                            for mol in state_mols:
                                canproduct_route.append(product_ori_to_canproduct.get(product_no_MMP_to_product_ori.get(mol, ''), []))
                            states_canproduct.append(canproduct_route)
                            
                        route_data = self.Route(
                            dict=route,
                            reconstructed_dict=reconstructed_route,
                            target=states_canproduct[0],
                            states=states_canproduct,
                            actions=actions_route,
                            reaction_centers_atom=reaction_centers_route_atom, # Add the new data
                            reaction_centers_edge=reaction_centers_route_edge,
                            reaction_centers_atom_map=reaction_centers_route_atom_map,
                            reward_general=env.all_rewards["reward_general"],
                            depth=depths_in_route,
                        )
                        self.data.append(route_data)
            except Exception as e:
                invalid_routes_count += 1
                '''
                print("=" * 60)
                print(f"[错误] 第 {i} 条路线出错")
                print(f"出错类型: {type(e).__name__}")
                print(f"错误详情: {e}")
                print(f"对应的 SMILES: {self.routes[i]['route']['smiles']}")
                print("出错代码位置：")
                traceback.print_exc()  # ✅ 打印完整错误堆栈，包括文件名 + 行号
                print("=" * 60)
                break  # or sys.exit(1)
                '''
            #break
        print("Faild to reconstruct ", invalid_routes_count, " routes.")

        # --- FINAL DEBUG: Check the generated data before returning ---
        if not self.data:
            print("\n[DATA PIPELINE CHECK]ERROR: No data was generated. The 'self.data' list is empty.")
        else:
            total_routes = len(self.data)
            routes_with_atom_centers = 0
            routes_with_bond_centers = 0
            routes_with_atom_map_centers = 0
            total_center_atoms = 0
            total_center_bonds = 0
            total_center_atom_maps = 0
            
            for route_data in self.data:
                if any(route_data.reaction_centers_atom):
                    routes_with_atom_centers += 1
                if any(route_data.reaction_centers_edge):
                    routes_with_bond_centers += 1
                if any(route_data.reaction_centers_atom_map):
                    routes_with_atom_map_centers += 1

                total_center_atoms += sum(len(centers) for centers in route_data.reaction_centers_atom)
                total_center_bonds += sum(len(centers) for centers in route_data.reaction_centers_edge)
                total_center_atom_maps += sum(len(centers) for centers in route_data.reaction_centers_atom_map)
            
            atom_success_rate = (routes_with_atom_centers / total_routes) * 100 if total_routes > 0 else 0
            bond_success_rate = (routes_with_bond_centers / total_routes) * 100 if total_routes > 0 else 0
            atom_map_success_rate = (routes_with_atom_map_centers / total_routes) * 100 if total_routes > 0 else 0

            print("\n" + "="*80)
            print("[DATA PIPELINE CHECK] Final report on generated 'reaction_centers' data:")
            print(f"  - Total routes processed: {total_routes}")
            print("-" * 40)
            print(f"  - Atom Center Indices:")
            print(f"    - Routes with at least one atom center found: {routes_with_atom_centers}")
            print(f"    - Success Rate: {atom_success_rate:.2f}%")
            print(f"    - Total atom centers found across all routes: {total_center_atoms}")
            print("-" * 40)
            print(f"  - Bond Center Indices:")
            print(f"    - Routes with at least one bond center found: {routes_with_bond_centers}")
            print(f"    - Success Rate: {bond_success_rate:.2f}%")
            print(f"    - Total bond centers found across all routes: {total_center_bonds}")
            print("-" * 40)
            print(f"  - Atom Center Maps:")
            print(f"    - Routes with at least one atom map found: {routes_with_atom_map_centers}")
            print(f"    - Success Rate: {atom_map_success_rate:.2f}%")
            print(f"    - Total atom maps found across all routes: {total_center_atom_maps}")
            print("-" * 40)

            if atom_success_rate < 50.0 or bond_success_rate < 50.0: # Using 50% as a threshold for a warning
                print("VERDICT: The data pipeline has low success rate for generating reaction center labels.")
            else:
                print("VERDICT: The data pipeline seems to be generating labels. Any problem might be downstream.")
            print("="*80 + "\n")
        # --- END FINAL DEBUG ---

        return pd.DataFrame(data=self.data)


# Functions for extracting leaves from routes - to be used to create a set of building blocks
def extract_all_leaves(routes: list) -> list:
    leaves = []
    for route in routes:
        leaves.extend(route["route"]["leaves"])

    return list(set(leaves))


def create_building_block_df(leaves: list) -> pd.DataFrame:
    df = pd.DataFrame({"inchi_key": leaves})
    return df


def extract_template_products(available_templates: list, retro: bool = True) -> list:
    product_idx = 0 if retro else 1
    return [t.split(">>")[product_idx] for t in available_templates]


# Create Dictionaries
def get_reaction_string(reactants: list, product: str) -> str:
    return ".".join(reactants) + ">>" + product


def get_reaction2template_hash_general(template_df: pd.DataFrame) -> dict:
    return {
        row["reaction_hash"]: row["template_hash"] for _, row in template_df.iterrows()
    }


def get_reaction_hash2template_general(template_df: pd.DataFrame) -> dict:
    return {
        row["reaction_hash"]: row["retro_template_corr"]
        for _, row in template_df.iterrows()
    }


def get_reaction_hash2template_general_hash(template_df: pd.DataFrame) -> dict:
    return {
        row["reaction_hash"]: row["template_hash_corr"]
        for _, row in template_df.iterrows()
    }


def get_template_general_hash2template_general(template_df: pd.DataFrame) -> dict:
    return {row["hash"]: row["smiles"] for _, row in template_df.iterrows()}


def convert_smiles_states_to_fp(smiles_list, n_bits=1024, include_n_fps=2):
    fingerprint_list = []
    empty_fp = np.zeros(n_bits)
    for state in smiles_list:
        state_fp = []
        for smi in state[0:include_n_fps]:
            state_fp.append(utils.get_morgan_fingerprint(smi, radius=2, n_bits=n_bits))
        while len(state_fp) < include_n_fps:
            state_fp.append(empty_fp)
        state_fp = torch.tensor(np.concatenate(state_fp)[: int(n_bits * include_n_fps)])
        fingerprint_list.append(state_fp)
    return torch.stack(fingerprint_list)
