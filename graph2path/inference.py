import copy
import time
from collections import namedtuple
from operator import attrgetter
import json
import re

import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm
from rdkit import Chem
from rxnutils.routes import base, comparison
from torch_geometric.data import Batch

from retrosynformer.data import smiles_to_pyg_graph, mol_to_pyg_graph
from retrosynformer.environment import RetroGymEnvironment
from retrosynformer.utils import reward_functions, utils


class RoutePredictor:
    def __init__(self, model, config, beam_width=None):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.to(self.device)
        self.config = config
        self.building_block_path = self.config["context"]["building_blocks"]
        self.building_blocks = pd.read_csv(self.building_block_path)[
            "inchi_key"
        ].tolist()
        self.softmax = torch.nn.Softmax(dim=-1)
        self.sigmoid = torch.nn.Sigmoid()
        self.templates_df = pd.read_pickle(self.config["context"]["templates_path"])
        self.tau = self.config["model"]["tau"]
        
        self.signature_library = {}
        if self.config["context"].get("signature_library_path"):
            with open(self.config["context"]["signature_library_path"], 'r') as f:
                self.signature_library = json.load(f)
        
        self.template_info_library = self._build_template_info_library()
        self.template_hash_to_id = {h: i for i, h in enumerate(self.templates_df['hash'])}
        
        self.reward_mapping = reward_functions.get_reward_mapping(config)
        self.calculator = comparison.route_distances_calculator("ted")
        self.max_depth = self.config["evaluation"]["max_depth"]
        self.result_df = pd.DataFrame({})
        self.eval_df = pd.DataFrame({})
        self.Beam = namedtuple(
            "Beam",
            [
                "env", "states", "actions", "rtgs_tensor", "rewards", "total_reward",
                "timesteps", "attention_mask", "reaction_list", "predicted_actions",
                "route_solved", "route_done", "trajectory_prob",
            ],
        )

    def _build_template_info_library(self):
        if not self.signature_library:
            print("WARNING: Signature library is empty. Cannot build template info library. PriorScore will be zero.")
            return {}

        template_info_library = {}
        hash_to_smarts = dict(zip(self.templates_df['hash'], self.templates_df['smiles']))

        for tpl_hash, signature in self.signature_library.items():
            if tpl_hash not in hash_to_smarts:
                continue

            full_smarts = hash_to_smarts[tpl_hash]
            
            try:
                # Assuming forward reaction SMARTS, product is on the right
                product_smarts = full_smarts.split(">>")[1]
                center_atoms_sig = signature.get("center_atoms", {})
                if not center_atoms_sig: continue

                map_num_to_orig_idx = {int(map_num): data['orig_idx'] for map_num, data in center_atoms_sig.items()}
                center_atom_indices = sorted(list(map_num_to_orig_idx.values()))

                center_bond_indices = []
                for bond_key in signature.get("center_bonds", {}).keys():
                    map1_str, map2_str = bond_key.split('-')
                    map1, map2 = int(map1_str), int(map2_str)
                    
                    if map1 in map_num_to_orig_idx and map2 in map_num_to_orig_idx:
                        idx1, idx2 = map_num_to_orig_idx[map1], map_num_to_orig_idx[map2]
                        center_bond_indices.append(tuple(sorted((idx1, idx2))))

                template_info_library[tpl_hash] = {
                    "product_smarts": product_smarts,
                    "center_atoms": center_atom_indices,
                    "center_bonds": sorted(list(set(center_bond_indices)))
                }
            except Exception:
                continue
                
        print(f"Successfully built template info library for {len(template_info_library)} templates.")
        return template_info_library

    def set_model(self, model):
        self.model = model
        print("New model set.")

    def predict_route(self, target, beam_width, target_reward=0.5):
        beam_width = beam_width or self.config["evaluation"]["beam_width"]
        self.model.eval()
        self.env = RetroGymEnvironment(self.building_blocks, self.templates_df, self.reward_mapping, self.max_depth)
        self.env.set_target_compound(target, reward_function="reward_specific")

        states = [[target]]
        actions = torch.zeros((1, 1, len(self.env.available_templates)), device=self.device, dtype=torch.float32)
        rtgs_tensor = torch.tensor([[target_reward]], device=self.device, dtype=torch.float32).unsqueeze(-1)
        timesteps = torch.zeros((1, 1), device=self.device, dtype=torch.long)
        attention_mask = torch.ones((1, 1), device=self.device, dtype=torch.float32)

        beam = self.Beam(
            env=self.env, states=states, actions=actions, rtgs_tensor=rtgs_tensor,
            rewards=torch.zeros((1, 1, 1), device=self.device, dtype=torch.float32), 
            total_reward=0.0, timesteps=timesteps, attention_mask=attention_mask,
            reaction_list=[], predicted_actions=[], route_solved=self.env.route_solved,
            route_done=self.env.route_done, trajectory_prob=1,
        )
        current_beams = [beam]
        best_beam = None

        with torch.no_grad():
            for _ in range(self.max_depth * 2):
                new_beams = []
                
                for beam_i in current_beams:
                    if beam_i.route_done:
                        new_beams.append(beam_i)
                        continue
                    
                    expanded_beams, _, _ = self.expand_beam(beam_i, beam_width)
                    new_beams.extend(expanded_beams)

                if not new_beams: break

                sort_on = self.config["evaluation"].get("sort_on", "trajectory_prob")
                sorted_beams = sorted(new_beams, key=attrgetter("route_solved", sort_on), reverse=True)[:beam_width]
                
                if not sorted_beams: break
                
                current_beams = sorted_beams
                if current_beams[0].route_solved:
                    best_beam = current_beams[0]
                    break
                if all(b.route_done for b in current_beams):
                    best_beam = current_beams[0]
                    break
        
        return best_beam

    def expand_beam(self, parent_beam, beam_width=3):
        current_smi = parent_beam.states[-1][0]
        
        target_mol = Chem.MolFromSmiles(current_smi)
        if not target_mol: return [], [], []

        graph_list = []
        num_mols_per_state = []
        
        graph_creator = lambda smi: smiles_to_pyg_graph(
            smiles=smi,
            atom_activity_scores=None,
            center_bonds_indices=[],
            tau=self.tau,
            dataset=None
        )
        
        graph_list_all_except_last = [g for s in parent_beam.states[:-1] for smi in s[:2] if smi and (g := graph_creator(smi))]
        num_mols_per_state_all_except_last = [min(2, len(s)) for s in parent_beam.states[:-1]]
        
        graph_list_last_state = []
        count_last_state = 0
        for i, smi in enumerate(parent_beam.states[-1][:2]):
            if smi:
                if i == 0:
                    graph = mol_to_pyg_graph(
                        mol=target_mol,
                        atom_activity_scores=None,
                        center_bonds_indices=[],
                        tau=self.tau,
                        dataset=None
                    )
                else:
                    graph = graph_creator(smi)
                
                if graph:
                    graph_list_last_state.append(graph)
                    count_last_state += 1
        
        graph_list = graph_list_all_except_last + graph_list_last_state
        num_mols_per_state = num_mols_per_state_all_except_last + [count_last_state]

        if not graph_list: return [], [], []
        states_batch = Batch.from_data_list(graph_list).to(self.device)

        target_graph_id = sum(num_mols_per_state[:-1])

        model_outputs = self.model(
            states=states_batch,
            state_indicator=torch.tensor([i for i, num in enumerate(num_mols_per_state) for _ in range(num)], dtype=torch.long).to(self.device),
            actions=parent_beam.actions.to(self.device), returns_to_go=parent_beam.rtgs_tensor.to(self.device),
            timesteps=parent_beam.timesteps.to(self.device), attention_mask=parent_beam.attention_mask.to(self.device),
        )
        action_logits = model_outputs["action_prediction"][0, -1].cpu()
        
        atom_mask = (states_batch.batch == target_graph_id)
        current_atom_activities = model_outputs["atom_activity_prediction"][atom_mask].cpu()
        
        edge_batch_idx = states_batch.batch[states_batch.edge_index[0]]
        edge_mask = (edge_batch_idx == target_graph_id)
        current_bond_activities = model_outputs["bond_activity_prediction"][edge_mask].cpu()
        
        edge_index_target_graph = states_batch.edge_index[:, edge_mask]
        atom_offset = states_batch.ptr[target_graph_id].item()
        bond_lookup = {
            tuple(sorted((u.item() - atom_offset, v.item() - atom_offset))): activity.item()
            for (u, v), activity in zip(edge_index_target_graph.t(), current_bond_activities)
        }
        
        skip_prior = False
        try:
            assert target_mol.GetNumAtoms() == len(current_atom_activities)
        except AssertionError:
            print(f"\n[DEBUG WARNING] Atom mismatch for {current_smi}. Skipping prior calculation.")
            skip_prior = True

        new_logits = action_logits.clone()
        
        if self.config["evaluation"]["debug_prior_score"]:
            with torch.no_grad():
                original_topk_probs, original_topk_indices = torch.topk(self.softmax(action_logits), k=5)

        if not skip_prior:
            mu = self.config["evaluation"]["mu"]
            for tpl_hash, info in self.template_info_library.items():
                if (template_id := self.template_hash_to_id.get(tpl_hash)) is None: continue
                try:
                    if not (pattern := Chem.MolFromSmarts(info["product_smarts"])): continue
                    matches = target_mol.GetSubstructMatches(pattern)
                except: continue

                if matches:
                    match_scores = []
                    for match in matches:
                        atom_score = 0.0
                        if info["center_atoms"]:
                            mapped_indices = [match[i] for i in info["center_atoms"]]
                            atom_score = torch.mean(current_atom_activities[mapped_indices]).item()
                        
                        bond_score = 0.0
                        if info["center_bonds"]:
                            bond_scores = [bond_lookup.get(tuple(sorted((match[i], match[j])))) for i,j in info["center_bonds"]]
                            bond_scores = [s for s in bond_scores if s is not None]
                            if bond_scores: bond_score = sum(bond_scores) / len(bond_scores)
                        
                        match_scores.append(atom_score + bond_score)
                    
                    if match_scores: new_logits[template_id] += mu * max(match_scores)
        
        if self.config["evaluation"]["debug_prior_score"] and not skip_prior:
            with torch.no_grad():
                new_topk_probs, new_topk_indices = torch.topk(self.softmax(new_logits), k=5)
                print("\n--- [DEBUG] Prior Score Impact ---")
                print(f"Top 5 Actions BEFORE Prior Score:")
                for i, idx in enumerate(original_topk_indices):
                    print(f"  {i+1}. ID: {idx.item():<5}, Prob: {original_topk_probs[i].item():.4f}")
                print(f"Top 5 Actions AFTER Prior Score:")
                for i, idx in enumerate(new_topk_indices):
                    print(f"  {i+1}. ID: {idx.item():<5}, Prob: {new_topk_probs[i].item():.4f}")

                if not torch.equal(original_topk_indices, new_topk_indices):
                    print("  => Verdict: Ranking CHANGED.")
                else:
                    print("  => Verdict: Ranking did NOT change (top 5).")
                print("-------------------------------------\n")
        
        final_probs = self.softmax(new_logits)
        top_k_probs, top_k_indices = torch.topk(final_probs, k=beam_width)

        new_beams, route_done_beams, route_solved_beams = [], [], []
        for i, next_action_id in enumerate(top_k_indices):
            retro_template_smarts = self.env.available_templates[next_action_id]

            pre_check_passed = utils.check_available_actions(current_smi, [retro_template_smarts], use_template=True)[0][0]

            if not pre_check_passed:
                continue
                
            new_beam_env = parent_beam.env.copy()
            next_reactants = new_beam_env.step([retro_template_smarts])

            if not next_reactants:
                continue

            route_done, route_solved, _ = new_beam_env._check_if_done()

            new_states = parent_beam.states + [next_reactants]
            new_action_tensor = utils.one_hot_encoder(next_action_id.unsqueeze(0), self.config["dataset"]["action_dim"]).unsqueeze(0)
            
            beam_new = self.Beam(
                env=new_beam_env, states=new_states, 
                actions=torch.cat([parent_beam.actions, new_action_tensor.to(self.device)], dim=1),
                rtgs_tensor=torch.cat([parent_beam.rtgs_tensor, (parent_beam.rtgs_tensor[0, -1, 0] - new_beam_env.rewards[-1]).view(1, 1, 1)], dim=1),
                rewards=torch.tensor(new_beam_env.rewards).unsqueeze(0).unsqueeze(-1),
                total_reward=sum(utils.flatten_list(new_beam_env.rewards)),
                timesteps=torch.cat([parent_beam.timesteps, torch.tensor([[len(parent_beam.states)]], device=self.device)], dim=1),
                attention_mask=torch.cat([parent_beam.attention_mask, torch.ones(1, 1, device=self.device)], dim=1),
                reaction_list=parent_beam.reaction_list + [".".join(next_reactants) + ">>" + current_smi],
                predicted_actions=parent_beam.predicted_actions + [next_action_id],
                route_solved=route_solved, route_done=route_done,
                trajectory_prob=parent_beam.trajectory_prob * top_k_probs[i].item(),
            )
            new_beams.append(beam_new)
            route_done_beams.append(route_done)
            route_solved_beams.append(route_solved)

        return new_beams, route_done_beams, route_solved_beams

    def eval_predicted_routes(self, dataloader):
        routes = []
        self.model.eval()
        with torch.no_grad():
            for batch_no, data in tqdm(enumerate(dataloader), total=len(dataloader), desc="Evaluating Routes"):
                if self.config["evaluation"].get("eval_n_batches") and batch_no >= self.config["evaluation"]["eval_n_batches"]:
                    break
                
                (_, _, rewards_batch, _, _, action_labels, target_routes) = data[1:8]

                for j in range(len(target_routes)):
                    target_compound = target_routes[j][0]["smiles"]
                    start_time = time.time()
                    best_beam = self.predict_route(target_compound, beam_width=self.config["evaluation"]["beam_width"])
                    total_time = time.time() - start_time
                    
                    route = {"target": target_compound, "target_tree": target_routes[j], "time": total_time}
                    if best_beam:
                        route.update({
                            "route_solved": best_beam.route_solved,
                            "n_reactions": len(best_beam.reaction_list),
                            "leafs": best_beam.env.leafs,
                            "n_branchings": best_beam.env.number_of_branchings,
                            "n_dead_ends": best_beam.env.dead_ends,
                            "predicted_reaction_lists": best_beam.reaction_list,
                            "predicted_action_list": [a.item() for a in best_beam.predicted_actions],
                            "target_action_list": action_labels[j],
                            "predicted_rewards": best_beam.env.rewards,
                            "target_rewards": [r.flatten().tolist() for r in rewards_batch[j]],
                            "trajectory_prob": best_beam.trajectory_prob,
                        })
                        try:
                            pred_tree = utils.list2route(best_beam.reaction_list).reaction_tree
                            pred_tree, route_solved = utils.add_in_stock_property_to_trees(pred_tree, self.building_blocks)
                            route["pred_tree"] = pred_tree
                            route["route_solved"] = route_solved
                            route["TED to target"], most_similar_target_route_idx = (
                                utils.calculate_ted(
                                    self.calculator,
                                    base.SynthesisRoute(pred_tree),
                                    [base.SynthesisRoute(r) for r in route["target_tree"]],
                                )
                            )
                            route["target_tree"] = target_routes[j][most_similar_target_route_idx]
                            route["valid_route"] = True
                        except Exception:
                            route["valid_route"] = False
                    else:
                        route.update({"route_solved": False, "valid_route": False})
                    
                    routes.append(route)
        return routes
