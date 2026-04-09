import torch
import torch.nn as nn
from transformers import DecisionTransformerModel, DecisionTransformerConfig
from torch_geometric.nn import global_mean_pool
import torch.nn.utils.rnn as rnn_utils
from torch_scatter import scatter_mean, scatter_max, scatter_std

from .models.g2e_gnn import G2E_MPNEncoder
from .models.chemical_gat import ChemicalGATEncoder
from .utils.g2e_mol_features import ATOM_SYMBOL_LIST, DEGREES, FORMAL_CHARGE, HYBRIDIZATION, VALENCE, NUM_Hs, CHIRALTAG, ATOM_MAP_NUMS, BOND_TYPES, BONDSTEREO


class GraphDecisionTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        model_config = self.config.get("model", {})
        dataset_config = self.config.get("dataset", {})

        self.act_dim = dataset_config.get("action_dim")
        self.hidden_size = model_config.get("hidden_size")
        self.max_length = model_config.get("max_ep_len")

        gnn_hidden_size = model_config.get("gnn_hidden_size", 256)
        gnn_depth = model_config.get("gnn_depth", 3)
        gnn_dropout_rate = model_config.get("gnn_dropout", 0.1)
        transformer_dropout_rate = model_config.get("transformer_dropout", 0.1)

        self.use_bde_feature = self.config["model"]["use_bde_as_feature"]
        self.use_chi_feature = self.config["model"]["use_electronegativity_as_feature"]

        # --- Atom Embeddings ---
        # Note: G2E_MPNEncoder handles its own embeddings internally. 
        # We need to tell it about the extra continuous features.
        atom_cont_dim = 1 if self.use_chi_feature else 0
        edge_cont_dim = 1 if self.use_bde_feature else 0

        # --- GNN encoder (produces atom embeddings ONLY) ---
        self.gnn_type = model_config.get("gnn_type") # Default to original mpn
        if self.gnn_type == "chemical_gat":
            print("Using Chemical Bias GAT Encoder.")
            self.gnn_encoder = ChemicalGATEncoder(
                hidden_size=gnn_hidden_size,
                depth=gnn_depth,
                heads=model_config.get("gnn_heads", 4),
                atom_cont_dim=atom_cont_dim,
                edge_cont_dim=edge_cont_dim,
                dropout=gnn_dropout_rate
            )
        else:
            print("Using original G2E MPN Encoder.")
            self.gnn_encoder = G2E_MPNEncoder(
                hidden_size=gnn_hidden_size,
                depth=gnn_depth,
                atom_cont_dim=atom_cont_dim, # Pass the dimension of continuous atom features
                dropout=gnn_dropout_rate
            )
        self.gnn_dropout = nn.Dropout(gnn_dropout_rate)

        # --- Edge Attribute Embeddings and MLP for Edge Embeddings ---
        self.embed_bond_type = nn.Embedding(len(BOND_TYPES), 8)
        self.embed_bond_stereo = nn.Embedding(len(BONDSTEREO), 4)

        edge_cat_dim = 8 + 4 + 2 # bond_type + stereo + is_in_ring + is_conjugated
        
        edge_cont_dim = 1 if self.use_bde_feature else 0
        
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * gnn_hidden_size + edge_cat_dim + edge_cont_dim, gnn_hidden_size),
            nn.ReLU(),
            nn.Linear(gnn_hidden_size, gnn_hidden_size)
        )

        # --- Atom and Bond Reactivity Heads ---
        self.atom_reactivity_head = nn.Linear(gnn_hidden_size, 1)
        self.bond_reactivity_head = nn.Linear(gnn_hidden_size, 1) 

        # --- Decision Transformer ---
        transformer_config = DecisionTransformerConfig(
            state_dim=self.hidden_size,
            act_dim=self.act_dim,
            hidden_size=self.hidden_size,
            max_ep_len=self.max_length,
            action_tanh=model_config.get("action_tanh", False),
            n_layer=model_config.get("n_layers"),
            n_head=model_config.get("n_heads"),
            n_inner=4 * self.hidden_size,
            activation_function=model_config.get("activation_function", "relu"),
            resid_pdrop=transformer_dropout_rate,
            attn_pdrop=transformer_dropout_rate,
            embed_pdrop=transformer_dropout_rate,
        )
        self.decision_transformer = DecisionTransformerModel(transformer_config)

        # --- Projection for reactivity-aware embeddings ---
        self.projection = nn.Linear(gnn_hidden_size + 1 + 3, self.hidden_size)

        self.decision_transformer.embed_state = nn.Identity()
        print(f"GraphDecisionTransformer assembled! Using BDE feature: {self.use_bde_feature}, Using Chi feature: {self.use_chi_feature}")

    def forward(
        self,
        states,
        state_indicator,
        actions,
        returns_to_go,
        timesteps,
        attention_mask=None,
        **kwargs
    ):
        device = self.projection.weight.device
        states_graph = states.to(device)
        state_indicator = state_indicator.to(device)

        if attention_mask is None:
            raise ValueError("attention_mask must be provided.")

        batch_size = actions.shape[0]
        max_len = actions.shape[1]
        seq_lengths = attention_mask.sum(dim=1).to("cpu").long()

        mol_to_state = torch.unique_consecutive(state_indicator, return_inverse=True)[1].to(device)
        atom_to_state = mol_to_state[states_graph.batch]

        # ------------------------------------------------------------
        # 1) GNN pass: get atom embeddings
        # ------------------------------------------------------------
        full_atom_cont_features = states_graph.x_cont if self.use_chi_feature and hasattr(states_graph, 'x_cont') else None
        full_edge_cont_features = states_graph.edge_attr_cont if self.use_bde_feature and hasattr(states_graph, 'edge_attr_cont') else None
        
        # The GNN encoder now takes both categorical and continuous features
        if self.gnn_type == "chemical_gat":
            atom_embeds = self.gnn_encoder(
                states_graph.x_cat, 
                states_graph.edge_index, 
                states_graph.edge_attr_cat, 
                full_atom_cont_features,
                full_edge_cont_features
            )
        else:
            atom_embeds = self.gnn_encoder(states_graph.x_cat, states_graph.edge_index, states_graph.edge_attr_cat, full_atom_cont_features)
        atom_embeds = self.gnn_dropout(atom_embeds)
        
        # ------------------------------------------------------------
        # 2) Manually construct edge embeddings
        # ------------------------------------------------------------
        src, dst = states_graph.edge_index
        h_src = atom_embeds[src]
        h_dst = atom_embeds[dst]
        
        # Categorical edge features
        edge_attr_cat = states_graph.edge_attr_cat
        bond_type_embeds = self.embed_bond_type(edge_attr_cat[:, 0])
        bond_stereo_embeds = self.embed_bond_stereo(edge_attr_cat[:, 1])
        binary_edge_feats = edge_attr_cat[:, 2:4].float() # is_conjugated, is_in_ring
        
        processed_edge_cat_attr = torch.cat([bond_type_embeds, bond_stereo_embeds, binary_edge_feats], dim=1)
        
        # Continuous edge features
        processed_edge_cont_attr = states_graph.edge_attr_cont if self.use_bde_feature and hasattr(states_graph, 'edge_attr_cont') else None
        
        # Concatenate all parts for the edge MLP
        concat_list = [h_src, h_dst, processed_edge_cat_attr]
        if processed_edge_cont_attr is not None:
            concat_list.append(processed_edge_cont_attr)
        
        concat_edge_feats = torch.cat(concat_list, dim=1)
        edge_embeds = self.edge_mlp(concat_edge_feats)
        edge_embeds = self.gnn_dropout(edge_embeds)

        # (Rest of the forward pass remains the same)
        # ------------------------------------------------------------
        # 3) Predict continuous atom and bond activities
        # ------------------------------------------------------------
        atom_logits = self.atom_reactivity_head(atom_embeds)
        bond_logits = self.bond_reactivity_head(edge_embeds)
        
        pred_atom_activities = torch.sigmoid(atom_logits)
        pred_bond_activities = torch.sigmoid(bond_logits)

        # ------------------------------------------------------------
        # 4) Feature Concatenation for state representation (Decision Coupling)
        # ------------------------------------------------------------
        atom_embeds_aware = torch.cat([atom_embeds, pred_atom_activities], dim=1)

        flat_pred_atom_activities = pred_atom_activities.squeeze(-1)
        state_activity_mean = scatter_mean(flat_pred_atom_activities, atom_to_state, dim=0)
        state_activity_max = scatter_max(flat_pred_atom_activities, atom_to_state, dim=0)[0]
        state_activity_std = scatter_std(flat_pred_atom_activities, atom_to_state, dim=0)

        activity_stats = torch.cat([
            state_activity_mean.unsqueeze(-1),
            state_activity_max.unsqueeze(-1),
            state_activity_std.unsqueeze(-1)
        ], dim=1)

        # ------------------------------------------------------------
        # 5) Build transformer state embeddings
        # ------------------------------------------------------------
        mol_embeds_aware = global_mean_pool(atom_embeds_aware, states_graph.batch)
        
        # --- Sanity check assertion ---
        assert mol_to_state.shape[0] == mol_embeds_aware.shape[0], \
            f"Mismatch between mol_to_state ({mol_to_state.shape[0]}) and mol_embeds ({mol_embeds_aware.shape[0]})"
            
        state_embeds_from_atoms = global_mean_pool(mol_embeds_aware, mol_to_state)

        state_embeds_coupled = torch.cat([state_embeds_from_atoms, activity_stats], dim=1)
        state_embeds_flat = self.projection(state_embeds_coupled)

        state_embeds_per_seq = torch.split(state_embeds_flat, seq_lengths.tolist())
        state_embeds_padded = rnn_utils.pad_sequence(state_embeds_per_seq, batch_first=True, padding_value=0.0)
        
        if state_embeds_padded.shape[1] < max_len:
            pad_size = max_len - state_embeds_padded.shape[1]
            state_embeds_padded = torch.cat(
                [state_embeds_padded, torch.zeros(batch_size, pad_size, self.hidden_size, device=device)],
                dim=1,
            )

        # ------------------------------------------------------------
        # 6) Transformer forward pass for action prediction
        # ------------------------------------------------------------
        transformer_outputs = self.decision_transformer(
            states=state_embeds_padded,
            actions=actions,
            returns_to_go=returns_to_go,
            timesteps=timesteps,
            attention_mask=attention_mask,
            return_dict=True,
        )
        action_logits = transformer_outputs.action_preds

        # ------------------------------------------------------------
        # 7) Return predictions for loss calculation
        # ------------------------------------------------------------
        return {
            "action_prediction": action_logits,
            "atom_activity_prediction": pred_atom_activities,
            "bond_activity_prediction": pred_bond_activities,
        }
