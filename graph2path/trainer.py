import json
import os
import time
from datetime import datetime

import pandas as pd
import torch
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import accuracy_score
from tqdm import tqdm

from .utils import utils


class RetroTrainer:
    def __init__(self, model, config, train_dataloader, valid_dataloader, test_dataloader):
        print("Initiating the Continuous Activity Field Trainer")

        self.train_dataloader = train_dataloader
        self.valid_dataloader = valid_dataloader
        self.test_dataloader = test_dataloader
        self.config = config
        self.device = torch.device(config["train"]["device"])
        self.result_df = pd.DataFrame({})
        self.results_eval = []

        self.model = model.to(self.device)
        
        # --- Optimizer ---
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config["optimizer"]["lr"],
            weight_decay=config["optimizer"]["weight_decay"],
        )
        
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, "min", patience=config["train"]["patience"],
        )
        
        # --- Loss Functions ---
        self.action_loss_fn = torch.nn.CrossEntropyLoss()
        
        # Use MSELoss for the continuous activity field regression task
        self.activity_loss_fn = torch.nn.MSELoss()
        
        # Weights for combining the different loss components
        self.lambda_atom = self.config["train"]["lambda_atom"]
        self.lambda_bond = self.config["train"]["lambda_bond"]


    def unpack_data(self, data):
        (
            states,
            state_indicator,
            actions,
            rewards,
            timesteps,
            attention_mask,
            action_labels,
            target_routes,
        ) = data
        
        # states is the PyG Batch object, containing graph structure and activity labels
        states = states.to(device=self.device)
        state_indicator = state_indicator.to(device=self.device)

        actions = actions.to(device=self.device, dtype=torch.float32)
        rewards = rewards.to(device=self.device, dtype=torch.float32)
        
        episode_length = actions.size(1)

        # Calculate return-to-go
        cumulative_reward = torch.cumsum(rewards.squeeze(-1), dim=1)
        rtgs = torch.sum(rewards, dim=1).repeat(1, episode_length) - cumulative_reward
        rtgs = rtgs.unsqueeze(-1).to(device=self.device, dtype=torch.float32)

        timesteps = timesteps.squeeze(-1).to(device=self.device, dtype=torch.long)
        attention_mask = attention_mask.squeeze(-1).to(device=self.device, dtype=torch.long)

        return (
            states,
            state_indicator,
            actions,
            action_labels,
            rewards,
            timesteps,
            attention_mask,
            rtgs,
        ), target_routes

    def _calculate_activity_metrics(self, pred_activities, true_activities):
        """
        Calculates correlation metrics for the continuous activity field prediction.
        Now returns two versions: one for all atoms ('_full') and one filtered
        for non-zero true activities ('_filtered').
        """
        if pred_activities.numel() == 0 or true_activities.numel() == 0:
            return {
                "pearson_full": 0.0, "spearman_full": 0.0,
                "pearson_filtered": 0.0, "spearman_filtered": 0.0
            }

        preds_np = pred_activities.detach().cpu().numpy().flatten()
        trues_np = true_activities.detach().cpu().numpy().flatten()
        
        metrics = {}

        # --- 1. Full correlation (on all atoms) ---
        if len(trues_np) >= 2:
            try:
                pearson_full, _ = pearsonr(preds_np, trues_np)
                spearman_full, _ = spearmanr(preds_np, trues_np)
                metrics["pearson_full"] = pearson_full if not np.isnan(pearson_full) else 0.0
                metrics["spearman_full"] = spearman_full if not np.isnan(spearman_full) else 0.0
            except ValueError:
                metrics["pearson_full"] = 0.0
                metrics["spearman_full"] = 0.0
        else:
            metrics["pearson_full"] = 0.0
            metrics["spearman_full"] = 0.0

        # --- 2. Filtered correlation (on non-zero true activities) ---
        activity_threshold = self.config["train"]["activity_threshold"]
        non_zero_mask = trues_np > activity_threshold
        if non_zero_mask.sum() >= 2:
            preds_filtered = preds_np[non_zero_mask]
            trues_filtered = trues_np[non_zero_mask]
            try:
                pearson_filtered, _ = pearsonr(preds_filtered, trues_filtered)
                spearman_filtered, _ = spearmanr(preds_filtered, trues_filtered)
                metrics["pearson_filtered"] = pearson_filtered if not np.isnan(pearson_filtered) else 0.0
                metrics["spearman_filtered"] = spearman_filtered if not np.isnan(spearman_filtered) else 0.0
            except ValueError:
                metrics["pearson_filtered"] = 0.0
                metrics["spearman_filtered"] = 0.0
        else:
            metrics["pearson_filtered"] = 0.0
            metrics["spearman_filtered"] = 0.0
            
        return metrics

    def train_one_epoch(self):
        total_loss, total_action_loss, total_atom_loss, total_bond_loss = 0, 0, 0, 0
        actions_id_batch, actions_id_pred_batch = [], []
        
        atom_metrics_list, bond_metrics_list = [], []

        for i, data in enumerate(self.train_dataloader):
            (
                states_batch,
                state_indicator,
                actions,
                actions_id,
                rewards,
                timesteps,
                attention_mask,
                rtgs,
            ), _ = self.unpack_data(data)

            self.model.train(True)
            self.optimizer.zero_grad()

            model_outputs = self.model(
                states=states_batch,
                state_indicator=state_indicator,
                actions=actions,
                returns_to_go=rtgs,
                timesteps=timesteps,
                attention_mask=attention_mask,
            )

            action_preds = model_outputs["action_prediction"]
            pred_atom_activities = model_outputs["atom_activity_prediction"]
            pred_bond_activities = model_outputs["bond_activity_prediction"]

            true_atom_activities = states_batch.atom_activity
            true_bond_activities = states_batch.edge_activity

            # --- Loss calculation for ACTION prediction ---
            mask = (actions.sum(dim=-1) > 0).view(-1)
            loss_action = self.action_loss_fn(
                action_preds.view(-1, action_preds.size(-1))[mask], 
                actions.argmax(dim=-1).view(-1)[mask]
            )

            # --- Loss calculation for ACTIVITY fields ---
            loss_atom = self.activity_loss_fn(pred_atom_activities, true_atom_activities)
            loss_bond = self.activity_loss_fn(pred_bond_activities, true_bond_activities)

            # --- Combine losses ---
            loss = loss_action + self.lambda_atom * loss_atom + self.lambda_bond * loss_bond

            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            total_action_loss += loss_action.item()
            total_atom_loss += loss_atom.item()
            total_bond_loss += loss_bond.item()

            # --- Collect data for metrics ---
            atom_metrics_list.append(self._calculate_activity_metrics(pred_atom_activities, true_atom_activities))
            bond_metrics_list.append(self._calculate_activity_metrics(pred_bond_activities, true_bond_activities))

            actions_id_pred = action_preds.argmax(dim=-1)
            actions_id_batch.extend(actions_id)
            filtered_actions_id_pred = [a[: len(b)].tolist() for a, b in zip(actions_id_pred, actions_id)]
            actions_id_pred_batch.extend(filtered_actions_id_pred)

        flat_actions_id_batch = utils.flatten(actions_id_batch)
        flat_actions_id_pred_batch = utils.flatten(actions_id_pred_batch)

        route_accuracy = sum([a_pred == a_target for a_pred, a_target in zip(actions_id_batch, actions_id_pred_batch)]) / len(actions_id_batch)
        action_accuracy = accuracy_score(flat_actions_id_batch, flat_actions_id_pred_batch)
        
        avg_atom_metrics = pd.DataFrame(atom_metrics_list).mean().to_dict()
        avg_bond_metrics = pd.DataFrame(bond_metrics_list).mean().to_dict()
        
        avg_metrics = {f"atom_{k}": v for k, v in avg_atom_metrics.items()}
        avg_metrics.update({f"bond_{k}": v for k, v in avg_bond_metrics.items()})

        print("--- Train Metrics ---")
        print(f"  Action Accuracy: {action_accuracy:.4f}, Route Accuracy: {route_accuracy:.4f}")
        for key, val in avg_metrics.items():
            print(f"  {key}: {val:.4f}")

        losses = {
            "total": total_loss / len(self.train_dataloader),
            "action": total_action_loss / len(self.train_dataloader),
            "atom": total_atom_loss / len(self.train_dataloader),
            "bond": total_bond_loss / len(self.train_dataloader),
        }
        return losses, action_accuracy, route_accuracy, avg_metrics

    def eval(self, dataloader=None):
        if not dataloader:
            dataloader = self.valid_dataloader
        
        total_loss, total_action_loss, total_atom_loss, total_bond_loss = 0, 0, 0, 0
        actions_id_batch, actions_id_pred_batch = [], []
        atom_metrics_list, bond_metrics_list = [], []
        
        self.model.eval()
        with torch.no_grad():
            for i, data_batch in enumerate(dataloader):
                (
                    states_batch,
                    state_indicator,
                    actions,
                    actions_id,
                    rewards,
                    timesteps,
                    attention_mask,
                    rtgs,
                ), _ = self.unpack_data(data_batch)

                model_outputs = self.model(
                    states=states_batch,
                    state_indicator=state_indicator,
                    actions=actions,
                    returns_to_go=rtgs,
                    timesteps=timesteps,
                    attention_mask=attention_mask,
                )

                action_preds = model_outputs["action_prediction"]
                pred_atom_activities = model_outputs["atom_activity_prediction"]
                pred_bond_activities = model_outputs["bond_activity_prediction"]

                true_atom_activities = states_batch.atom_activity
                true_bond_activities = states_batch.edge_activity

                # --- Loss calculation ---
                mask = (actions.sum(dim=-1) > 0).view(-1)
                loss_action = self.action_loss_fn(
                    action_preds.view(-1, action_preds.size(-1))[mask], 
                    actions.argmax(dim=-1).view(-1)[mask]
                )
                loss_atom = self.activity_loss_fn(pred_atom_activities, true_atom_activities)
                loss_bond = self.activity_loss_fn(pred_bond_activities, true_bond_activities)
                loss = loss_action + self.lambda_atom * loss_atom + self.lambda_bond * loss_bond

                total_loss += loss.item()
                total_action_loss += loss_action.item()
                total_atom_loss += loss_atom.item()
                total_bond_loss += loss_bond.item()

                # --- Collect data for metrics ---
                atom_metrics_list.append(self._calculate_activity_metrics(pred_atom_activities, true_atom_activities))
                bond_metrics_list.append(self._calculate_activity_metrics(pred_bond_activities, true_bond_activities))

                actions_id_pred = action_preds.argmax(dim=-1)
                actions_id_batch.extend(actions_id)
                filtered_actions_id_pred = [a[: len(b)].tolist() for a, b in zip(actions_id_pred, actions_id)]
                actions_id_pred_batch.extend(filtered_actions_id_pred)

        flat_actions_id_batch = utils.flatten(actions_id_batch)
        flat_actions_id_pred_batch = utils.flatten(actions_id_pred_batch)

        route_accuracy = sum([a_pred == a_target for a_pred, a_target in zip(actions_id_batch, actions_id_pred_batch)]) / len(actions_id_batch)
        action_accuracy = accuracy_score(flat_actions_id_batch, flat_actions_id_pred_batch)

        avg_atom_metrics = pd.DataFrame(atom_metrics_list).mean().to_dict()
        avg_bond_metrics = pd.DataFrame(bond_metrics_list).mean().to_dict()
        
        avg_metrics = {f"atom_{k}": v for k, v in avg_atom_metrics.items()}
        avg_metrics.update({f"bond_{k}": v for k, v in avg_bond_metrics.items()})

        print("--- Validation Metrics ---")
        print(f"  Action Accuracy: {action_accuracy:.4f}, Route Accuracy: {route_accuracy:.4f}")
        for key, val in avg_metrics.items():
            print(f"  {key}: {val:.4f}")

        losses = {
            "total": total_loss / len(dataloader),
            "action": total_action_loss / len(dataloader),
            "atom": total_atom_loss / len(dataloader),
            "bond": total_bond_loss / len(dataloader),
        }
        
        print(f"Validation Losses -> Total: {losses['total']:.4f}, Action: {losses['action']:.4f}, Atom: {losses['atom']:.4f}, Bond: {losses['bond']:.4f}")

        return (
            losses,
            action_accuracy,
            route_accuracy,
            avg_metrics,
        )

    def train(self, verbose=True):
        from inference import RoutePredictor

        start_time = time.time()
        route_predictor = RoutePredictor(
            self.model, self.config, beam_width=self.config["evaluation"]["beam_width"]
        )

        n_epochs = self.config["train"]["n_epochs"]
        save_folder = self.config["train"]["results_path"]
        
        print(f"--- Training for {n_epochs} epochs. Results will be saved to: {save_folder} ---")
        if not os.path.exists(save_folder):
            os.makedirs(save_folder)

        lowest_valid_loss = float('inf')
        all_results = []

        for epoch in range(n_epochs):
            if verbose:
                print(f"\n----- EPOCH {epoch} -----")

            train_losses, train_action_acc, train_route_acc, train_metrics = self.train_one_epoch()
            valid_losses, valid_action_acc, valid_route_acc, valid_metrics = self.eval()
            self.scheduler.step(valid_losses["total"])

            # --- Logging and Saving ---
            epoch_results = {
                "epoch": epoch,
                "train_loss_total": train_losses["total"],
                "train_loss_action": train_losses["action"],
                "train_loss_atom": train_losses["atom"],
                "train_loss_bond": train_losses["bond"],
                "train_action_accuracy": train_action_acc,
                "train_route_accuracy": train_route_acc,
                "valid_loss_total": valid_losses["total"],
                "valid_loss_action": valid_losses["action"],
                "valid_loss_atom": valid_losses["atom"],
                "valid_loss_bond": valid_losses["bond"],
                "valid_action_accuracy": valid_action_acc,
                "valid_route_accuracy": valid_route_acc,
            }
            for k, v in train_metrics.items():
                epoch_results[f"train_{k}"] = v
            for k, v in valid_metrics.items():
                epoch_results[f"valid_{k}"] = v
            
            all_results.append(epoch_results)
            self.result_df = pd.DataFrame(all_results)
            self.result_df.to_csv(os.path.join(save_folder, "train_progress.csv"), index=False)

            if valid_losses["total"] < lowest_valid_loss:
                lowest_valid_loss = valid_losses["total"]
                torch.save(self.model.state_dict(), os.path.join(save_folder, "model.pth"))
                print(f"  => Saved new best model with validation loss: {lowest_valid_loss:.4f}")

        # --- Final Evaluation on Test Set (using best model) ---
        print("\n----- FINAL EVALUATION ON TEST SET -----")
        best_model_state = torch.load(os.path.join(save_folder, "model.pth"))
        self.model.load_state_dict(best_model_state)
        test_losses, test_action_acc, test_route_acc, test_metrics = self.eval(dataloader=self.test_dataloader)
        
        test_results = {"epoch": "test"}
        for k, v in test_losses.items():
            test_results[f"test_loss_{k}"] = v
        test_results["test_action_accuracy"] = test_action_acc
        test_results["test_route_accuracy"] = test_route_acc
        for k, v in test_metrics.items():
            test_results[f"test_{k}"] = v
        
        test_df = pd.DataFrame([test_results])
        test_df.to_csv(os.path.join(save_folder, "test_results.csv"), index=False)

        print("\nTraining is completed.")
        end_time = time.time()
        print(f"Total training time: {(end_time - start_time) / 3600:.2f} hours.")
        
        return valid_losses, valid_action_acc, valid_route_acc
