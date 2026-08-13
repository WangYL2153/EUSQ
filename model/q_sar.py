#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
q_sar.py
Q-SAR主模型：SFT训练 + Q-SMPO偏好优化
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from typing import List, Dict

from model.rewriter import RewriterModel
from utils.mdp import State, ActionSpace


class QSMPOTrainer:
    """
    Q-value guided Step-level Marginal Preference Optimization (Q-SMPO)
    """

    def __init__(self, policy_model: RewriterModel, ref_model: RewriterModel,
                 beta: float = 0.1, delta: float = 0.05, n_min: int = 5,
                 sigma_max: float = 0.5, lr: float = 1e-5, device: str = "cuda"):
        self.policy_model = policy_model
        self.ref_model = ref_model
        self.beta = beta
        self.delta = delta
        self.n_min = n_min
        self.sigma_max = sigma_max
        self.device = device

        for param in self.ref_model.parameters():
            param.requires_grad = False

        self.optimizer = torch.optim.AdamW(
            self.policy_model.parameters(),
            lr=lr,
            weight_decay=0.01
        )

    def construct_preference_pairs(self, search_results: List[Dict]) -> List[Dict]:
        """
        从EUD-MCTS结果构建偏好对
        """
        preference_pairs = []
        for result in search_results:
            state = result["state"]
            action_values = result["action_values"]  # {action: (N, Q_mean, Q_var)}

            high_conf_actions = []
            for action, (n_visits, q_mean, q_var) in action_values.items():
                if n_visits >= self.n_min and q_var <= self.sigma_max:
                    high_conf_actions.append((action, q_mean))

            if len(high_conf_actions) < 2:
                continue

            high_conf_actions.sort(key=lambda x: x[1], reverse=True)

            for i in range(len(high_conf_actions)):
                for j in range(i + 1, len(high_conf_actions)):
                    a_i, q_i = high_conf_actions[i]
                    a_j, q_j = high_conf_actions[j]
                    delta_q = q_i - q_j
                    if delta_q >= self.delta:
                        preference_pairs.append({
                            "state": state,
                            "action_i": a_i,
                            "action_j": a_j,
                            "q_i": q_i,
                            "q_j": q_j,
                            "weight": delta_q
                        })
        return preference_pairs

    def compute_q_smpo_loss(self, preference_pairs: List[Dict]) -> torch.Tensor:
        """
        L_Q-SMPO = -E[w_step * log σ(β * log(π_θ(a_i|s)/π_ref(a_i|s))
                              - β * log(π_θ(a_j|s)/π_ref(a_j|s)))]
        """
        if not preference_pairs:
            return torch.tensor(0.0, device=self.device)

        total_loss = 0.0
        total_weight = 0.0

        for pair in preference_pairs:
            state = pair["state"]
            a_i = pair["action_i"]
            a_j = pair["action_j"]
            weight = pair["weight"]

            action_idx_i = ActionSpace.ALL_ACTIONS.index(a_i)
            action_idx_j = ActionSpace.ALL_ACTIONS.index(a_j)

            policy_logits = self.policy_model([state], return_action_logits=True)["action_logits"]
            policy_log_probs = F.log_softmax(policy_logits, dim=-1)
            log_pi_theta_i = policy_log_probs[0, action_idx_i]
            log_pi_theta_j = policy_log_probs[0, action_idx_j]

            with torch.no_grad():
                ref_logits = self.ref_model([state], return_action_logits=True)["action_logits"]
                ref_log_probs = F.log_softmax(ref_logits, dim=-1)
                log_pi_ref_i = ref_log_probs[0, action_idx_i]
                log_pi_ref_j = ref_log_probs[0, action_idx_j]

            ratio_i = log_pi_theta_i - log_pi_ref_i
            ratio_j = log_pi_theta_j - log_pi_ref_j
            logits = self.beta * (ratio_i - ratio_j)
            loss = -F.logsigmoid(logits)

            total_loss += weight * loss
            total_weight += weight

        return total_loss / total_weight if total_weight > 0 else total_loss

    def train_step(self, preference_pairs: List[Dict]) -> float:
        self.policy_model.train()
        self.optimizer.zero_grad()
        loss = self.compute_q_smpo_loss(preference_pairs)
        if loss.item() > 0:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy_model.parameters(), max_norm=1.0)
            self.optimizer.step()
        return loss.item()


class SFTTrainer:
    """监督微调训练器"""

    def __init__(self, model: RewriterModel, lr: float = 2e-5, device: str = "cuda"):
        self.model = model
        self.device = device
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=0.01
        )

    def compute_sft_loss(self, batch_states: List[State], batch_actions: List[str]) -> torch.Tensor:
        """
        L_SFT = -E[(s_t, a_t) ~ D_high] [log π_θ(a_t | s_t)]
        """
        outputs = self.model(batch_states, actions=batch_actions, return_action_logits=True)
        action_logits = outputs["action_logits"]
        action_indices = torch.tensor(
            [ActionSpace.ALL_ACTIONS.index(a) for a in batch_actions],
            device=self.device
        )
        return F.cross_entropy(action_logits, action_indices)

    def train_step(self, batch_states: List[State], batch_actions: List[str]) -> float:
        self.model.train()
        self.optimizer.zero_grad()
        loss = self.compute_sft_loss(batch_states, batch_actions)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()
        return loss.item()