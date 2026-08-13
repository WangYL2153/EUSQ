#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
eud_mcts.py
Epistemic Uncertainty-driven Dynamic Monte Carlo Tree Search (EUD-MCTS)
"""

import math
import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

from utils.mdp import State, ActionSpace


class MCTSNode:
    def __init__(self, state: State, parent: Optional["MCTSNode"] = None, action: Optional[str] = None):
        self.state = state
        self.parent = parent
        self.action = action
        self.children: Dict[str, "MCTSNode"] = {}
        self.visit_count = 0
        self.value_sum = 0.0
        self.prior_prob = 0.0
        self.untried_actions: Optional[List[str]] = None

    @property
    def q_value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def is_fully_expanded(self) -> bool:
        return self.untried_actions is not None and len(self.untried_actions) == 0

    def best_child(self, c_puct: float = 1.5) -> "MCTSNode":
        best_score = -float('inf')
        best_child = None
        for action, child in self.children.items():
            exploration = c_puct * child.prior_prob * math.sqrt(self.visit_count) / (1 + child.visit_count)
            score = child.q_value + exploration
            if score > best_score:
                best_score = score
                best_child = child
        return best_child

    def update(self, reward: float):
        self.visit_count += 1
        self.value_sum += reward


class EUDMCTS:
    """
    认知不确定性驱动的动态MCTS
    通过动作先验熵动态调整扩展宽度K*
    """

    def __init__(self, policy_model, env, n_simulations: int = 100,
                 c_puct: float = 1.5, k_base: int = 3, k_min: int = 1,
                 k_max: int = 5, alpha: float = 2.0, n_rollouts: int = 5,
                 gamma: float = 0.99):
        self.policy_model = policy_model
        self.env = env
        self.n_simulations = n_simulations
        self.c_puct = c_puct
        self.k_base = k_base
        self.k_min = k_min
        self.k_max = k_max
        self.alpha = alpha
        self.n_rollouts = n_rollouts
        self.gamma = gamma
        self.entropy_history: List[float] = []
        self.mu_H: Optional[float] = None
        self.sigma_H: Optional[float] = None

    def compute_entropy(self, action_probs: torch.Tensor) -> float:
        probs = action_probs.cpu().numpy()
        probs = np.clip(probs, 1e-10, 1.0)
        entropy = -np.sum(probs * np.log(probs))
        return float(entropy)

    def z_score_normalize(self, H: float) -> float:
        if self.mu_H is None or self.sigma_H is None or self.sigma_H == 0:
            return 0.0
        return (H - self.mu_H) / self.sigma_H

    def compute_dynamic_branching(self, H: float) -> int:
        """
        K*(s_t) = clip(K_base + round(alpha * z(H_t)), K_min, K_max)
        """
        z_H = self.z_score_normalize(H)
        k_star = self.k_base + round(self.alpha * z_H)
        k_star = max(self.k_min, min(self.k_max, k_star))
        return k_star

    def select(self, node: MCTSNode) -> MCTSNode:
        current = node
        while current.is_fully_expanded() and current.children:
            current = current.best_child(self.c_puct)
        return current

    def expand(self, node: MCTSNode, ground_truth: str) -> MCTSNode:
        state = node.state
        action_probs = self.policy_model.get_action_distribution(state)
        entropy = self.compute_entropy(action_probs)
        self.entropy_history.append(entropy)

        k_star = self.compute_dynamic_branching(entropy)
        actions = ActionSpace.ALL_ACTIONS
        probs = action_probs.cpu().numpy()

        top_k_indices = np.argsort(probs)[::-1][:k_star]
        selected_actions = [actions[i] for i in top_k_indices]

        if node.untried_actions is None:
            node.untried_actions = selected_actions.copy()

        if node.untried_actions:
            action = node.untried_actions.pop(0)
            action_idx = actions.index(action)
            next_state = self.env.transition(state, action, self.policy_model)
            child = MCTSNode(state=next_state, parent=node, action=action)
            child.prior_prob = probs[action_idx]
            node.children[action] = child
            return child

        return node

    def evaluate(self, node: MCTSNode, ground_truth: str) -> float:
        if node.action is None or node.action == ActionSpace.STOP:
            docs = self.env.retrieve(node.state.current_query)
            pred = self.env.generate_answer(node.state.current_query, docs)
            reward = self.env.compute_f1(pred, ground_truth)
        else:
            reward = self.env.compute_reward(
                node.parent.state, node.action, self.policy_model, ground_truth
            )
        return reward

    def backpropagate(self, node: MCTSNode, reward: float):
        current = node
        while current is not None:
            current.update(reward)
            current = current.parent

    def search(self, root_state: State, ground_truth: str) -> Tuple[Dict, List[Tuple[State, str, float]]]:
        root = MCTSNode(state=root_state)

        for _ in range(self.n_simulations):
            node = self.select(root)
            if not node.is_fully_expanded():
                node = self.expand(node, ground_truth)
            reward = self.evaluate(node, ground_truth)
            self.backpropagate(node, reward)

        action_stats = {}
        trajectory = []
        for action, child in root.children.items():
            action_stats[action] = (child.visit_count, child.q_value)
            if child.visit_count > 0:
                trajectory.append((root_state, action, child.q_value))

        return action_stats, trajectory

    def update_entropy_stats(self, validation_entropies: List[float]):
        if validation_entropies:
            self.mu_H = np.mean(validation_entropies)
            self.sigma_H = np.std(validation_entropies)
            if self.sigma_H == 0:
                self.sigma_H = 1.0

    def get_best_action(self, root_state: State, ground_truth: str) -> str:
        action_stats, _ = self.search(root_state, ground_truth)
        if not action_stats:
            return ActionSpace.STOP
        best_action = max(action_stats.keys(), key=lambda a: action_stats[a][1])
        return best_action