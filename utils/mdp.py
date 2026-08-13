#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
mdp.py
Q-SAR的MDP环境定义与奖励计算
"""

import torch
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass


@dataclass
class State:
    """重写状态，包含原始查询和重写历史"""
    original_query: str
    history: List[Tuple[str, str]]  # [(action, rewritten_query), ...]

    @property
    def current_query(self) -> str:
        if not self.history:
            return self.original_query
        return self.history[-1][1]

    def to_prompt(self) -> str:
        prompt = f"原始查询: {self.original_query}\n"
        if self.history:
            prompt += "重写历史:\n"
            for i, (action, query) in enumerate(self.history):
                prompt += f"  步骤{i + 1} [{action}]: {query}\n"
        prompt += "当前查询: " + self.current_query + "\n"
        prompt += "请选择动作:"
        return prompt

    def clone(self) -> "State":
        return State(original_query=self.original_query, history=self.history.copy())


class ActionSpace:
    """动作空间定义"""
    DECOMPOSE = "decompose"
    DISAMBIGUATE = "disambiguate"
    ABSTRACT = "abstract"
    EXPAND = "expand"
    STOP = "stop"

    ALL_ACTIONS = [DECOMPOSE, DISAMBIGUATE, ABSTRACT, EXPAND, STOP]
    REWRITE_ACTIONS = [DECOMPOSE, DISAMBIGUATE, ABSTRACT, EXPAND]

    @classmethod
    def get_action_desc(cls, action: str) -> str:
        desc_map = {
            cls.DECOMPOSE: "将复杂查询分解为多个子问题",
            cls.DISAMBIGUATE: "消除查询中的歧义",
            cls.ABSTRACT: "对查询进行抽象概括",
            cls.EXPAND: "扩展查询，补充缺失信息",
            cls.STOP: "终止重写，使用当前查询进行检索"
        }
        return desc_map.get(action, action)


class RAGEnvironment:
    """
    RAG环境：负责执行检索和计算奖励
    基于最终检索结果的F1分数计算回报
    """

    def __init__(self, retriever, generator, n_rollouts: int = 5, gamma: float = 0.99):
        self.retriever = retriever
        self.generator = generator
        self.n_rollouts = n_rollouts
        self.gamma = gamma

    def retrieve(self, query: str, top_k: int = 10) -> List[str]:
        return self.retriever.retrieve(query, top_k=top_k)

    def generate_answer(self, query: str, documents: List[str]) -> str:
        context = "\n".join(documents)
        return self.generator.generate(query, context)

    def compute_f1(self, prediction: str, ground_truth: str) -> float:
        pred_tokens = set(prediction.lower().split())
        gt_tokens = set(ground_truth.lower().split())
        if not pred_tokens or not gt_tokens:
            return 0.0
        common = pred_tokens & gt_tokens
        precision = len(common) / len(pred_tokens) if pred_tokens else 0
        recall = len(common) / len(gt_tokens) if gt_tokens else 0
        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)

    def compute_reward(self, state: State, action: str, policy_model, ground_truth: str) -> float:
        """
        R(s_t, a_t) = (1/n) * sum(F1(rollout_i))
        """
        rewards = []
        for _ in range(self.n_rollouts):
            next_state = self.transition(state, action, policy_model)
            terminal_state = self.rollout(next_state, policy_model)
            docs = self.retrieve(terminal_state.current_query)
            pred_answer = self.generate_answer(terminal_state.current_query, docs)
            f1 = self.compute_f1(pred_answer, ground_truth)
            rewards.append(f1)
        return np.mean(rewards)

    def transition(self, state: State, action: str, policy_model) -> State:
        if action == ActionSpace.STOP:
            return state
        new_state = state.clone()
        rewritten_query = policy_model.rewrite(state, action)
        new_state.history.append((action, rewritten_query))
        return new_state

    def rollout(self, state: State, policy_model) -> State:
        current = state.clone()
        max_steps = 5
        for _ in range(max_steps):
            action_probs = policy_model.get_action_distribution(current)
            action = ActionSpace.ALL_ACTIONS[torch.argmax(action_probs).item()]
            if action == ActionSpace.STOP:
                break
            current = self.transition(current, action, policy_model)
        return current