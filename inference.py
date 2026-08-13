#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
inference.py
Q-SAR 推理：自适应多步查询重写
"""

import argparse
import torch
from model.rewriter import RewriterModel
from utils.mdp import State, ActionSpace


def adaptive_rewrite(model, query: str, max_steps: int = 5):
    """
    自适应重写：模型自主决定 Rewrite / Stop
    """
    state = State(original_query=query, history=[])
    print(f"原始查询: {query}")

    for step in range(max_steps):
        probs = model.get_action_distribution(state)
        action_idx = torch.argmax(probs).item()
        action = ActionSpace.ALL_ACTIONS[action_idx]
        prob = probs[action_idx].item()

        print(f"  Step {step + 1}: 动作={action}, 置信度={prob:.4f}")

        if action == ActionSpace.STOP:
            print("  -> 终止重写")
            break

        rewritten = model.rewrite(state, action)
        state.history.append((action, rewritten))
        print(f"  -> 重写结果: {rewritten}")

    print(f"最终查询: {state.current_query}")
    return state.current_query


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--query", type=str, default="Who directed the film that won Best Picture in 2020?")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    model = RewriterModel(args.model_path, device=args.device)
    model.eval()

    with torch.no_grad():
        final_query = adaptive_rewrite(model, args.query)


if __name__ == "__main__":
    main()