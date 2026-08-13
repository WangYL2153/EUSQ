#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
train.py
Q-SAR 两阶段训练脚本：SFT + Q-SMPO
"""

import os
import json
import argparse
import torch
import random
import numpy as np
from tqdm import tqdm

from model.rewriter import RewriterModel
from model.q_sar import SFTTrainer, QSMPOTrainer
from search.eud_mcts import EUDMCTS
from data.dataset import QADataset, build_state_from_query
from utils.mdp import RAGEnvironment, ActionSpace


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def collect_eud_mcts_data(policy_model, env, dataset, args):
    """
    使用 EUD-MCTS 收集训练数据
    返回: high_value_trajectories, search_results_for_preference
    """
    mcts = EUDMCTS(
        policy_model=policy_model,
        env=env,
        n_simulations=args.n_simulations,
        c_puct=args.c_puct,
        k_base=args.k_base,
        k_min=args.k_min,
        k_max=args.k_max,
        alpha=args.alpha,
        n_rollouts=args.n_rollouts
    )

    all_trajectories = []
    search_results = []

    print("[Phase 0] 收集 EUD-MCTS 搜索数据...")
    for item in tqdm(dataset[:args.max_search_samples]):
        state = build_state_from_query(item["question"])
        gt = item["answer"]

        action_stats, trajectory = mcts.search(state, gt)

        # 保存高价值轨迹用于 SFT
        for s, a, q_val in trajectory:
            all_trajectories.append({
                "state": s,
                "action": a,
                "q_value": q_val
            })

        # 保存搜索结果用于 Q-SMPO 偏好对构建
        search_results.append({
            "state": state,
            "action_values": {
                a: {"visit": v[0], "q": v[1]}
                for a, v in action_stats.items()
            }
        })

    return all_trajectories, search_results


def stage_sft(model, trajectories, args):
    """阶段1: 监督微调 (SFT)"""
    print("[Phase 1] SFT 训练...")
    trainer = SFTTrainer(model, lr=args.sft_lr, device=args.device)

    # 筛选高价值数据 D_high
    high_value = [t for t in trajectories if t["q_value"] >= args.q_threshold]
    print(f"高价值轨迹数: {len(high_value)} / {len(trajectories)}")

    for epoch in range(args.sft_epochs):
        random.shuffle(high_value)
        epoch_loss = 0.0

        for i in range(0, len(high_value), args.batch_size):
            batch = high_value[i:i + args.batch_size]
            states = [t["state"] for t in batch]
            actions = [t["action"] for t in batch]

            loss = trainer.train_step(states, actions)
            epoch_loss += loss

        avg_loss = epoch_loss / max(1, len(high_value) // args.batch_size)
        print(f"  Epoch {epoch + 1}/{args.sft_epochs}, Loss: {avg_loss:.4f}")

    # 保存参考模型 π_ref
    model.save_pretrained(args.ref_model_path)
    print(f"参考模型已保存至 {args.ref_model_path}")
    return model


def stage_q_smpo(policy_model, ref_model, search_results, args):
    """阶段2: Q-SMPO 偏好优化"""
    print("[Phase 2] Q-SMPO 训练...")
    trainer = QSMPOTrainer(
        policy_model=policy_model,
        ref_model=ref_model,
        beta=args.beta,
        delta=args.delta,
        n_min=args.n_min,
        sigma_max=args.sigma_max,
        lr=args.q_smpo_lr,
        device=args.device
    )

    # 构建偏好对
    preference_pairs = trainer.construct_preference_pairs(search_results)
    print(f"构建偏好对数: {len(preference_pairs)}")

    for epoch in range(args.q_smpo_epochs):
        random.shuffle(preference_pairs)
        epoch_loss = 0.0

        for i in range(0, len(preference_pairs), args.batch_size):
            batch = preference_pairs[i:i + args.batch_size]
            loss = trainer.train_step(batch)
            epoch_loss += loss

        avg_loss = epoch_loss / max(1, len(preference_pairs) // args.batch_size)
        print(f"  Epoch {epoch + 1}/{args.q_smpo_epochs}, Loss: {avg_loss:.4f}")

    return policy_model


def main():
    parser = argparse.ArgumentParser()
    # 模型参数
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--device", type=str, default="cuda")

    # 数据参数
    parser.add_argument("--dataset", type=str, default="hotpotqa")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--max_search_samples", type=int, default=1000)

    # EUD-MCTS 参数
    parser.add_argument("--n_simulations", type=int, default=50)
    parser.add_argument("--c_puct", type=float, default=1.5)
    parser.add_argument("--k_base", type=int, default=3)
    parser.add_argument("--k_min", type=int, default=1)
    parser.add_argument("--k_max", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=2.0)
    parser.add_argument("--n_rollouts", type=int, default=5)

    # SFT 参数
    parser.add_argument("--sft_epochs", type=int, default=3)
    parser.add_argument("--sft_lr", type=float, default=2e-5)
    parser.add_argument("--q_threshold", type=float, default=0.5)

    # Q-SMPO 参数
    parser.add_argument("--q_smpo_epochs", type=int, default=5)
    parser.add_argument("--q_smpo_lr", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--delta", type=float, default=0.05)
    parser.add_argument("--n_min", type=int, default=5)
    parser.add_argument("--sigma_max", type=float, default=0.5)

    # 训练通用参数
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="outputs/q_sar")
    parser.add_argument("--ref_model_path", type=str, default="outputs/q_sar_ref")

    args = parser.parse_args()
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    # 加载数据
    qa_data = QADataset(args.dataset, args.data_dir).load("train")

    # 初始化模型（实际需接入 retriever 和 generator）
    print("初始化重写器模型...")
    policy_model = RewriterModel(args.model_name, device=args.device)

    # 初始化环境（这里使用占位符，实际需实现 RAGEnvironment 的 retriever/generator）
    env = RAGEnvironment(retriever=None, generator=None, n_rollouts=args.n_rollouts)

    # 阶段0: EUD-MCTS 数据收集
    trajectories, search_results = collect_eud_mcts_data(policy_model, env, qa_data, args)

    # 阶段1: SFT
    ref_model = stage_sft(policy_model, trajectories, args)

    # 阶段2: Q-SMPO
    final_model = stage_q_smpo(policy_model, ref_model, search_results, args)

    # 保存最终模型
    final_model.save_pretrained(args.output_dir)
    print(f"训练完成，最终模型保存至 {args.output_dir}")


if __name__ == "__main__":
    main()