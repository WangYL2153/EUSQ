#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
dataset.py
数据集加载与轨迹处理
"""

import json
import os
from typing import List, Dict, Tuple
from torch.utils.data import Dataset
from utils.mdp import State


class QADataset:
    def __init__(self, dataset_name: str, data_dir: str = "data"):
        self.dataset_name = dataset_name
        self.data_dir = data_dir

    def load(self, split: str = "train") -> List[Dict]:
        file_path = os.path.join(self.data_dir, self.dataset_name, f"{split}.json")
        if not os.path.exists(file_path):
            print(f"[Warning] 数据文件 {file_path} 不存在")
            return []
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        formatted_data = []
        for item in data:
            formatted_data.append({
                "question": item.get("question", item.get("query", "")),
                "answer": item.get("answer", item.get("answers", [""])[0]),
                "type": item.get("type", "single-hop"),
                "id": item.get("_id", item.get("id", ""))
            })
        return formatted_data


class SearchTrajectoryDataset(Dataset):
    def __init__(self, trajectories: List[Dict]):
        self.trajectories = trajectories

    def __len__(self):
        return len(self.trajectories)

    def __getitem__(self, idx):
        return self.trajectories[idx]


def build_state_from_query(question: str) -> State:
    return State(original_query=question, history=[])