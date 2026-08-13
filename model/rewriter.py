#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
rewriter.py
基于预训练LLM的重写器模型
"""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import List, Dict

from utils.mdp import State, ActionSpace


class RewriterModel(nn.Module):
    def __init__(self, model_name: str, device: str = "cuda"):
        super().__init__()
        self.model_name = model_name
        self.device = device

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.llm = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True
        ).to(device)

        self.action_head = nn.Linear(
            self.llm.config.hidden_size,
            len(ActionSpace.ALL_ACTIONS)
        ).to(device)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def encode_state(self, state: State) -> Dict[str, torch.Tensor]:
        prompt = state.to_prompt()
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048
        ).to(self.device)
        return inputs

    def get_action_distribution(self, state: State) -> torch.Tensor:
        inputs = self.encode_state(state)
        with torch.no_grad():
            outputs = self.llm(**inputs, output_hidden_states=True)
            last_hidden = outputs.hidden_states[-1][:, -1, :]
            logits = self.action_head(last_hidden)
            probs = torch.softmax(logits, dim=-1)
        return probs.squeeze(0)

    def rewrite(self, state: State, action: str) -> str:
        prompt = self._build_rewrite_prompt(state, action)
        inputs = self.tokenizer(prompt, return_tensors="pt", max_length=2048, truncation=True).to(self.device)
        with torch.no_grad():
            outputs = self.llm.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=self.tokenizer.pad_token_id
            )
        generated = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return self._extract_rewrite_result(generated, prompt)

    def forward(self, states: List[State], actions: List[str] = None, return_action_logits: bool = True):
        prompts = [s.to_prompt() for s in states]
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048
        ).to(self.device)

        outputs = self.llm(**inputs, output_hidden_states=True)
        last_hidden = outputs.hidden_states[-1][:, -1, :]

        result = {}
        if return_action_logits:
            action_logits = self.action_head(last_hidden)
            result["action_logits"] = action_logits
        return result

    def _build_rewrite_prompt(self, state: State, action: str) -> str:
        action_desc = ActionSpace.get_action_desc(action)
        prompt = f"""你是一个查询重写专家。请根据以下信息重写查询。

原始查询: {state.original_query}
当前查询: {state.current_query}
重写历史:
"""
        for i, (act, q) in enumerate(state.history):
            prompt += f"  步骤{i + 1} [{act}]: {q}\n"
        prompt += f"""
当前动作: {action} ({action_desc})
请生成重写后的查询，只输出重写结果：
重写结果:"""
        return prompt

    def _extract_rewrite_result(self, generated: str, prompt: str) -> str:
        result = generated[len(prompt):].strip()
        result = result.split("\n")[0].strip()
        return result if result else generated.strip()

    def save_pretrained(self, save_path: str):
        import os
        os.makedirs(save_path, exist_ok=True)
        self.llm.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        torch.save(self.action_head.state_dict(), os.path.join(save_path, "action_head.pt"))

    def load_pretrained(self, load_path: str):
        import os
        self.llm = AutoModelForCausalLM.from_pretrained(
            load_path,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True
        ).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(load_path, trust_remote_code=True)
        action_head_path = os.path.join(load_path, "action_head.pt")
        if os.path.exists(action_head_path):
            self.action_head.load_state_dict(torch.load(action_head_path, map_location=self.device))