---
title: "用图神经网络+Transformer做具身任务规划：一次从玩具代码到 GRID 逐步决策的重构“企图”"
date: 2026-11-29T22:28:05+08:00
draft: false
author: "uestc-fleetsnowfluff"
tags: ["具身智能","图机器学习","Transformer","大一学习笔记"]
categories: ["ML"]
math: true
---

## 引入：
在看具身智能时，突然产生了一个想法：采用GNN加Transformer使具身智能进行决策

但是因为没有现场图片、处理图片的能力、支持复杂场景的算力和购买具身机械的财力，因此只能使用文本输入场景加文本输出决策的方法

## 阶段一：
为了快速验证想法，我构建了一段极度简化的厨房场景具身智能决策代码：

GNN 模块：使用简单的邻接矩阵归一化和线性层，提取环境节点间的空间拓扑特征。

Transformer 模块：将指令通过 Embedding 映射后求均值作为 Query，将 GNN 输出的环境特征作为 Key 和 Value，通过 Cross-Attention 交互，最后接一个线性层输出动作分类。
```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import random

vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2,"把": 3, "苹果": 4, "放": 5, "冰箱": 6, "拿": 7, "刀": 8, "桌子": 9}
actions = {"走向目标": 0, "拿起物体": 1, "打开容器": 2, "放下物体": 3, "关闭容器": 4}
vocab_size = len(vocab)  # 10
num_actions = len(actions) # 5
d_model = 16

class EmbodiedKitchenDataset(Dataset):
    def __init__(self, num_samples=50):
        self.data = []
        self.object_feats = {
            "苹果": [0.5, 0.5, 1.0, 0.0],
            "冰箱": [5.0, 5.0, 2.0, 0.0],
            "刀":   [0.8, 0.8, 3.0, 0.0],
            "桌子": [0.0, 0.0, 4.0, 0.0]
        }
        self.edge_index = torch.tensor([
            [0, 3, 2, 3], 
            [3, 0, 3, 2]  
        ], dtype=torch.long)

        self.templates = [
            (["把", "苹果", "放", "冰箱"], "苹果", actions["走向目标"]),
            (["拿", "刀"], "刀", actions["拿起物体"]),
            (["把", "刀", "放", "桌子"], "刀", actions["放下物体"]),
            (["拿", "苹果"], "苹果", actions["拿起物体"]),
            (["把", "苹果", "放", "桌子"], "苹果", actions["走向目标"]),
        ]
        
        for _ in range(num_samples):
            cmd_words, obj1_name, target_action = random.choice(self.templates)
            
            cmd_ids = [vocab["<bos>"]] + [vocab[w] for w in cmd_words] + [vocab["<eos>"]]
            while len(cmd_ids) < 6:
                cmd_ids.append(vocab["<pad>"])
            cmd_ids = torch.tensor(cmd_ids, dtype=torch.long)
            
            x_env = torch.tensor([
                self.object_feats["苹果"],
                self.object_feats["冰箱"],
                self.object_feats["刀"],
                self.object_feats["桌子"]
            ], dtype=torch.float32)

            if target_action == actions["拿起物体"]:
                for i, (name, feats) in enumerate(self.object_feats.items()):
                    if name == obj1_name:
                        x_env[i, 3] = 1.0
            
            target = torch.tensor(target_action, dtype=torch.long)
            self.data.append((cmd_ids, x_env, self.edge_index, target))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

class GNN(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
    def forward(self, x, edge):
        batch_size, num_nodes, _ = x.shape
        device = x.device

        adj = torch.zeros(batch_size, num_nodes, num_nodes, device=device)
        adj[:, edge[0], edge[1]] = 1.0

        eye = torch.eye(num_nodes, device=device).unsqueeze(0).expand(batch_size, -1, -1)
        adj = adj + eye

        D = adj.sum(dim=2, keepdim=True)
        adj_norm = adj / D

        out = torch.matmul(adj_norm, x) 
        out = self.linear(out)        
        return F.relu(out)

class Transformer(nn.Module):
    def __init__(self, vocab_size, d_model, env_in_dim, num_actions):
        super().__init__()
        self.gnn = GNN(in_dim=env_in_dim, out_dim=d_model)
        self.cmd_embed = nn.Embedding(vocab_size, d_model)
        self.cross_att = nn.MultiheadAttention(embed_dim=d_model, num_heads=2, batch_first=True)
        self.linear = nn.Linear(d_model, num_actions)
        
    def forward(self, cmd_ids, x_env, edge_index):
        cmd_feat = self.cmd_embed(cmd_ids) 
        cmd_query = cmd_feat.mean(dim=1, keepdim=True) 
        env_feat = self.gnn(x_env, edge_index) 
        att_out, att_weights = self.cross_att(query=cmd_query, key=env_feat, value=env_feat)
        logits = self.linear(att_out[:, 0, :])
        return logits

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
train_dataset = EmbodiedKitchenDataset(64)
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
test_dataset = EmbodiedKitchenDataset(8)
test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

model = Transformer(vocab_size, d_model, env_in_dim=4, num_actions=num_actions).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

epochs = 50
lowest_loss = float('inf')

for epoch in range(epochs):
    model.train()
    for cmd_ids, x_env, edge_index, targets in train_loader:
        cmd_ids, x_env, edge_index, targets = cmd_ids.to(device), x_env.to(device), edge_index.to(device), targets.to(device)
        optimizer.zero_grad()
        logits = model(cmd_ids, x_env, edge_index)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()
        
    model.eval()
    running_loss = 0
    with torch.no_grad():
        for cmd_ids, x_env, edge_index, targets in test_loader:
            cmd_ids, x_env, edge_index, targets = cmd_ids.to(device), x_env.to(device), edge_index.to(device), targets.to(device)
            logits = model(cmd_ids, x_env, edge_index)
            loss = criterion(logits, targets)
            running_loss += loss.item()
            
    test_loss = running_loss / len(test_loader)
    print(f"Epoch {epoch+1:02d} | Test Loss: {test_loss:.4f}")
    
    if test_loss < lowest_loss:
        lowest_loss = test_loss
        torch.save(model.state_dict(), 'best_t+t_model.pth')
        print("已保存")
```
loss单调递减，结果：Epoch 50 | Test Loss: 0.0015,估算出准确率约为99.85%
但是该模型的数据集极度潦草，结果过拟合严重，且训练集中包含了全部验证集，因此该模型除了证明思路有效外毫无用处。

于是我陷入获取数据和思考该思路存在意义的困境中

## 阶段二：
后来找到一篇论文《GRID：基于场景图的指令驱动机器人任务规划》，该论文的思路也是使用图机器学习来完成现实场景的任务规划，并在任务准确率上显著高于GPT-4且泛化能力极强。

我获取到了它的[数据集](https://github.com/jackyzengl/GRID_Dataset/tree/master)并开始进一步训练

1.使用离线预处理处理数据集：

将 JSON 格式的场景图和指令数据转化为 PyTorch 能够直接读取的 .pt 文件，并构建了词表
```python
import os
import json
import glob
import torch
from tqdm import tqdm  

SG_PATH_PATTERN = r"*\GRID_Dataset\Mini_Dataset\scene.1.graphs\scene.1.instr.*.sg.*.json"
INSTR_FILE = r"*\GRID_Dataset\Mini_Dataset\scene.1.instr.json"
SAVE_PATH = r"*\GRID_Dataset\processed_data.pt"

TYPE_VOCAB = {'': 0, 'floor': 1, 'large_object': 2, 'room': 3, 'small_object': 4}
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


def build_vocabs(instr_file):
    cmd_vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    action_vocab = {}
    
    with open(instr_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    for cmd in data.get('commands', []):
        text = cmd.get('high', '')
        words = text.lower().replace(".", "").split()
        for w in words:
            if w not in cmd_vocab:
                cmd_vocab[w] = len(cmd_vocab)
                
        low_actions = cmd.get('low', [])
        for act in low_actions:
            verb = act.split()[0] if act else "unknown"
            if verb not in action_vocab:
                action_vocab[verb] = len(action_vocab)
                
    return cmd_vocab, action_vocab

def extract_instr_id(sg_filename):
    parts = sg_filename.split('.')
    for i, p in enumerate(parts):
        if p == 'instr':
            return int(parts[i+1])
    return 0

def process_and_save():
    print("正在扫描指令，构建词表...")
    cmd_vocab, action_vocab = build_vocabs(INSTR_FILE)
    
    instr_dict = {}
    with open(INSTR_FILE, 'r', encoding='utf-8') as f:
        instr_data = json.load(f)
        for cmd in instr_data.get('commands', []):
            cmd_id = int(cmd['id'])  
            
            words = cmd.get('high', '').lower().replace(".", "").split()
            cmd_ids = [cmd_vocab.get(w, cmd_vocab[UNK_TOKEN]) for w in words]
            cmd_ids = cmd_ids[:20] + [cmd_vocab[PAD_TOKEN]] * (20 - len(cmd_ids))
            
            low_actions = cmd.get('low', ["unknown"])
            verb = low_actions[0].split()[0] if low_actions else "unknown"
            target = action_vocab.get(verb, 0)
            
            instr_dict[cmd_id] = {
                "cmd_ids": torch.tensor(cmd_ids, dtype=torch.long),
                "target": torch.tensor(target, dtype=torch.long)
            }

    print(f"【排查2】指令字典包含的 ID: {list(instr_dict.keys())[:10]} ...")

    sg_files = glob.glob(SG_PATH_PATTERN)
    print(f"【排查1】找到 {len(sg_files)} 个 SG 文件")
    
    all_samples = []
    skipped_count = 0
    error_count = 0
    
    for i, sg_path in enumerate(sg_files):
        filename = os.path.basename(sg_path)

        parts = filename.split('.')
        instr_id = -1
        for j, p in enumerate(parts):
            if p == 'instr':
                instr_id = int(parts[j+1])
                break
                
        if i < 5:
            print(f"正在解析 {filename} -> 提取到的 instr_id 是: {instr_id}")
            
        if instr_id not in instr_dict:
            skipped_count += 1
            if i < 5:
                print(f"  -> 没找到 {instr_id} 对应的指令，跳过")
            continue
            
        try:
            with open(sg_path, 'r', encoding='utf-8') as f:
                sg_data = json.load(f)
                
            node_ids = [TYPE_VOCAB.get(n.get('type', ''), 0) for n in sg_data.get('nodes', [])]
            x_env = torch.tensor(node_ids, dtype=torch.long)
            
            edges = sg_data.get('edges', [])
            if len(edges) > 0:
                edge_index = torch.tensor([[e['source'], e['target']] for e in edges], dtype=torch.long).t().contiguous()
            else:
                edge_index = torch.empty((2, 0), dtype=torch.long)
                
            sample = {
                'x_env': x_env,
                'edge_index': edge_index,
                'cmd_ids': instr_dict[instr_id]['cmd_ids'],
                'target': instr_dict[instr_id]['target']
            }
            all_samples.append(sample)
            if i < 5:
                print(f"  -> 解析成功！节点数: {len(node_ids)}")
                
        except Exception as e:
            error_count += 1
            if i < 5:
                print(f"  -> 【报错】解析失败: {e}")

    print(f"\n【排查3】成功解析的样本数: {len(all_samples)}")
    print(f"【排查4】因为找不到对应指令跳过: {skipped_count}")
    print(f"【排查5】解析报错的样本数: {error_count}")

    if len(all_samples) > 0:
        print(f"成功解析 {len(all_samples)} 条数据，正在保存...")
        save_data = {
            'cmd_vocab': cmd_vocab,
            'action_vocab': action_vocab,
            'samples': all_samples
        }
        torch.save(save_data, SAVE_PATH)
        print("保存成功！")
    else:
        print("没有成功解析任何数据，未保存。")
if __name__ == "__main__":
    process_and_save()
```
同时我对原有的网络结构进行了适配：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.data import random_split


class FastGridDataset(Dataset):
    def __init__(self, pt_file_path):
        data = torch.load(pt_file_path)
        self.samples = data['samples']
        self.cmd_vocab = data['cmd_vocab']
        self.action_vocab = data['action_vocab']
        print(f"成功加载数据集，共 {len(self.samples)} 条数据")
        print(f"指令词表大小: {len(self.cmd_vocab)} | 动作词表大小: {len(self.action_vocab)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        # 按顺序返回元组
        return sample['cmd_ids'], sample['x_env'], sample['edge_index'], sample['target']

class GNN(nn.Module):
    def __init__(self, in_dim, out_dim, num_node_types=5):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.node_embed = nn.Embedding(num_node_types, in_dim)
    def forward(self, x, edge):
        x = self.node_embed(x)
        batch_size, num_nodes, _ = x.shape
        if edge.dim() == 3:
            edge = edge.squeeze(0)
        
        adj = torch.zeros(batch_size, num_nodes, num_nodes, device='cuda')
        adj[:, edge[0], edge[1]] = 1.0
 
        eye = torch.eye(num_nodes, device='cuda').unsqueeze(0).expand(batch_size, -1, -1)
        adj = adj + eye

        D = adj.sum(dim=2, keepdim=True)
        adj_norm = adj / D
        
        out = torch.matmul(adj_norm, x)
        out = self.linear(out)          
        return F.relu(out)

class Transformer(nn.Module):
    def __init__(self, vocab_size, d_model, num_actions):
        super().__init__()
        self.gnn = GNN(in_dim=16, out_dim=d_model)
        self.cmd_embed = nn.Embedding(vocab_size, d_model)
        self.cross_att = nn.MultiheadAttention(embed_dim=d_model, num_heads=2, batch_first=True)
        self.linear = nn.Linear(d_model, num_actions)
        
    def forward(self, cmd_ids, x_env, edge_index):
        cmd_feat = self.cmd_embed(cmd_ids) 
        cmd_query = cmd_feat.mean(dim=1, keepdim=True)
   
        env_feat = self.gnn(x_env, edge_index) # [B, 4, d_model]
        
        att_out, att_weights = self.cross_att(query=cmd_query, key=env_feat, value=env_feat) # [B, 1, d_model]
        
        logits = self.linear(att_out[:, 0, :]) # [B, num_actions]
        return logits


dataset = FastGridDataset(r"*\GRID_Dataset\processed_data.pt")
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size
train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

vocab_size = len(dataset.cmd_vocab)
num_actions = len(dataset.action_vocab)
d_model = 32

model = Transformer(vocab_size, d_model, num_actions).to('cuda')
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

epochs = 50
lowest_loss=float('inf')
for epoch in range(epochs):
    model.train()
    total_loss = 0
    
    for cmd_ids, x_env, edge_index, target in train_loader:
        cmd_ids = cmd_ids.to('cuda')
        x_env = x_env.to('cuda')
        edge_index = edge_index.to('cuda')
        target = target.to('cuda')
        
        optimizer.zero_grad()
        logits = model(cmd_ids, x_env, edge_index)
        loss = criterion(logits, target)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch+1:02d} | Loss: {avg_loss:.4f}")
    if avg_loss < lowest_loss:
        lowest_loss = avg_loss
        torch.save(model.state_dict(), 'best_t+t_model.pth')
        print("已保存")
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for cmd_ids, x_env, edge_index, target in test_loader:
            cmd_ids = cmd_ids.to('cuda')
            x_env = x_env.to('cuda')
            edge_index = edge_index.to('cuda')
            target = target.to('cuda')

            logits = model(cmd_ids, x_env, edge_index)

            pred = logits.argmax(dim=1)

            correct += (pred == target).sum().item()
            total += target.size(0)

    print(f"测试集准确率: {correct / total * 100:.2f}%")
```
结果：Epoch 12 | Loss: 0.0000，后面loss一直是零
Epoch 01 | 测试集准确率: 80.43%，Epoch 04 | 后测试集准确率: 100.00%

复盘：问题：只使用了同一场景的459条数据、只预测了第一个动作（low_actions[0]）且batch_size=1。adj多边节点特征被稀释

## 阶段三：
学习：通过PYG进行邻接矩阵的对角拼接，使batch_size可以大于1

通过GAT动态调整解决特征稀释问题

但是问题归根结底还是出现在数据处理和模型思路上，因此该阶段中模型能力没有明显提升。

受限于数据处理与自身能力，我无法自主产出下一阶段的代码，不过最初好奇心已基本满足。

## 阶段四：
该阶段中求助了DeepSeek Harness,以实现如下目标：

1.宾语建模
2.决策粒度：从整条指令一个标签变成当前步骤
3.指令与环境的细粒度对齐
4.词向量共享
5.图结构建模：边类型感知 + 残差 FFN
存在问题：无法进行多动词同时预测

数据处理代码如下：
```python
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
import zlib
from collections import Counter, defaultdict

import torch

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
NONE_TOKEN = "<none>"

DEFAULT_DATA_ROOT = r"*\GRID_Dataset\Mini_Dataset"
DEFAULT_OUT = r"*\grid_processed.pt"

EDGE_TYPES = ["self", "in", "near", "grasp", "rev_in", "rev_near", "rev_grasp"]

WORD_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """把英文指令/物体描述切成小写词。"""
    return WORD_RE.findall((text or "").lower())


def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def scene_step_path(data_root: str, scene: str, instr_id: int, kind: str, step: int) -> str:
    return os.path.join(
        data_root, f"{scene}.graphs", f"{scene}.instr.{instr_id}.{kind}.{step}.json"
    )


def parse_low_action(action: str):
    """'place_to coffee table 17' -> ('place_to', 17, 'coffee table')"""
    parts = action.split()
    verb = parts[0]
    target_id = int(parts[-1])
    label = " ".join(parts[1:-1])
    return verb, target_id, label


# ---------------------------------------------------------------------------
# 第一遍：统计词表 / 图属性
# ---------------------------------------------------------------------------
def collect_vocabulary(data_root: str, scenes: list[str]):
    word_counter = Counter()
    type_set, state_set, op_set, edge_set, verb_set = set(), set(), set(), set(), set()
    max_cmd_len = 0
    max_node_words = 1
    n_pairs = 0
    n_steps = 0

    for scene in scenes:
        instr_path = os.path.join(data_root, f"{scene}.instr.json")
        if not os.path.exists(instr_path):
            raise FileNotFoundError(f"找不到指令文件：{instr_path}")
        commands = load_json(instr_path)["commands"]
        n_steps += sum(len(c["low"]) for c in commands)

        for cmd in commands:
            toks = tokenize(cmd.get("high", ""))
            max_cmd_len = max(max_cmd_len, len(toks))
            word_counter.update(toks)
            for act in cmd.get("low", []):
                if not act:
                    continue
                verb_set.add(act.split()[0])

            for step in range(len(cmd["low"])):
                sg_path = scene_step_path(data_root, scene, int(cmd["id"]), "sg", step)
                rg_path = scene_step_path(data_root, scene, int(cmd["id"]), "rg", step)
                if not (os.path.exists(sg_path) and os.path.exists(rg_path)):
                    continue
                sg = load_json(sg_path)
                rg = load_json(rg_path)
                n_pairs += 1

                for graph in (sg, rg):
                    for node in graph.get("nodes", []):
                        attrs = node.get("attributes", {}) or {}
                        type_set.add(node.get("type", ""))
                        state_set.add(attrs.get("state", "") or "")
                        op_set.update(o for o in (attrs.get("operation", []) or []) if o)
                        text = f"{attrs.get('color', '')} {attrs.get('label', '')}".strip()
                        toks = tokenize(text)
                        if toks:
                            max_node_words = max(max_node_words, len(toks))
                            word_counter.update(toks)
                    for edge in graph.get("edges", []):
                        edge_set.add(edge.get("type", ""))

    word_vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1, NONE_TOKEN: 2}
    for w in sorted(word_counter):
        if w not in word_vocab:
            word_vocab[w] = len(word_vocab)

    type_vocab = {"": 0}
    for t in sorted(type_set | {"robot"}):
        if t == "":
            continue
        type_vocab[t] = len(type_vocab)

    state_vocab = {"": 0}
    for s in sorted(state_set):
        if s == "":
            continue
        state_vocab[s] = len(state_vocab)

    op_vocab = {o: i for i, o in enumerate(sorted(op_set))}
    verb_vocab = {v: i for i, v in enumerate(sorted(verb_set))}

    # 原始数据只有 in/near/grasp；反向边和 self 边由我们补
    edge_vocab = {e: i for i, e in enumerate(EDGE_TYPES)}
    for e in sorted(edge_set):
        if e not in edge_vocab:
            edge_vocab[e] = len(edge_vocab)

    return {
        "word_vocab": word_vocab,
        "type_vocab": type_vocab,
        "state_vocab": state_vocab,
        "op_vocab": op_vocab,
        "verb_vocab": verb_vocab,
        "edge_vocab": edge_vocab,
        "max_cmd_len": max_cmd_len,
        "max_node_words": max_node_words,
        "n_pairs": n_pairs,
        "n_steps": n_steps,
    }


# ---------------------------------------------------------------------------
# 单步样本构建
# ---------------------------------------------------------------------------
def build_sample(
    data_root: str,
    scene: str,
    cmd: dict,
    step: int,
    vocabs: dict,
    max_cmd_len: int,
    max_node_words: int,
    shuffle_nodes: bool,
    stats: Counter,
):
    instr_id = int(cmd["id"])
    actions = cmd.get("low", [])
    action = actions[step]
    verb, target_id, _ = parse_low_action(action)

    sg = load_json(scene_step_path(data_root, scene, instr_id, "sg", step))
    rg = load_json(scene_step_path(data_root, scene, instr_id, "rg", step))

    word_vocab = vocabs["word_vocab"]
    type_vocab = vocabs["type_vocab"]
    state_vocab = vocabs["state_vocab"]
    op_vocab = vocabs["op_vocab"]
    edge_vocab = vocabs["edge_vocab"]

    # ---- 节点属性容器 -------------------------------------------------
    node_types, node_states, node_ops = [], [], []
    node_labels, node_colors = [], []
    node_texts, node_ids, node_kinds, node_candidate = [], [], [], []
    node_match = []  # 节点文本词有多少比例出现在指令里（词面匹配先验）
    node_match_exact = []  # 节点完整短语是否连续出现在指令里（精确匹配先验）
    cmd_token_list = tokenize(cmd.get("high", ""))
    cmd_token_set = set(cmd_token_list)
    id2idx = {}

    def contains_span(seq, sub):
        if not sub:
            return False
        n = len(sub)
        return any(seq[i:i + n] == sub for i in range(len(seq) - n + 1))

    def add_node(node: dict, kind: int, candidate: bool):
        attrs = node.get("attributes", {}) or {}
        color = attrs.get("color", "") or ""
        label = attrs.get("label", "") or ""
        state = attrs.get("state", "") or ""
        ops = attrs.get("operation", []) or []
        idx = len(node_types)
        node_types.append(type_vocab.get(node.get("type", ""), 0))
        node_states.append(state_vocab.get(state, 0))
        op_vec = [0.0] * max(1, len(op_vocab))
        for o in ops:
            if o in op_vocab:
                op_vec[op_vocab[o]] = 1.0
        node_ops.append(op_vec)
        node_labels.append(label)
        node_colors.append(color)
        toks = tokenize(f"{color} {label}")
        node_texts.append(toks if toks else [NONE_TOKEN])
        if toks:
            uniq = set(toks)
            node_match.append(len(uniq & cmd_token_set) / len(uniq))
            node_match_exact.append(1.0 if contains_span(cmd_token_list, toks) else 0.0)
        else:
            node_match.append(0.0)
            node_match_exact.append(0.0)
        node_ids.append(int(node.get("id", -1)))
        node_kinds.append(kind)
        node_candidate.append(bool(candidate))
        return idx

    # 场景图节点
    for node in sg.get("nodes", []):
        idx = add_node(node, kind=0, candidate=True)
        id2idx[int(node.get("id", idx))] = idx

    n_scene_nodes = len(node_types)

    def find_scene_node(label: str, color: str, prefer_type: str | None = None):
        cands = [
            i for i in range(n_scene_nodes)
            if node_labels[i] == label and node_colors[i] == color
        ]
        if prefer_type:
            typed = [i for i in cands if node_types[i] == type_vocab.get(prefer_type, -1)]
            if typed:
                cands = typed
        return cands[0] if cands else None

    # 机器人节点
    robot_idx = add_node(
        {"id": -1, "type": "robot", "attributes": {"color": "", "label": "", "state": "", "operation": []}},
        kind=1,
        candidate=False,
    )

    edges, edge_type_ids = [], []

    def add_edge(src: int, dst: int, etype: str):
        if 0 <= src < len(node_types) and 0 <= dst < len(node_types):
            edges.append((src, dst))
            edge_type_ids.append(edge_vocab.get(etype, edge_vocab.get("in", 0)))

    # 场景图原始边（双向）
    for e in sg.get("edges", []):
        s = id2idx.get(int(e.get("source", -1)))
        t = id2idx.get(int(e.get("target", -1)))
        if s is None or t is None:
            stats["skip_sg_edge"] += 1
            continue
        add_edge(s, t, "in")
        add_edge(t, s, "rev_in")

    # ---- rg 状态图：near / grasp / in --------------------------------
    rg_nodes = {int(n.get("id", -1)): n for n in rg.get("nodes", [])}
    rg_edges = rg.get("edges", [])
    robot_rg_id = next((int(n["id"]) for n in rg.get("nodes", []) if n.get("type") == "robot"), None)

    def rg_attr_node(nid: int):
        return rg_nodes.get(int(nid))

    # 房间
    room_node = None
    if robot_rg_id is not None:
        for e in rg_edges:
            if e.get("type") == "in" and int(e.get("source", -1)) == robot_rg_id:
                room_node = rg_attr_node(int(e.get("target", -1)))
                break
    if room_node is not None:
        attrs = room_node.get("attributes", {}) or {}
        room_label = attrs.get("label", "") or ""
        if room_label:
            room_idx = next(
                (i for i in range(n_scene_nodes)
                 if node_types[i] == type_vocab.get("room", -1) and node_labels[i] == room_label),
                None,
            )
            if room_idx is not None:
                add_edge(robot_idx, room_idx, "in")
                add_edge(room_idx, robot_idx, "rev_in")
                stats["room_matched"] += 1
            else:
                stats["room_not_found"] += 1
        else:
            stats["room_empty"] += 1
    else:
        stats["room_empty"] += 1

    # 额外节点（被搬运但不在 sg 里的物体）去重表
    extra_nodes: dict[tuple[str, str, str], int] = {}

    def link_state_node(rg_node: dict | None, edge_name: str, kind: int, stat_name: str):
        if rg_node is None:
            stats[stat_name + "_empty"] += 1
            return
        attrs = rg_node.get("attributes", {}) or {}
        label = attrs.get("label", "") or ""
        color = attrs.get("color", "") or ""
        node_type = rg_node.get("type", "") or ""
        if not label and not color:
            stats[stat_name + "_empty"] += 1
            return

        idx = find_scene_node(label, color, prefer_type=node_type if node_type in type_vocab else None)
        if idx is not None:
            add_edge(robot_idx, idx, edge_name)
            add_edge(idx, robot_idx, "rev_" + edge_name)
            stats[stat_name + "_matched"] += 1
            return

        key = (node_type, color, label)
        if key in extra_nodes:
            idx = extra_nodes[key]
        else:
            idx = add_node(
                {
                    "id": rg_node.get("id", -1),
                    "type": node_type,
                    "attributes": {"color": color, "label": label, "state": "", "operation": []},
                },
                kind=kind,
                candidate=False,
            )
            extra_nodes[key] = idx
            stats[stat_name + "_extra_node"] += 1
        add_edge(robot_idx, idx, edge_name)
        add_edge(idx, robot_idx, "rev_" + edge_name)

    # near
    near_node = None
    if robot_rg_id is not None:
        for e in rg_edges:
            if e.get("type") == "near" and int(e.get("target", -1)) == robot_rg_id:
                near_node = rg_attr_node(int(e.get("source", -1)))
                break
    link_state_node(near_node, "near", kind=2, stat_name="near")

    # held
    held_node = None
    if robot_rg_id is not None:
        for e in rg_edges:
            if e.get("type") == "grasp" and int(e.get("source", -1)) == robot_rg_id:
                held_node = rg_attr_node(int(e.get("target", -1)))
                break
    link_state_node(held_node, "grasp", kind=3, stat_name="held")

    # 每个节点一条 self 边，保证没有孤立节点/空边
    for i in range(len(node_types)):
        add_edge(i, i, "self")

    # ---- 目标节点 -----------------------------------------------------
    target_idx = id2idx.get(int(target_id))
    if target_idx is None:
        stats["skip_target_missing"] += 1
        return None
    if node_types[target_idx] == type_vocab.get("", 0):
        stats["skip_target_empty_type"] += 1
        return None

    target_label = node_labels[target_idx]
    target_color = node_colors[target_idx]
    target_type = next((k for k, v in type_vocab.items() if v == node_types[target_idx]), "")

    # 统计 high 是否提到目标实体（只用于报告，不参与训练）
    high_toks = set(tokenize(cmd.get("high", "")))
    if target_type != "floor":
        label_toks = set(tokenize(target_label))
        stats["target_label_in_high"] += int(label_toks <= high_toks)
        stats["target_color_in_high"] += int((not target_color) or (target_color in high_toks))

    # ---- 指令 token ---------------------------------------------------
    cmd_toks = tokenize(cmd.get("high", ""))[:max_cmd_len]
    cmd_ids = [word_vocab.get(w, word_vocab[UNK_TOKEN]) for w in cmd_toks]
    cmd_ids = cmd_ids + [word_vocab[PAD_TOKEN]] * (max_cmd_len - len(cmd_ids))

    # ---- 节点文本 token ----------------------------------------------
    node_text_ids = []
    for toks in node_texts:
        ids = [word_vocab.get(w, word_vocab[UNK_TOKEN]) for w in toks[:max_node_words]]
        ids = ids + [word_vocab[PAD_TOKEN]] * (max_node_words - len(ids))
        node_text_ids.append(ids)

    # ---- 节点重排（防止模型靠节点位置/原始 id 走捷径）-----------------
    n_nodes = len(node_types)
    if shuffle_nodes:
        seed = zlib.crc32(f"{scene}:{instr_id}:{step}".encode("utf-8")) & 0xFFFFFFFF
        g = torch.Generator().manual_seed(seed)
        order = torch.randperm(n_nodes, generator=g)
        old_to_new = torch.empty(n_nodes, dtype=torch.long)
        old_to_new[order] = torch.arange(n_nodes, dtype=torch.long)

        def perm(lst):
            return [lst[i] for i in order.tolist()]

        node_types = perm(node_types)
        node_states = perm(node_states)
        node_ops = perm(node_ops)
        node_labels = perm(node_labels)
        node_colors = perm(node_colors)
        node_texts = perm(node_texts)
        node_text_ids = perm(node_text_ids)
        node_ids = perm(node_ids)
        node_kinds = perm(node_kinds)
        node_candidate = perm(node_candidate)
        node_match = perm(node_match)
        node_match_exact = perm(node_match_exact)

        edge_t = torch.tensor(edges, dtype=torch.long).view(-1, 2)
        edge_t = old_to_new[edge_t]
        edges = edge_t.tolist()
        target_idx = int(old_to_new[target_idx].item())

    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    if edge_index.numel() == 0:
        edge_index = torch.empty((2, 0), dtype=torch.long)

    sample = {
        "node_word_ids": torch.tensor(node_text_ids, dtype=torch.long),  # [N, Ln]
        "x_type": torch.tensor(node_types, dtype=torch.long),            # [N]
        "x_state": torch.tensor(node_states, dtype=torch.long),          # [N]
        "x_op": torch.tensor(node_ops, dtype=torch.float32),             # [N, O]
        "edge_index": edge_index,                                        # [2, E]
        "edge_type": torch.tensor(edge_type_ids, dtype=torch.long),      # [E]
        "cmd_ids": torch.tensor(cmd_ids, dtype=torch.long),              # [L]
        "verb": torch.tensor(vocabs["verb_vocab"][verb], dtype=torch.long),
        "node_target": torch.tensor(target_idx, dtype=torch.long),
        "node_candidate": torch.tensor(node_candidate, dtype=torch.bool),  # [N]
        "node_match": torch.tensor(node_match, dtype=torch.float32).unsqueeze(-1),  # [N,1]
        "node_match_exact": torch.tensor(node_match_exact, dtype=torch.float32).unsqueeze(-1),  # [N,1]
        # 下面这些只用于评估/可视化，不送进模型
        "node_ids": torch.tensor(node_ids, dtype=torch.long),
        "node_label_ids": torch.tensor(
            [vocabs["label_vocab"].get(x, 0) for x in node_labels], dtype=torch.long
        ),
        "node_color_ids": torch.tensor(
            [vocabs["color_vocab"].get(x, 0) for x in node_colors], dtype=torch.long
        ),
        "target_label_id": torch.tensor(vocabs["label_vocab"].get(target_label, 0), dtype=torch.long),
        "target_color_id": torch.tensor(vocabs["color_vocab"].get(target_color, 0), dtype=torch.long),
        "target_type": target_type,
        "meta": {
            "scene": scene,
            "instr_id": instr_id,
            "step": step,
            "n_steps": len(actions),
            "task_type": cmd.get("type", ""),
            "high": cmd.get("high", ""),
            "low_action": action,
            "verb": verb,
            "target_id": int(target_id),
            "target_label": target_label,
            "target_color": target_color,
            "target_type": target_type,
            "n_nodes": len(node_types),
            "n_edges": int(edge_index.size(1)),
        },
    }
    return sample


# ---------------------------------------------------------------------------
# 数据集划分
# ---------------------------------------------------------------------------
def make_splits(samples: list[dict], mode: str, seed: int, val_ratio: float, test_ratio: float):
    rng = random.Random(seed)
    n = len(samples)
    train_idx, val_idx, test_idx = [], [], []

    if mode == "group":
        # 按 (scene, instr_id) 分组，同一指令的所有步只出现在一个 split
        groups = defaultdict(list)
        for i, s in enumerate(samples):
            groups[(s["meta"]["scene"], s["meta"]["instr_id"])].append(i)

        by_type = defaultdict(list)
        for key, idxs in groups.items():
            by_type[samples[idxs[0]]["meta"]["task_type"]].append((key, idxs))

        for task_type, gs in by_type.items():
            rng.shuffle(gs)
            m = len(gs)
            if m == 1:
                train_idx.extend(gs[0][1])
            elif m == 2:
                train_idx.extend(gs[0][1])
                val_idx.extend(gs[1][1])
            elif m == 3:
                train_idx.extend(gs[0][1])
                val_idx.extend(gs[1][1])
                test_idx.extend(gs[2][1])
            else:
                n_test = max(1, int(round(m * test_ratio)))
                n_val = max(1, int(round(m * val_ratio)))
                if n_test + n_val >= m:
                    n_test = 1
                    n_val = 1
                n_train = m - n_test - n_val
                for _, idxs in gs[:n_train]:
                    train_idx.extend(idxs)
                for _, idxs in gs[n_train:n_train + n_val]:
                    val_idx.extend(idxs)
                for _, idxs in gs[n_train + n_val:]:
                    test_idx.extend(idxs)

    elif mode == "scene":
        # 跨场景：用较大的 scene.2 训练，scene.1 的指令按 3:7 分 val/test
        s1_groups = defaultdict(list)
        for i, s in enumerate(samples):
            if s["meta"]["scene"] == "scene.1":
                s1_groups[(s["meta"]["scene"], s["meta"]["instr_id"])].append(i)
            else:
                train_idx.append(i)
        gs = list(s1_groups.values())
        rng.shuffle(gs)
        n_val = max(1, int(round(len(gs) * 0.3)))
        for idxs in gs[:n_val]:
            val_idx.extend(idxs)
        for idxs in gs[n_val:]:
            test_idx.extend(idxs)

    else:
        raise ValueError(f"未知 split-mode: {mode}")

    # 去重排序，防止极端情况下重复
    train_idx = sorted(set(train_idx))
    val_idx = sorted(set(val_idx) - set(train_idx))
    test_idx = sorted(set(test_idx) - set(train_idx) - set(val_idx))
    return {"train": train_idx, "val": val_idx, "test": test_idx}


# ---------------------------------------------------------------------------
# 校验 + 统计
# ---------------------------------------------------------------------------
def validate_samples(samples: list[dict], vocabs: dict):
    for i, s in enumerate(samples):
        n = s["x_type"].numel()
        assert s["node_target"].numel() == 1
        t = int(s["node_target"].item())
        assert 0 <= t < n, f"sample {i}: target {t} / N {n}"
        assert s["node_candidate"][t].item(), f"sample {i}: target 不是候选节点"
        assert s["node_match"].shape == (n, 1), f"sample {i}: node_match shape"
        assert s["node_match_exact"].shape == (n, 1), f"sample {i}: node_match_exact shape"
        assert s["node_word_ids"].shape == (n, vocabs["max_node_words"]), f"sample {i}: node_word_ids shape"
        assert s["x_op"].shape == (n, max(1, len(vocabs["op_vocab"]))), f"sample {i}: x_op shape"
        assert s["edge_index"].shape[0] == 2
        assert s["edge_type"].numel() == s["edge_index"].size(1)
        assert int(s["edge_index"].max()) < n, f"sample {i}: edge 越界"
        assert int(s["edge_index"].min()) >= 0
        assert s["cmd_ids"].numel() == vocabs["max_cmd_len"]
        assert int(s["cmd_ids"].max()) < len(vocabs["word_vocab"])
        assert int(s["x_type"].max()) < len(vocabs["type_vocab"])
        assert int(s["x_state"].max()) < len(vocabs["state_vocab"])
        assert int(s["edge_type"].max()) < len(vocabs["edge_vocab"])


def summarize(samples: list[dict], splits: dict, vocabs: dict, stats: Counter, args):
    by_scene = Counter(s["meta"]["scene"] for s in samples)
    by_verb = Counter(s["meta"]["verb"] for s in samples)
    by_type = Counter(s["meta"]["task_type"] for s in samples)
    by_target_type = Counter(s["meta"]["target_type"] for s in samples)
    n_nodes = [s["meta"]["n_nodes"] for s in samples]

    def split_stats(indices):
        if not indices:
            return {"n": 0}
        sub = [samples[i] for i in indices]
        return {
            "n": len(indices),
            "scenes": dict(Counter(s["meta"]["scene"] for s in sub)),
            "verbs": dict(Counter(s["meta"]["verb"] for s in sub)),
            "task_types": len(set(s["meta"]["task_type"] for s in sub)),
            "instructions": len(set((s["meta"]["scene"], s["meta"]["instr_id"]) for s in sub)),
        }

    summary = {
        "n_samples": len(samples),
        "scenes": dict(by_scene),
        "verbs": dict(by_verb),
        "task_types": dict(by_type),
        "target_types": dict(by_target_type),
        "graph_nodes": {
            "min": min(n_nodes) if n_nodes else 0,
            "max": max(n_nodes) if n_nodes else 0,
            "mean": round(sum(n_nodes) / max(1, len(n_nodes)), 2),
        },
        "vocab_sizes": {
            "word": len(vocabs["word_vocab"]),
            "type": len(vocabs["type_vocab"]),
            "state": len(vocabs["state_vocab"]),
            "op": len(vocabs["op_vocab"]),
            "verb": len(vocabs["verb_vocab"]),
            "edge": len(vocabs["edge_vocab"]),
            "label": len(vocabs["label_vocab"]),
            "color": len(vocabs["color_vocab"]),
        },
        "max_cmd_len": vocabs["max_cmd_len"],
        "max_node_words": vocabs["max_node_words"],
        "splits": {k: split_stats(v) for k, v in splits.items()},
        "skip_and_match": dict(stats),
        "coverage": {
            "target_label_in_high": stats.get("target_label_in_high", 0),
            "target_color_in_high": stats.get("target_color_in_high", 0),
            "non_finish_samples": sum(1 for s in samples if s["meta"]["target_type"] != "floor"),
        },
    }
    return summary


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    parser.add_argument("--scenes", nargs="+", default=["scene.1", "scene.2"])
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--split-mode", choices=["group", "scene"], default="group")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--max-cmd-len", type=int, default=40)
    parser.add_argument("--max-node-words", type=int, default=6)
    parser.add_argument("--no-shuffle-nodes", action="store_true")
    parser.add_argument("--stats-json", default=r"*\grid_processed_stats.json")
    args = parser.parse_args()

    t0 = time.time()
    print("=" * 78)
    print("GRID 逐步决策数据集预处理")
    print("=" * 78)
    print(f"数据目录: {args.data_root}")
    print(f"场景: {args.scenes}")
    print(f"输出: {args.out}")

    print("\n[1/4] 扫描词表与图属性 ...")
    vocabs_raw = collect_vocabulary(args.data_root, args.scenes)

    # 标签/颜色词表只用于评估和统计，模型本身用共享词表编码节点文本
    label_set, color_set = set(), set()
    for scene in args.scenes:
        p = os.path.join(args.data_root, f"{scene}.scene_graph.json")
        if os.path.exists(p):
            sg = load_json(p)
            for node in sg.get("nodes", []):
                attrs = node.get("attributes", {}) or {}
                label_set.add(attrs.get("label", "") or "")
                color_set.add(attrs.get("color", "") or "")
    # 逐 step 的附加物体也补进来
    for scene in args.scenes:
        commands = load_json(os.path.join(args.data_root, f"{scene}.instr.json"))["commands"]
        for cmd in commands:
            for step in range(len(cmd["low"])):
                p = scene_step_path(args.data_root, scene, int(cmd["id"]), "rg", step)
                if not os.path.exists(p):
                    continue
                rg = load_json(p)
                for node in rg.get("nodes", []):
                    attrs = node.get("attributes", {}) or {}
                    label_set.add(attrs.get("label", "") or "")
                    color_set.add(attrs.get("color", "") or "")

    label_vocab = {"": 0}
    for x in sorted(label_set):
        if x == "":
            continue
        label_vocab[x] = len(label_vocab)
    color_vocab = {"": 0}
    for x in sorted(color_set):
        if x == "":
            continue
        color_vocab[x] = len(color_vocab)

    max_cmd_len = min(args.max_cmd_len, max(1, vocabs_raw["max_cmd_len"]))
    max_node_words = min(args.max_node_words, max(1, vocabs_raw["max_node_words"]))

    vocabs = {
        "word_vocab": vocabs_raw["word_vocab"],
        "type_vocab": vocabs_raw["type_vocab"],
        "state_vocab": vocabs_raw["state_vocab"],
        "op_vocab": vocabs_raw["op_vocab"],
        "verb_vocab": vocabs_raw["verb_vocab"],
        "edge_vocab": vocabs_raw["edge_vocab"],
        "label_vocab": label_vocab,
        "color_vocab": color_vocab,
        "max_cmd_len": max_cmd_len,
        "max_node_words": max_node_words,
    }
    print(f"  指令最大词数: {vocabs_raw['max_cmd_len']} -> 截断/补齐到 {max_cmd_len}")
    print(f"  节点文本最大词数: {vocabs_raw['max_node_words']} -> {max_node_words}")
    print(f"  词表: word={len(vocabs['word_vocab'])} type={len(vocabs['type_vocab'])} "
          f"state={len(vocabs['state_vocab'])} op={len(vocabs['op_vocab'])} "
          f"verb={len(vocabs['verb_vocab'])} edge={len(vocabs['edge_vocab'])}")
    print(f"  动词: {vocabs['verb_vocab']}")

    print("\n[2/4] 构建逐步样本 ...")
    stats = Counter()
    samples = []
    for scene in args.scenes:
        commands = load_json(os.path.join(args.data_root, f"{scene}.instr.json"))["commands"]
        for ci, cmd in enumerate(commands):
            for step in range(len(cmd["low"])):
                sample = build_sample(
                    args.data_root, scene, cmd, step, vocabs,
                    max_cmd_len, max_node_words,
                    shuffle_nodes=not args.no_shuffle_nodes,
                    stats=stats,
                )
                if sample is not None:
                    samples.append(sample)
            if (ci + 1) % 100 == 0:
                print(f"  {scene}: {ci + 1}/{len(commands)} 条指令, 累计 {len(samples)} 个样本")
    print(f"  共构建 {len(samples)} 个逐步样本")

    print("\n[3/4] 划分数据集 ...")
    splits = make_splits(samples, args.split_mode, args.seed, args.val_ratio, args.test_ratio)
    for k, v in splits.items():
        print(f"  {k}: {len(v)} 个样本")
    if not splits["train"]:
        raise RuntimeError("训练集为空，请检查数据或 split-mode")
    if not splits["val"] or not splits["test"]:
        raise RuntimeError("验证集或测试集为空：请增加数据，或改用 --split-mode group")

    print("\n[4/4] 校验并保存 ...")
    validate_samples(samples, vocabs)
    summary = summarize(samples, splits, vocabs, stats, args)
    summary["data_root"] = args.data_root
    summary["scenes"] = args.scenes
    summary["split_mode"] = args.split_mode

    payload = {
        "format_version": 2,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "meta": summary,
        "vocabs": vocabs,
        "splits": splits,
        "samples": samples,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(payload, args.out)
    with open(args.stats_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 78)
    print("完成")
    print("=" * 78)
    print(f"样本数: {summary['n_samples']}")
    print(f"场景分布: {summary['scenes']}")
    print(f"动词分布: {summary['verbs']}")
    print(f"目标类型: {summary['target_types']}")
    print(f"图规模: {summary['graph_nodes']}")
    print(f"训练/验证/测试: {len(splits['train'])} / {len(splits['val'])} / {len(splits['test'])}")
    print(f"high 覆盖目标标签: {summary['coverage']['target_label_in_high']} / "
          f"{summary['coverage']['non_finish_samples']}")
    print(f"数据集: {args.out}")
    print(f"统计:   {args.stats_json}")
    print(f"耗时:   {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
```
模型及训练部分：
```python
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import Counter, defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, Subset
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader as PyGDataLoader
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import to_dense_batch


# ---------------------------------------------------------------------------
# 数据集
# ---------------------------------------------------------------------------
class GridStepDataset(Dataset):
    """读取 grid_preprocess.py 生成的逐步决策数据集。"""

    def __init__(self, pt_file_path: str):
        payload = torch.load(pt_file_path, map_location="cpu", weights_only=False)
        self.samples = payload["samples"]
        self.vocabs = payload["vocabs"]
        self.splits = payload["splits"]
        self.meta = payload.get("meta", {})

        self.word_vocab = self.vocabs["word_vocab"]
        self.type_vocab = self.vocabs["type_vocab"]
        self.state_vocab = self.vocabs["state_vocab"]
        self.op_vocab = self.vocabs["op_vocab"]
        self.verb_vocab = self.vocabs["verb_vocab"]
        self.edge_vocab = self.vocabs["edge_vocab"]
        self.label_vocab = self.vocabs["label_vocab"]
        self.color_vocab = self.vocabs["color_vocab"]
        self.max_cmd_len = int(self.vocabs["max_cmd_len"])
        self.max_node_words = int(self.vocabs["max_node_words"])
        self.pad_id = self.word_vocab["<pad>"]

        self.id2verb = {v: k for k, v in self.verb_vocab.items()}
        self.id2label = {v: k for k, v in self.label_vocab.items()}
        self.id2color = {v: k for k, v in self.color_vocab.items()}

        print(f"成功加载数据集：{len(self.samples)} 个逐步样本")
        print(f"  指令词表: {len(self.word_vocab)} | 节点类型: {len(self.type_vocab)} "
              f"| 状态: {len(self.state_vocab)} | 操作: {len(self.op_vocab)} "
              f"| 边类型: {len(self.edge_vocab)} | 动词: {len(self.verb_vocab)}")
        print(f"  指令长度: {self.max_cmd_len} | 节点文本长度: {self.max_node_words}")
        print(f"  划分: train={len(self.splits['train'])} val={len(self.splits['val'])} "
              f"test={len(self.splits['test'])}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> Data:
        s = self.samples[idx]
        return Data(
            node_word_ids=s["node_word_ids"],
            x_type=s["x_type"],
            x_state=s["x_state"],
            x_op=s["x_op"],
            edge_index=s["edge_index"],
            edge_type=s["edge_type"],
            cmd_ids=s["cmd_ids"],
            verb=s["verb"],
            node_target=s["node_target"],
            node_candidate=s["node_candidate"],
            node_match=s["node_match"],
            node_match_exact=s["node_match_exact"],
            sample_idx=torch.tensor([idx], dtype=torch.long),
        )

    def describe(self, indices) -> str:
        sub = [self.samples[i] for i in indices]
        scenes = Counter(s["meta"]["scene"] for s in sub)
        verbs = Counter(s["meta"]["verb"] for s in sub)
        types = Counter(s["meta"]["task_type"] for s in sub)
        return (f"n={len(sub)} scenes={dict(scenes)} verbs={dict(verbs)} "
                f"task_types={len(types)}")


# ---------------------------------------------------------------------------
# 节点编码
# ---------------------------------------------------------------------------
class NodeEncoder(nn.Module):
    """类型/状态/操作 one-hot + 颜色标签文本的共享词向量。"""

    def __init__(self, num_types: int, num_states: int,
                 num_ops: int, d_model: int, dropout: float):
        super().__init__()
        self.type_emb = nn.Embedding(num_types, d_model)
        self.state_emb = nn.Embedding(num_states, d_model)
        self.op_proj = nn.Linear(max(1, num_ops), d_model)
        self.match_proj = nn.Linear(1, d_model)
        self.match_exact_proj = nn.Linear(1, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, batch, word_emb: nn.Embedding) -> torch.Tensor:
        ids = batch.node_word_ids                       # [N_total, Ln]
        mask = ids != 0                                 # pad=0
        e = word_emb(ids)                               # [N_total, Ln, d]
        e = e * mask.unsqueeze(-1).float()
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1).float()
        text = e.sum(dim=1) / denom                     # [N_total, d]

        h = text
        h = h + self.type_emb(batch.x_type)
        h = h + self.state_emb(batch.x_state)
        h = h + self.op_proj(batch.x_op)
        h = h + self.match_proj(batch.node_match)       # 词面匹配先验
        h = h + self.match_exact_proj(batch.node_match_exact)  # 连续短语匹配先验
        return self.norm(self.drop(h))


# ---------------------------------------------------------------------------
# 边类型感知的图卷积
# ---------------------------------------------------------------------------
class EdgeGNNLayer(MessagePassing):
    def __init__(self, d_model: int, num_edge_types: int, dropout: float):
        super().__init__(aggr="mean")
        self.msg = nn.Linear(d_model, d_model)
        self.edge_emb = nn.Embedding(num_edge_types, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, h, edge_index, edge_type):
        m = self.propagate(edge_index, h=h, edge_type=edge_type)
        h = self.norm1(h + self.drop(m))
        h = self.norm2(h + self.drop(self.ff(h)))
        return h

    def message(self, h_j, edge_type):
        return self.msg(h_j) + self.edge_emb(edge_type)


# ---------------------------------------------------------------------------
# 主模型
# ---------------------------------------------------------------------------
class GridDecisionModel(nn.Module):
    def __init__(
        self,
        word_vocab_size: int,
        num_types: int,
        num_states: int,
        num_ops: int,
        num_edge_types: int,
        num_verbs: int,
        d_model: int = 64,
        heads: int = 4,
        gnn_layers: int = 2,
        cmd_layers: int = 1,
        max_cmd_len: int = 33,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_cmd_len = max_cmd_len
        self.pad_id = 0

        # 指令和节点文本共用同一张词向量表，便于“pink bookcase”直接对上节点
        self.word_emb = nn.Embedding(word_vocab_size, d_model, padding_idx=0)
        self.node_encoder = NodeEncoder(
            num_types, num_states, num_ops, d_model, dropout
        )
        self.gnn = nn.ModuleList(
            [EdgeGNNLayer(d_model, num_edge_types, dropout) for _ in range(gnn_layers)]
        )

        self.cmd_pos = nn.Embedding(max_cmd_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=2 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.cmd_encoder = nn.TransformerEncoder(
            enc_layer, num_layers=cmd_layers, enable_nested_tensor=False
        )
        self.cross_att = nn.MultiheadAttention(
            d_model, heads, dropout=dropout, batch_first=True
        )

        self.verb_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_verbs),
        )
        self.pointer_q = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Tanh(),
            nn.Linear(d_model, d_model),
        )
        # 词面匹配先验的门控：动词为 finish 时可学到关掉它
        self.match_gate = nn.Linear(d_model, 1)
        self.match_exact_gate = nn.Linear(d_model, 1)
        self.pointer_scale = nn.Parameter(torch.tensor(1.0))
        self.drop = nn.Dropout(dropout)

    def forward(self, batch):
        # 1. 节点编码 + 状态图消息传递
        node_h = self.node_encoder(batch, self.word_emb)
        for layer in self.gnn:
            node_h = layer(node_h, batch.edge_index, batch.edge_type)

        node_dense, node_mask = to_dense_batch(node_h, batch.batch)  # [B,N,d], [B,N]

        # 2. 指令编码
        # PyG 会把 [L] 的图级属性拼成 [B*L]，这里显式还原成 [B, L]
        cmd_ids = batch.cmd_ids.view(batch.num_graphs, -1)         # [B,L]
        cmd_mask = cmd_ids != self.pad_id                          # [B,L]
        pos = torch.arange(cmd_ids.size(1), device=cmd_ids.device)
        cmd = self.word_emb(cmd_ids) + self.cmd_pos(pos).unsqueeze(0)
        cmd = self.drop(cmd)
        cmd = self.cmd_encoder(cmd, src_key_padding_mask=~cmd_mask)

        # 3. 指令 token 对节点做交叉注意力
        attn, _ = self.cross_att(
            cmd, node_dense, node_dense, key_padding_mask=~node_mask
        )
        attn = attn * cmd_mask.unsqueeze(-1).float()
        denom = cmd_mask.sum(dim=1, keepdim=True).clamp(min=1).float()
        ctx = attn.sum(dim=1) / denom                              # [B,d]

        # 4. 动词分类
        verb_logits = self.verb_head(ctx)                          # [B,V]

        # 5. 目标节点 pointer：候选节点打分
        q = self.pointer_q(ctx)                                    # [B,d]
        scores = torch.einsum("bd,bnd->bn", q, node_dense)
        scores = scores * self.pointer_scale / math.sqrt(self.d_model)
        match_dense, _ = to_dense_batch(batch.node_match, batch.batch)  # [B,N,1]
        match_dense = match_dense.squeeze(-1)
        exact_dense, _ = to_dense_batch(batch.node_match_exact, batch.batch)
        exact_dense = exact_dense.squeeze(-1)
        gate = torch.sigmoid(self.match_gate(ctx))                      # [B,1]
        exact_gate = torch.sigmoid(self.match_exact_gate(ctx))          # [B,1]
        # near/held 已作为节点特征进入 GNN；这里只在指针上保留词面匹配先验
        scores = scores + gate * match_dense + exact_gate * exact_dense
        cand_dense, _ = to_dense_batch(batch.node_candidate.float(), batch.batch)
        scores = scores.masked_fill(cand_dense < 0.5, -1e9)
        scores = scores.masked_fill(~node_mask, -1e9)
        return verb_logits, scores


# ---------------------------------------------------------------------------
# 训练 / 评估工具
# ---------------------------------------------------------------------------
def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def class_weights_for_train(dataset: GridStepDataset, indices, num_verbs: int, device):
    counts = torch.zeros(num_verbs, dtype=torch.float)
    for i in indices:
        counts[int(dataset.samples[i]["verb"].item())] += 1
    weights = counts.sum() / (counts.clamp(min=1) * num_verbs)
    weights = weights.clamp(max=5.0)
    return weights.to(device), counts


def macro_f1(preds, targets, num_classes: int) -> float:
    f1s = []
    for c in range(num_classes):
        tp = sum(1 for p, t in zip(preds, targets) if p == c and t == c)
        fp = sum(1 for p, t in zip(preds, targets) if p == c and t != c)
        fn = sum(1 for p, t in zip(preds, targets) if p != c and t == c)
        if tp == 0 and (fp > 0 or fn > 0):
            f1s.append(0.0)
        elif tp + fp + fn == 0:
            continue
        else:
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1s.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return sum(f1s) / max(1, len(f1s))


@torch.no_grad()
def evaluate(model, loader, device, dataset: GridStepDataset, num_verbs: int,
             criterion_verb, criterion_obj):
    model.eval()
    total = 0
    loss_sum = verb_loss_sum = obj_loss_sum = 0.0
    verb_correct = obj_correct = obj_semantic_correct = joint_correct = 0
    pred_verbs, true_verbs = [], []
    per_verb = defaultdict(lambda: Counter())
    per_task = defaultdict(lambda: Counter())
    predictions = []

    for batch in loader:
        batch = batch.to(device)
        verb_logits, scores = model(batch)
        vloss = criterion_verb(verb_logits, batch.verb)
        oloss = criterion_obj(scores, batch.node_target)
        loss_sum += float(vloss + oloss)
        verb_loss_sum += float(vloss)
        obj_loss_sum += float(oloss)
        vpred = verb_logits.argmax(dim=1)
        opred = scores.argmax(dim=1)
        total += batch.verb.numel()
        verb_correct += int((vpred == batch.verb).sum())
        obj_correct += int((opred == batch.node_target).sum())
        joint_correct += int(((vpred == batch.verb) & (opred == batch.node_target)).sum())

        for j in range(batch.verb.numel()):
            sidx = int(batch.sample_idx[j].item())
            s = dataset.samples[sidx]
            v_ok = int(vpred[j].item() == int(batch.verb[j].item()))
            o_ok = int(opred[j].item() == int(batch.node_target[j].item()))

            # 语义准确率：预测节点和真值节点的 (label,color) 是否一致
            pl = int(s["node_label_ids"][int(opred[j].item())].item())
            pc = int(s["node_color_ids"][int(opred[j].item())].item())
            tl = int(s["target_label_id"].item())
            tc = int(s["target_color_id"].item())
            sem_ok = int((pl == tl) and (pc == tc))
            obj_semantic_correct += sem_ok

            pred_verbs.append(vpred[j].item())
            true_verbs.append(batch.verb[j].item())
            per_verb[s["meta"]["verb"]]["n"] += 1
            per_verb[s["meta"]["verb"]]["verb_ok"] += v_ok
            per_verb[s["meta"]["verb"]]["obj_ok"] += o_ok
            per_verb[s["meta"]["verb"]]["joint_ok"] += int(v_ok and o_ok)
            per_task[s["meta"]["task_type"]]["n"] += 1
            per_task[s["meta"]["task_type"]]["verb_ok"] += v_ok
            per_task[s["meta"]["task_type"]]["obj_ok"] += o_ok
            per_task[s["meta"]["task_type"]]["joint_ok"] += int(v_ok and o_ok)

            predictions.append({
                "scene": s["meta"]["scene"],
                "instr_id": s["meta"]["instr_id"],
                "step": s["meta"]["step"],
                "task_type": s["meta"]["task_type"],
                "high": s["meta"]["high"],
                "low_action": s["meta"]["low_action"],
                "true_verb": dataset.id2verb[int(batch.verb[j].item())],
                "pred_verb": dataset.id2verb[int(vpred[j].item())],
                "true_target": {
                    "id": int(s["meta"]["target_id"]),
                    "label": s["meta"]["target_label"],
                    "color": s["meta"]["target_color"],
                    "type": s["meta"]["target_type"],
                },
                "pred_target": {
                    "id": int(s["node_ids"][int(opred[j].item())].item()),
                    "label": dataset.id2label.get(pl, ""),
                    "color": dataset.id2color.get(pc, ""),
                },
                "verb_correct": bool(v_ok),
                "obj_correct": bool(o_ok),
                "joint_correct": bool(v_ok and o_ok),
            })

    metrics = {
        "n": total,
        "loss": loss_sum / max(1, len(loader)),
        "verb_loss": verb_loss_sum / max(1, len(loader)),
        "obj_loss": obj_loss_sum / max(1, len(loader)),
        "verb_acc": verb_correct / max(1, total),
        "obj_acc": obj_correct / max(1, total),
        "obj_semantic_acc": obj_semantic_correct / max(1, total),
        "joint_acc": joint_correct / max(1, total),
        "verb_macro_f1": macro_f1(pred_verbs, true_verbs, num_verbs),
        "per_verb": {k: {kk: (vv / max(1, v["n"])) if kk != "n" else vv
                         for kk, vv in v.items()} for k, v in per_verb.items()},
        "per_task": {k: {kk: (vv / max(1, v["n"])) if kk != "n" else vv
                         for kk, vv in v.items()} for k, v in per_task.items()},
    }
    return metrics, predictions


def train_one_epoch(model, loader, device, optimizer, criterion_verb, criterion_obj):
    model.train()
    total = 0
    loss_sum = verb_loss_sum = obj_loss_sum = 0.0
    correct_verb = correct_obj = correct_joint = 0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        verb_logits, scores = model(batch)
        vloss = criterion_verb(verb_logits, batch.verb)
        oloss = criterion_obj(scores, batch.node_target)
        loss = vloss + oloss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total += batch.verb.numel()
        loss_sum += loss.detach().item()
        verb_loss_sum += vloss.detach().item()
        obj_loss_sum += oloss.detach().item()
        vpred = verb_logits.argmax(dim=1)
        opred = scores.argmax(dim=1)
        correct_verb += int((vpred == batch.verb).sum())
        correct_obj += int((opred == batch.node_target).sum())
        correct_joint += int(((vpred == batch.verb) & (opred == batch.node_target)).sum())

    return {
        "loss": loss_sum / max(1, len(loader)),
        "verb_loss": verb_loss_sum / max(1, len(loader)),
        "obj_loss": obj_loss_sum / max(1, len(loader)),
        "verb_acc": correct_verb / max(1, total),
        "obj_acc": correct_obj / max(1, total),
        "joint_acc": correct_joint / max(1, total),
    }


def format_metrics(tag: str, m: dict) -> str:
    return (f"{tag:<5} loss={m['loss']:.4f} (v={m['verb_loss']:.4f}, o={m['obj_loss']:.4f}) "
            f"verb={m['verb_acc']*100:5.1f}% obj={m['obj_acc']*100:5.1f}% "
            f"joint={m['joint_acc']*100:5.1f}%")


def print_breakdown(title: str, table: dict, min_n: int = 1):
    print(f"\n{title}")
    rows = sorted(table.items(), key=lambda kv: (-kv[1].get("n", 0), kv[0]))
    print(f"  {'name':<40} {'n':>5} {'verb':>7} {'obj':>7} {'joint':>7}")
    for name, m in rows:
        if m.get("n", 0) < min_n:
            continue
        print(f"  {name:<40} {m['n']:>5} {m['verb_ok']*100:6.1f}% "
              f"{m['obj_ok']*100:6.1f}% {m['joint_ok']*100:6.1f}%")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def build_model_from_vocabs(vocabs, args, device):
    return GridDecisionModel(
        word_vocab_size=len(vocabs["word_vocab"]),
        num_types=len(vocabs["type_vocab"]),
        num_states=len(vocabs["state_vocab"]),
        num_ops=len(vocabs["op_vocab"]),
        num_edge_types=len(vocabs["edge_vocab"]),
        num_verbs=len(vocabs["verb_vocab"]),
        d_model=args["d_model"],
        heads=args["heads"],
        gnn_layers=args["gnn_layers"],
        cmd_layers=args["cmd_layers"],
        max_cmd_len=int(vocabs["max_cmd_len"]),
        dropout=args["dropout"],
    ).to(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=r"*\grid_processed.pt")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--gnn-layers", type=int, default=2)
    parser.add_argument("--cmd-layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--out-dir", default=r"*\grid_runs")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    args = parser.parse_args()

    set_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print("=" * 78)
    print("GRID 逐步决策模型训练")
    print("=" * 78)
    print(f"设备: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print(f"数据: {args.data}")

    dataset = GridStepDataset(args.data)
    print(f"  train: {dataset.describe(dataset.splits['train'])}")
    print(f"  val:   {dataset.describe(dataset.splits['val'])}")
    print(f"  test:  {dataset.describe(dataset.splits['test'])}")

    os.makedirs(args.out_dir, exist_ok=True)

    if args.eval_only:
        if not args.checkpoint:
            raise ValueError("--eval-only 需要 --checkpoint")
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        saved_args = ckpt.get("args", {})
        model = build_model_from_vocabs(dataset.vocabs, saved_args, device)
        model.load_state_dict(ckpt["model_state"])
        criterion_verb = nn.CrossEntropyLoss()
        criterion_obj = nn.CrossEntropyLoss()
        loader = PyGDataLoader(
            Subset(dataset, dataset.splits[args.split]),
            batch_size=args.batch_size, shuffle=False, num_workers=0
        )
        metrics, preds = evaluate(
            model, loader, device, dataset, len(dataset.verb_vocab),
            criterion_verb, criterion_obj
        )
        print("\n" + format_metrics(args.split, metrics))
        print_breakdown("按动词", metrics["per_verb"])
        print_breakdown("按任务类型", metrics["per_task"])
        return

    train_loader = PyGDataLoader(
        Subset(dataset, dataset.splits["train"]),
        batch_size=args.batch_size, shuffle=True, num_workers=0
    )
    val_loader = PyGDataLoader(
        Subset(dataset, dataset.splits["val"]),
        batch_size=args.batch_size, shuffle=False, num_workers=0
    )
    test_loader = PyGDataLoader(
        Subset(dataset, dataset.splits["test"]),
        batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    model = build_model_from_vocabs(dataset.vocabs, vars(args), device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {n_params:,}")

    weights, counts = class_weights_for_train(
        dataset, dataset.splits["train"], len(dataset.verb_vocab), device
    )
    print(f"动词训练集计数: {dict(zip(dataset.id2verb.values(), counts.tolist()))}")
    print(f"动词类别权重: {dict(zip(dataset.id2verb.values(), [round(x, 3) for x in weights.tolist()]))}")

    criterion_verb = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    criterion_obj = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs)
    )

    best_val_joint = -1.0
    best_epoch = -1
    bad_epochs = 0
    history = []
    best_path = os.path.join(args.out_dir, "best_grid_model.pt")

    print("\n开始训练 ...")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr = train_one_epoch(
            model, train_loader, device, optimizer, criterion_verb, criterion_obj
        )
        va, _ = evaluate(
            model, val_loader, device, dataset, len(dataset.verb_vocab),
            criterion_verb, criterion_obj
        )
        scheduler.step()
        history.append({"epoch": epoch, "train": tr, "val": va,
                        "lr": optimizer.param_groups[0]["lr"]})
        print(f"Epoch {epoch:03d} | {format_metrics('train', tr)} | "
              f"{format_metrics('val', va)} | {time.time()-t0:.1f}s")

        if va["joint_acc"] > best_val_joint + 1e-6:
            best_val_joint = va["joint_acc"]
            best_epoch = epoch
            bad_epochs = 0
            torch.save({
                "model_state": model.state_dict(),
                "args": vars(args),
                "vocabs": dataset.vocabs,
                "epoch": epoch,
                "val_metrics": va,
            }, best_path)
            print(f"  保存最佳模型 -> {best_path} (val joint={best_val_joint*100:.2f}%)")
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"  验证集 {args.patience} 个 epoch 未提升，提前停止")
                break

    print(f"\n最佳 epoch: {best_epoch}, val joint={best_val_joint*100:.2f}%")
    ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"])

    test_metrics, predictions = evaluate(
        model, test_loader, device, dataset, len(dataset.verb_vocab),
        criterion_verb, criterion_obj
    )
    print("\n" + "=" * 78)
    print("测试集结果（最佳验证模型）")
    print("=" * 78)
    print(format_metrics("test", test_metrics))
    print_breakdown("按动词", test_metrics["per_verb"])
    print_breakdown("按任务类型", test_metrics["per_task"])

    with open(os.path.join(args.out_dir, "test_predictions.json"), "w", encoding="utf-8") as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out_dir, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, ensure_ascii=False, indent=2)

    print(f"\n预测样例（前 8 条）:")
    for p in predictions[:8]:
        ok = "[OK]" if p["joint_correct"] else "[X] "
        print(f"  {ok} [{p['scene']}#{p['instr_id']}.{p['step']}] "
              f"true={p['true_verb']}->{p['true_target']['color']} {p['true_target']['label']} | "
              f"pred={p['pred_verb']}->{p['pred_target']['color']} {p['pred_target']['label']}")
    print(f"\n结果目录: {args.out_dir}")


if __name__ == "__main__":
    main()
```
努力学习DSH给的代码中……

模型解析：

NodeEncoder：

把图上每个"物体节点"的多种异构特征（文本、类型、状态、操作、匹配先验）融合成一个统一的 d_model 维向量，作为GNN中的初始节点

使用奇妙的词面+短语先验：根据自己的匹配度，让匹配信息经 GNN 扩散给邻居，相当于通过强特征物体大致定位目标物体

EdgeGNNLayer：

边类型感知的图卷积，每个节点接收邻居消息，消息 = 邻居表示线性变换 + 边类型嵌入，不会有特征稀释


GridDecisionModel（主模型）：

gnn堆叠，节点的表示能融合距离≤n层的邻居信息

指针机制：模型不局限于从固定词表里选一个类别，而是直接"指向"输入序列中的某个位置/元素作为输出，因而输出空间是动态、随输入变化的