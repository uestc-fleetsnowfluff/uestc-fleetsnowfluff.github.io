---
title: "DQN 极简实现"
date: 2026-12-02T21:50:05+08:00
draft: false
author: "uestc-fleetsnowfluff"
tags: ["大一学习笔记","复现","强化学习"]
categories: ["ML"]
math: true
---

## 第一版 DQN （用CartPole-v1测试）
CartPole-v1：
一根杆子立在小车上，小车只能向左推或向右推。目标是让杆子尽量不倒。

- 每活一步奖励 +1；

- 杆子倾斜超过约 12°，或小车跑出边界，回合结束
- s: 4 维连续向量：[小车位置, 小车速度, 杆角度, 杆角速度]
- a: 2 个离散动作：0 左推，1 右推
- r: 每步 +1，没有额外惩罚
### 代码如下
```python
import random
from collections import deque
import math
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

gamma = 0.99
lr = 1e-3
batch_size = 32
buffer_size = 10000
eps_start, eps_end, eps_decay = 1, 0.05, 500
target_update = 10
episodes = 300

class Qnet(nn.Module):
    def __init__(self, s_dim,a_dim):
        super().__init__()
        self.qnet = nn.Sequential(nn.Linear(s_dim, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, a_dim))
    def forward(self, x):
        return self.qnet(x)

class ReplayBuffer:
    def __init__(self, capacity):
        self.buf = deque(maxlen = capacity)
    def push(self, s, a, r, s2, d):
        self.buf.append((s, a, r, s2, d))
    def sample(self, batch_size):
        batch = random.sample(self.buf, batch_size)
        s, a, r, s2, d = zip(*batch)
        return(torch.as_tensor(np.array(s), dtype=torch.float32, device='cuda'),
            torch.as_tensor(a, dtype=torch.long, device='cuda').unsqueeze(1),
            torch.as_tensor(r, dtype=torch.float32, device='cuda').unsqueeze(1),
            torch.as_tensor(np.array(s2), dtype=torch.float32, device='cuda'),
            torch.as_tensor(d, dtype=torch.float32, device='cuda').unsqueeze(1),
            )
    def __len__(self):
        return len(self.buf)

env = gym.make("CartPole-v1")
s_dim = env.observation_space.shape[0]
a_dim = env.action_space.n
q_net = Qnet(s_dim, a_dim).to('cuda')
target_net = Qnet(s_dim,a_dim).to('cuda')
target_net.load_state_dict(q_net.state_dict())
target_net.eval()

optimizer = optim.Adam(q_net.parameters(),lr=lr)
buffer = ReplayBuffer(buffer_size)

def select_a(s, eps):
    if random.random() < eps:
        return env.action_space.sample()
    with torch.no_grad():
        x = torch.as_tensor(s, dtype=torch.float32, device='cuda').unsqueeze(0)
        return int(q_net(x).argmax(dim=1).item())

total_steps = 0
for episode in range(episodes):
    s, _ = env.reset()
    done = False
    ep_r = 0

    while not done:
        eps = eps_end + (eps_start - eps_end) * math.exp(-total_steps / eps_decay)
        a = select_a(s,eps)
        next_s, r, terminated, truncated, _ = env.step(a)
        done = terminated or truncated
        buffer.push(s, a, r, next_s, float(terminated))
        s = next_s
        ep_r += r
        total_steps += 1

        if len(buffer) >= batch_size:
            b_s, b_a, b_r, b_s2, b_d = buffer.sample(batch_size)
            q_sa = q_net(b_s).gather(1, b_a) 
            with torch.no_grad():
                q_next = target_net(b_s2).max(dim=1, keepdim=True)[0]
                target = r + gamma * q_next * (1 - b_d)
            loss = nn.functional.mse_loss(q_sa, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    if episode % target_update == 0:
        target_net.load_state_dict(q_net.state_dict())

    print(f"Episode {episode:3d} | return={ep_r:6.1f} | eps={eps:.3f} | buffer={len(buffer)}")

env.close()
```
### 该代码很简洁，拥有极简的如下结构：
- Q网络：输入状态，输出每个动作的 Q 值。

- 目标网络：计算 target = r + γ·max Q_target(s')，参数定期从 Q 网络复制。

- 经验回放：存 (s, a, r, s', done)，随机采样打破相关性。

- ε-greedy：前期多探索，后期多利用。

- 训练：损失：MSE(Q(s,a), target)，只对所选动作回传梯度。

### 提升方法：
- Double DQN：用 q_net 选动作、target_net 估值，缓解过估计

- Huber 损失：nn.functional.smooth_l1_loss

- 软更新：θ⁻ ← τθ + (1-τ)θ⁻

- truncated 的正确处理：d = float(terminated) 且对 truncated 做 bootstrap

- 状态归一化 / 帧堆叠：用于图像或高维状态

### 运行复盘
#### Return（reward）：
- Episode 1 ~168呈上升趋势
- Episode 169 ~ 194 一直是 500 ，
- Episode 195 ~ 219 0-500震荡，呈下降趋势且出现 return=  11.0 的谷值
- Episode 220 ~ 299 呈上升趋势，最终维持在 300 ~ 500 之间

#### 原因分析：

推测是某次更新后 Q 值异常，导致策略崩溃，异常策略又产生坏数据，坏数据继续喂给网络，形成负反馈。

- Q 值过估计累积
    ```python
    q_next = target_net(b_s2).max(dim=1, keepdim=True)[0]
    target = r + gamma * q_next * (1 - d)
    ```
   max 系统性地高估下一状态价值,误差通过 bootstrap 累积,argmax 选出的动作逐渐偏离真正最优，策略崩溃。

   可使用 Double DQN 修复：
   
   Double DQN：
   - 标准 DQN 用同一个网络 target_net 既选动作又估价值，选和估耦合，max 挑到的就是被这个网络自己高估的动作。
   
        数学依据：对一组带噪声的估计取 max，结果的期望大于真实最大值的期望。Jensen 不等式：$$
        \mathbb{E}\left[\max_{a'} Q(s',a')\right]\ge \max_{a'}\mathbb{E}\left[Q(s',a')\right]$$
    - 选动作的网络和估价值的网络不是同一个，两个网络的噪声不相关（它们是不同参数、不同更新节奏），一个网络的高估会被另一个网络的“独立意见“压下去

    ```python
    with torch.no_grad():
        next_actions = q_net(b_s2).argmax(dim=1, keepdim=True)      # 当前网络选
        q_next = target_net(b_s2).gather(1, next_actions)           # 目标网络估
        target = r + gamma * q_next * (1 - b_d)
    ```
    结果：整体趋势未改变，且训练效果更差

    调整超参后趋势依旧相同

- 目标网络硬更新问题
    ```python
    if episode % target_update == 0:
        target_net.load_state_dict(q_net.state_dict())
    ```
    每 10 个 episode 整体复制一次，目标突变。若复制时q_net刚好异常，则接下来 10 个 episode 都在追一个异常目标。

    可用 繁硬更新 / 软更新 修复，此处选择软更新（目标平滑跟随）：
    ```python
    TAU = 0.005
    for tp, qp in zip(target_net.parameters(), q_net.parameters()):
        tp.data.copy_(TAU * qp.data + (1 - TAU) * tp.data)
    #软更新放在 optimizer.step() 之后
    ```
    结果：Episode 263 之前表现接近但优于第一版代码，Episode 263 之后几乎稳定在 500 ，偶尔波动也能在两个 Episode 内重回 500

- 学习率偏大

    在 Q 值过估计累积测试中已通过调参验证，排除

- 主要原因锁定：硬更新导致偶然异常的q_net成为目标，影响策略

## 改良后的 DQN
```python
import random
from collections import deque
import math
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

gamma = 0.99
lr = 3e-4
batch_size = 64
buffer_size = 40000
eps_start, eps_end, eps_decay = 1, 0.01, 500
target_update = 10
episodes = 1000

class Qnet(nn.Module):
    def __init__(self, s_dim,a_dim):
        super().__init__()
        self.qnet = nn.Sequential(nn.Linear(s_dim, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, a_dim))
    def forward(self, x):
        return self.qnet(x)

class ReplayBuffer:
    def __init__(self, capacity):
        self.buf = deque(maxlen = capacity)
    def push(self, s, a, r, s2, d):
        self.buf.append((s, a, r, s2, d))
    def sample(self, batch_size):
        batch = random.sample(self.buf, batch_size)
        s, a, r, s2, d = zip(*batch)
        return(torch.as_tensor(np.array(s), dtype=torch.float32, device='cuda'),
            torch.as_tensor(a, dtype=torch.long, device='cuda').unsqueeze(1),
            torch.as_tensor(r, dtype=torch.float32, device='cuda').unsqueeze(1),
            torch.as_tensor(np.array(s2), dtype=torch.float32, device='cuda'),
            torch.as_tensor(d, dtype=torch.float32, device='cuda').unsqueeze(1),
            )
    def __len__(self):
        return len(self.buf)

env = gym.make("CartPole-v1")
s_dim = env.observation_space.shape[0]
a_dim = env.action_space.n
q_net = Qnet(s_dim, a_dim).to('cuda')
target_net = Qnet(s_dim,a_dim).to('cuda')
target_net.load_state_dict(q_net.state_dict())
target_net.eval()

optimizer = optim.Adam(q_net.parameters(),lr=lr)
buffer = ReplayBuffer(buffer_size)

def select_a(s, eps):
    if random.random() < eps:
        return env.action_space.sample()
    with torch.no_grad():
        x = torch.as_tensor(s, dtype=torch.float32, device='cuda').unsqueeze(0)
        return int(q_net(x).argmax(dim=1).item())

total_steps = 0
for episode in range(episodes):
    s, _ = env.reset()
    done = False
    ep_r = 0
    q_mean = float('nan')
    last_loss = float('nan')

    while not done:
        eps = eps_end + (eps_start - eps_end) * math.exp(-total_steps / eps_decay)
        a = select_a(s,eps)
        next_s, r, terminated, truncated, _ = env.step(a)
        done = terminated or truncated
        buffer.push(s, a, r, next_s, float(terminated))
        s = next_s
        ep_r += r
        total_steps += 1

        if len(buffer) >= batch_size:
            b_s, b_a, b_r, b_s2, b_d = buffer.sample(batch_size)
            q_sa = q_net(b_s).gather(1, b_a) 
            
            #with torch.no_grad():
                #q_next = target_net(b_s2).max(dim=1, keepdim=True)[0]
                #target = b_r + gamma * q_next * (1 - b_d)
            with torch.no_grad():
                next_actions = q_net(b_s2).argmax(dim=1, keepdim=True)      # 当前网络选
                q_next = target_net(b_s2).gather(1, next_actions)           # 目标网络估
                target = b_r + gamma * q_next * (1 - b_d)
            
            #loss = nn.functional.mse_loss(q_sa, target)
            loss = nn.functional.smooth_l1_loss(q_sa, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            q_mean = q_sa.mean().item()
            last_loss = loss.item()

            TAU = 0.005
            for tp, qp in zip(target_net.parameters(), q_net.parameters()):
                tp.data.copy_(TAU * qp.data + (1 - TAU) * tp.data)
    if episode % 10 == 0:
        print(f"Q mean={q_mean:.3f} | loss={last_loss:.4f}")
    
    #if episode % target_update == 0:
        #target_net.load_state_dict(q_net.state_dict())

    print(f"Episode {episode:3d} | return={ep_r:6.1f} | eps={eps:.3f} | buffer={len(buffer)}")

env.close()
```
值得一提的是，新模型在 Episode 867 出现了**策略塌缩**（loss 小但 return 低）

原因：loss 小并不代表策略好，只代表网络在拟合它自己的 bootstrap 目标。而目标本身可以一起塌缩。换言之，**网络在拟合一个“错得自洽”的世界模型**
- buffer 被坏经验填满，好数据被挤掉
- 软更新 + 小学习率，让网络失去了恢复能力
- 策略塌缩导致动作分布偏斜

## 与 2015 年 Nature 版 DQN 在核心算法上的对比

- 经验回放池较小
- 目标网络更新频率较高
- 缺少奖励裁剪（多游戏时重要，因此先忽略）
- 缺少**动作重复（跳帧）+ 帧堆叠**：每选定一个动作，在环境中重复执行4次

跳帧作用：
- 减少计算量：不用每帧都做一次决策；
- 让动作持续更久：Atari 里单帧决策太频繁，动作效果被稀释；
- 奖励累积：k 步奖励加一起，信号更强。


添加跳帧机制：
```python
import random
from collections import deque
import math
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

gamma = 0.99
lr = 3e-4
batch_size = 64
buffer_size = 40000
eps_start, eps_end, eps_decay = 1, 0.01, 500
target_update = 10
episodes = 1000
frame_skip = 4

class Qnet(nn.Module):
    def __init__(self, s_dim,a_dim):
        super().__init__()
        self.qnet = nn.Sequential(nn.Linear(s_dim, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, a_dim))
    def forward(self, x):
        return self.qnet(x)

class ReplayBuffer:
    def __init__(self, capacity):
        self.buf = deque(maxlen = capacity)
    def push(self, s, a, r, s2, d):
        self.buf.append((s, a, r, s2, d))
    def sample(self, batch_size):
        batch = random.sample(self.buf, batch_size)
        s, a, r, s2, d = zip(*batch)
        return(torch.as_tensor(np.array(s), dtype=torch.float32, device='cuda'),
            torch.as_tensor(a, dtype=torch.long, device='cuda').unsqueeze(1),
            torch.as_tensor(r, dtype=torch.float32, device='cuda').unsqueeze(1),
            torch.as_tensor(np.array(s2), dtype=torch.float32, device='cuda'),
            torch.as_tensor(d, dtype=torch.float32, device='cuda').unsqueeze(1),
            )
    def __len__(self):
        return len(self.buf)

env = gym.make("CartPole-v1")
s_dim = env.observation_space.shape[0]
a_dim = env.action_space.n
q_net = Qnet(s_dim, a_dim).to('cuda')
target_net = Qnet(s_dim,a_dim).to('cuda')
target_net.load_state_dict(q_net.state_dict())
target_net.eval()

optimizer = optim.Adam(q_net.parameters(),lr=lr)
buffer = ReplayBuffer(buffer_size)

def select_a(s, eps):
    if random.random() < eps:
        return env.action_space.sample()
    with torch.no_grad():
        x = torch.as_tensor(s, dtype=torch.float32, device='cuda').unsqueeze(0)
        return int(q_net(x).argmax(dim=1).item())

total_steps = 0
for episode in range(episodes):
    s, _ = env.reset()
    done = False
    ep_r = 0
    q_mean = float('nan')
    last_loss = float('nan')

    while not done:
        eps = eps_end + (eps_start - eps_end) * math.exp(-total_steps / eps_decay)
        a = select_a(s,eps)
        total_r = 0
        for _ in range(frame_skip):
            next_s, r, terminated, truncated, _ = env.step(a)
            total_r += r 
            done = terminated or truncated
            if done:
                break
        buffer.push(s, a, total_r, next_s, float(terminated))
        s = next_s
        ep_r += total_r
        total_steps += 1

        if len(buffer) >= batch_size:
            b_s, b_a, b_r, b_s2, b_d = buffer.sample(batch_size)
            q_sa = q_net(b_s).gather(1, b_a) 
            
            #with torch.no_grad():
                #q_next = target_net(b_s2).max(dim=1, keepdim=True)[0]
                #target = b_r + gamma * q_next * (1 - b_d)
            with torch.no_grad():
                next_actions = q_net(b_s2).argmax(dim=1, keepdim=True)
                q_next = target_net(b_s2).gather(1, next_actions)           
                target = b_r + gamma * q_next * (1 - b_d)
            
            #loss = nn.functional.mse_loss(q_sa, target)
            loss = nn.functional.smooth_l1_loss(q_sa, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            q_mean = q_sa.mean().item()
            last_loss = loss.item()

            TAU = 0.005
            for tp, qp in zip(target_net.parameters(), q_net.parameters()):
                tp.data.copy_(TAU * qp.data + (1 - TAU) * tp.data)
    if episode % 10 == 0:
        print(f"Q mean={q_mean:.3f} | loss={last_loss:.4f}")
    
    #if episode % target_update == 0:
        #target_net.load_state_dict(q_net.state_dict())

    print(f"Episode {episode:3d} | return={ep_r:6.1f} | eps={eps:.3f} | buffer={len(buffer)}")

env.close()
```
说实话，跳帧对CartPole除了算的更快之外没作用