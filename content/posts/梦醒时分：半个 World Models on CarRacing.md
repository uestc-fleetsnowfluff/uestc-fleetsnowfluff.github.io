---
title: "梦醒时分：半个 World Models on CarRacing"
date: 2026-12-04T11:49:00+08:00
draft: false
author: "uestc-fleetsnowfluff"
tags: ["大一学习笔记","论文","复现","强化学习","世界模型"]
categories: ["ML"]
math: true
---

引入：在完成极简 DQN 后，我接触到了样本效率更高的世界模型。我觉得世界模型更适合我理想中的具身智能，因此阅读了论文《World Models (Ha & Schmidhuber, 2018)》

## 论文解读
这篇论文并几乎没有对世界模型做综述，而是一直在说 V–M–C 结构的世界模型。幸好概念框架与 DQN 互通。

- 核心主张：智能体不必直接在复杂、昂贵的真实环境中从头学习，而是可以先在“脑内”构建一个关于世界的压缩模型，并在这个内部模型生成的“梦境”中高效地学习技能。
-  V–M–C ：视觉-记忆-控制器，视觉和记忆模块组成复杂的世界模型，控制器体量极小，是一个极简的线性层。
- 温度调节：温度 τ 与梦境的随机性和不确定性成正比，可以防止控制器恶意利用预测误差钻空子，同时提升梦境中训练的难度
- 进化策略ES：绕开求导，是一种只利用函数值 $f(x)$ 而不依赖梯度或导数信息来寻找极值的方法。该方法的核心思路：模拟生物进化：维持一个“种群”，通过变异和重组产生后代，再按适应度选择优劣。
    - (1+1)-ES：最原始形式，1个父代产生1个高斯变异子代，优则留、劣则弃。

    - (μ+λ)-ES 与 (μ, λ)-ES：引入种群。前者从“父代+子代”中选优（可能早熟）；后者只从子代中选（要求 λ > μ），能接受暂时“变差”以跳出局部最优。

    - CMA-ES（协方差矩阵自适应ES）：现代标准方法。它不仅调整均值，还学习搜索分布的协方差矩阵，使变异方向自动适应问题的“地形”，在非平滑、多峰的黑箱问题上表现很强。

## 复现论文中用 CarRacing 测试的经典模型：
```python
import argparse
import cv2
import cma
import gymnasium as gym
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

#with h5py.File("data.h5", "r") as f:
    #print("keys:", list(f.keys()))
    #for k in f.keys():
        #print(k, f[k].shape, f[k].dtype)

# ==================== 设备 ====================
def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==================== 模型 ====================
class VAE(nn.Module):
    def __init__(self, latent_dim=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(128, 256, 4, 2, 1), nn.ReLU(),
            nn.Flatten(),
        )
        self.fc_mu = nn.Linear(256 * 4 * 4, latent_dim)
        self.fc_logvar = nn.Linear(256 * 4 * 4, latent_dim)
        self.fc_dec = nn.Linear(latent_dim, 256 * 4 * 4)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid(),
        )

    def forward(self, x):
        h = self.encoder(x)
        mu, logvar = self.fc_mu(h), self.fc_logvar(h)
        std = torch.exp(0.5 * logvar)
        z = mu + std * torch.randn_like(std)
        h_dec = self.fc_dec(z).view(-1, 256, 4, 4)
        recon = self.decoder(h_dec)
        return recon, mu, logvar, z

    @torch.no_grad()
    def encode(self, x):
        return self.fc_mu(self.encoder(x))


class MDNRNN(nn.Module):
    def __init__(self, latent_dim=32, action_dim=3, hidden_dim=256, num_gaussians=5):
        super().__init__()
        self.lstm = nn.LSTM(latent_dim + action_dim, hidden_dim, batch_first=True)
        self.fc_pi = nn.Linear(hidden_dim, num_gaussians)
        self.fc_mu = nn.Linear(hidden_dim, num_gaussians * latent_dim)
        self.fc_sigma = nn.Linear(hidden_dim, num_gaussians * latent_dim)
        self.num_gaussians, self.latent_dim = num_gaussians, latent_dim

    def forward(self, z_seq, a_seq, hidden=None):
        rnn_input = torch.cat([z_seq, a_seq], dim=-1)
        rnn_out, hidden = self.lstm(rnn_input, hidden)
        B, S, _ = rnn_out.shape
        pi = F.softmax(self.fc_pi(rnn_out), dim=-1)
        mu = self.fc_mu(rnn_out).view(B, S, self.num_gaussians, self.latent_dim)
        sigma = F.elu(self.fc_sigma(rnn_out).view(B, S, self.num_gaussians, self.latent_dim)) + 1.0
        return pi, mu, sigma, hidden


class Controller(nn.Module):
    def __init__(self, input_dim=288, output_dim=3):
        super().__init__()
        self.fc = nn.Linear(input_dim, output_dim)
    def forward(self, x):
        return self.fc(x)



def preprocess(obs):
    """(96,96,3) uint8 -> (1,3,64,64) float32 [0,1]"""
    obs = cv2.resize(obs, (64, 64), interpolation=cv2.INTER_AREA)
    obs = obs.astype(np.float32) / 255.0
    obs = np.transpose(obs, (2, 0, 1))
    return torch.from_numpy(obs).unsqueeze(0)


def set_params_from_flat(model, flat_params):
    w_size = model.fc.weight.numel()
    w = torch.tensor(flat_params[:w_size], dtype=torch.float32).view(model.fc.weight.shape)
    b = torch.tensor(flat_params[w_size:], dtype=torch.float32)
    model.fc.weight.data.copy_(w)
    model.fc.bias.data.copy_(b)


def make_env(render=False):
    return gym.make("CarRacing-v3", continuous=True,
                    render_mode="human" if render else "rgb_array")



def collect_data(num_episodes=500, max_steps=1000, save_path="data.h5"):
    env = make_env(render=False)
    with h5py.File(save_path, "w") as f:
        obs_dset = f.create_dataset("obs", shape=(0, 96, 96, 3), maxshape=(None, 96, 96, 3),
                                    dtype=np.uint8, chunks=(100, 96, 96, 3))
        #act_dset = f.create_dataset("actions", shape=(0, 3), maxshape=(None, 3),
                                    #dtype=np.float32, chunks=(1000, 3))
        rew_dset = f.create_dataset("rewards", shape=(0,), maxshape=(None,),
                                    dtype=np.float32, chunks=(10000,))
        #done_dset = f.create_dataset("dones", shape=(0,), maxshape=(None,),
                                     #dtype=bool, chunks=(10000,))
        
        for ep in tqdm(range(num_episodes)):
            reset_out = env.reset()
            obs = reset_out[0] if isinstance(reset_out, tuple) else reset_out
            action = np.zeros(3, dtype=np.float32)
            ep_obs, ep_act, ep_rew, ep_done = [], [], [], []
            for _ in range(max_steps):
                action = np.clip(action + np.random.normal(0, 0.3, 3),
                                 [-1, 0, 0], [1, 1, 1]).astype(np.float32)
                step_out = env.step(action)
                if len(step_out) == 5:
                    next_obs, reward, term, trunc, _ = step_out
                    done = term or trunc
                else:
                    next_obs, reward, done, _ = step_out
                ep_obs.append(obs); ep_act.append(action)
                ep_rew.append(reward); ep_done.append(done)
                obs = next_obs
                if done:
                    break

            n = len(ep_obs)
            cur = obs_dset.shape[0]
            obs_dset.resize((cur + n, 96, 96, 3)); act_dset.resize((cur + n, 3))
            rew_dset.resize((cur + n,));           done_dset.resize((cur + n,))
            obs_dset[cur:cur + n] = np.array(ep_obs, dtype=np.uint8)
            act_dset[cur:cur + n] = np.array(ep_act, dtype=np.float32)
            rew_dset[cur:cur + n] = np.array(ep_rew, dtype=np.float32)
            done_dset[cur:cur + n] = np.array(ep_done, dtype=bool)
    env.close()
    print(f"数据已保存: {save_path}")



def train_vae(device, data_path="data.h5", epochs=20, batch_size=64,
              lr=3e-3, chunk=512, save_path="vae.pt"):
    with h5py.File(data_path, "r") as f:
        n = f["obs"].shape[0]
    vae = VAE().to(device)
    opt = torch.optim.Adam(vae.parameters(), lr=lr)
    vae.train()
    for epoch in range(epochs):
        perm = np.random.permutation(n)
        total, cnt = 0.0, 0
        for start in range(0, n, chunk):
            idx = np.sort(perm[start:start + chunk])
            with h5py.File(data_path, "r") as f:
                raw = f["obs"][start:start + chunk]
            order = np.random.permutation(len(raw))
            obs = torch.stack([preprocess(o).squeeze(0) for o in raw]).to(device)
            for i in range(0, len(obs), batch_size):
                x = obs[i:i + batch_size]
                recon, mu, logvar, _ = vae(x)
                recon_loss = F.binary_cross_entropy(recon, x, reduction="sum") / x.size(0)
                kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
                loss = recon_loss + 0.5 * kl
                opt.zero_grad(); loss.backward(); opt.step()
                total += loss.item(); cnt += 1
        print(f"VAE epoch {epoch + 1}/{epochs}: loss={total / max(cnt, 1):.4f}")
    torch.save(vae.state_dict(), save_path)
    print(f"VAE 已保存: {save_path}")



def encode_all(device, data_path="data.h5", z_path="z_data.h5", chunk=2048):
    vae = VAE().to(device).eval()
    vae.load_state_dict(torch.load("vae.pt", map_location=device, weights_only=True))
    with h5py.File(data_path, "r") as f:
        n = f["obs"].shape[0]
        actions = np.asarray(f["actions"][:], dtype=np.float32)
        dones = f["dones"][:]
    with h5py.File(z_path, "w") as f:
        z_dset = f.create_dataset("z", shape=(n, 32), dtype=np.float32)
        for start in range(0, n, chunk):
            with h5py.File(data_path, "r") as f:
                raw = f["obs"][start:start + chunk]
            obs = torch.stack([preprocess(o).squeeze(0) for o in raw]).to(device)
            with torch.no_grad():
                z = vae.encode(obs).cpu().numpy()
            z_dset[start:start + len(z)] = z
        f.create_dataset("actions", data=actions)
        f.create_dataset("dones", data=dones)
    print(f"编码完成: {z_path}")


def train_rnn(device, z_path="z_data.h5", seq_len=32, epochs=10,
              batch_size=32, lr=1e-3, save_path="rnn.pt"):
    with h5py.File(z_path, "r") as f:
        zs = f["z"][:]
    with h5py.File("data.h5", "r") as f:
        actions = f["actions"][:]
        dones = f["dones"][:]

    # 按 episode 边界切序列，避免跨 episode 污染
    ends = list(np.where(dones)[0] + 1)
    if not ends or ends[-1] < len(zs):
        ends.append(len(zs))
    starts = [0] + ends[:-1]
    sequences = []
    for s, e in zip(starts, ends):
        for i in range(s, e - seq_len):
            sequences.append((zs[i:i + seq_len],
                              actions[i:i + seq_len],
                              zs[i + 1:i + seq_len + 1]))
    print(f"构造了 {len(sequences)} 条序列")

    rnn = MDNRNN().to(device)
    opt = torch.optim.Adam(rnn.parameters(), lr=lr)
    rnn.train()
    for epoch in range(epochs):
        np.random.shuffle(sequences)
        total, cnt = 0.0, 0
        for start in range(0, len(sequences), batch_size):
            batch = sequences[start:start + batch_size]
            z_seq = torch.tensor(np.stack([b[0] for b in batch]), dtype=torch.float32, device=device)
            a_seq = torch.tensor(np.stack([b[1] for b in batch]), dtype=torch.float32, device=device)
            z_next = torch.tensor(np.stack([b[2] for b in batch]), dtype=torch.float32, device=device)

            pi, mu, sigma, _ = rnn(z_seq, a_seq)
            z_exp = z_next.unsqueeze(2)
            log_prob = -0.5 * (((z_exp - mu) / sigma) ** 2
                               + 2 * torch.log(sigma) + np.log(2 * np.pi)).sum(-1)
            log_prob = torch.log(pi + 1e-8) + log_prob
            nll = -torch.logsumexp(log_prob, dim=-1).mean()

            opt.zero_grad(); nll.backward(); opt.step()
            total += nll.item(); cnt += 1
        print(f"RNN epoch {epoch + 1}/{epochs}: nll={total / max(cnt, 1):.4f}")
    torch.save(rnn.state_dict(), save_path)
    print(f"RNN 已保存: {save_path}")



def run_episode(controller, vae, rnn, env, device, max_steps=1000):
    reset_out = env.reset()
    obs = reset_out[0] if isinstance(reset_out, tuple) else reset_out
    hidden = None
    prev_z = None
    prev_action = np.zeros(3, dtype=np.float32)
    total_reward = 0.0

    for _ in range(max_steps):
        with torch.no_grad():
            z = vae.encode(preprocess(obs).to(device))
            if prev_z is not None:
                rnn_in = torch.cat([prev_z,
                                    torch.from_numpy(prev_action).unsqueeze(0).to(device)],
                                   dim=-1).unsqueeze(1)
                _, hidden = rnn.lstm(rnn_in, hidden)
            if hidden is None:
                hidden = (torch.zeros(1, 1, 256, device=device),
                          torch.zeros(1, 1, 256, device=device))
            h = hidden[0][-1]
            action = controller(torch.cat([z, h], dim=-1)).squeeze(0).cpu().numpy()

        action = np.clip(action, [-1, 0, 0], [1, 1, 1]).astype(np.float32)
        step_out = env.step(action)
        if len(step_out) == 5:
            obs, reward, term, trunc, _ = step_out
            done = term or trunc
        else:
            obs, reward, done, _ = step_out
        total_reward += reward
        prev_z = z; prev_action = action
        if done:
            break
    return total_reward


def train_controller(num_generations=100, save_prefix="controller"):
    # CMA-ES 和 batch=1 推理在 CPU 上更划算
    device = torch.device("cpu")
    vae = VAE().to(device).eval()
    vae.load_state_dict(torch.load("vae.pt", map_location=device, weights_only=True))
    rnn = MDNRNN().to(device).eval()
    rnn.load_state_dict(torch.load("rnn.pt", map_location=device, weights_only=True))
    controller = Controller().to(device)
    env = make_env(render=False)

    es = cma.CMAEvolutionStrategy(np.zeros(867), 0.3, {"popsize": 64, "seed": 0})
    for gen in range(num_generations):
        if es.stop():
            break
        solutions = es.ask()
        rewards = []
        for params in solutions:
            set_params_from_flat(controller, params)
            rewards.append(-run_episode(controller, vae, rnn, env, device))
        es.tell(solutions, rewards)
        print(f"Gen {gen + 1}: best reward = {-min(rewards):.2f}")
        if (gen + 1) % 10 == 0:
            torch.save(controller.state_dict(), f"{save_prefix}_{gen + 1}.pt")
    torch.save(controller.state_dict(), f"{save_prefix}_final.pt")
    env.close()
    print(f"控制器已保存: {save_prefix}_final.pt")



def play(device):
    vae = VAE().to(device).eval()
    vae.load_state_dict(torch.load("vae.pt", map_location=device, weights_only=True))
    rnn = MDNRNN().to(device).eval()
    rnn.load_state_dict(torch.load("rnn.pt", map_location=device, weights_only=True))
    controller = Controller().to(device).eval()
    controller.load_state_dict(torch.load("controller_final.pt", map_location=device, weights_only=True))
    env = make_env(render=True)
    reward = run_episode(controller, vae, rnn, env, device)
    print(f"Episode reward: {reward:.2f}")
    env.close()


# ==================== main ====================
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True,
                   choices=["collect", "vae", "rnn", "ctrl", "play", "all"])
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--vae-epochs", type=int, default=20)
    p.add_argument("--rnn-epochs", type=int, default=10)
    p.add_argument("--ctrl-gens", type=int, default=100)
    args = p.parse_args()

    device = get_device()
    print(f"使用设备: {device}")

    if args.stage == "collect":
        collect_data(args.episodes)
    elif args.stage == "vae":
        train_vae(device, epochs=args.vae_epochs)
    elif args.stage == "rnn":
        encode_all(device)
        train_rnn(device, epochs=args.rnn_epochs)
    elif args.stage == "ctrl":
        train_controller(args.ctrl_gens)
    elif args.stage == "play":
        play(device)
    elif args.stage == "all":
        collect_data(args.episodes)
        train_vae(device, epochs=args.vae_epochs)
        encode_all(device)
        train_rnn(device, epochs=args.rnn_epochs)
        train_controller(args.ctrl_gens)
        play(device)


if __name__ == "__main__":
    main()
```
### 悲！
Box2D 库年久失修，不支持python 3.14.0 和3.13.0，尝试 conda 安装转 pip 管理存在版本问题且无法更新，社区库的Box2D也无法提供预编译 wheel ，更改代码写法也无法绕过报错，rnn 参数无法训练。因此可视的复现结果只有vae_Loss:

- vae_loss 在 20 epoches 内下降到 5733.3823，虽高于原文的 4000 - 5000 ，但仍处于相同数量级。

## 代码解读
### 模型
#### VAE model
通过定义encode函数确保推理时的图无噪音

通过定义forward函数为训练时添加噪音
#### MDNRNN model
再次返回 mu，但与VAE的 mu 含义不同，此处的 mu 时预测出的未来一帧的 mu

#### Controller model
单线性层：
- 参数少，用 CMA-ES 优化速度更快
- 世界模型承担理解，策略只负责简单决策
- 避免过拟合 + 可解释

### 工具
#### preprocess
#### set_params_from_flat
把 CMA-ES 的一维向量变成 Controller 的二维权重向量和偏重一维向量
#### make_env
#### collect_data
- 累积随机游走：
    ```python
    action = np.clip(action + np.random.normal(0, 0.3, 3),[-1, 0, 0], [1, 1, 1])
    ```   
    动作会慢慢漂移，有惯性，比纯随机更连续，能开出一些有意义的轨迹

- 兼容 gymnasium 、旧 gym 的返回值差异（不光Box2D，这gymnasium也是个屎山）：
        分不同类类型的 step_out ，reset_out     
### 训练
#### train_vae
#### encode_all + train_rnn
#### run_episode + train_controller
- run_episode：被给定一套 controller 参数，在真实环境里跑一整局，返回总奖励。它是 train_controller 里 CMA-ES 评估每个候选解适应度的函数
- train_controller：冻结 VAE 、RNN，只训练 Controller
### 测试 
#### play

