---
title: "从 Dreamer 到 TD-MPC2：解码器无关世界模型与 MPPI 在线规划"
date: 2026-12-10T14:41:05+08:00
draft: false
author: "uestc-fleetsnowfluff"
tags: ["大一学习笔记","论文","强化学习","世界模型"]
categories: ["ML"]
math: true
---

引入：看 Dreamer 系列模型看的有点晕，看一下另一种基线模型 TD-MPC2 ：《Learning Latent Dynamics for Planning from Pixels》

## TD-MPC2 or Dreamer
先来看一下两者的对比：
|组件|Dreamer|TD-MPC2|
|-|-|-|
|编码器 |有	|有|
|潜动力学 |	RSSM（随机+确定性）|	确定性 MLP + SimNorm
解码器/重建	|有	|无
奖励头|	有	|有
Critic / Q	|有	|有
Actor|	有	|无
部署决策	|Actor 前向	|MPPI 在线规划
想象轨迹动作来源	|Actor 采样	|MPPI 候选序列

决策方式：
- Dreamer ：Actor 一次前向计算后直接选动作，类似利用在梦境训练中培养的直觉或本能
- TD-MPC2 ：在线推理，现场规划

综上，TD-MPC2 可以粗略理解为一个去掉 Actor 和解码器的 Dreamer 模型，利用 MPPI 在线规划（类似梦境），以换取更高的样本效率，处理更高精度、灵活的环境/目标，同时，需要以计算开销和推理速度为代价。
但是输出频率的限制由 GPU 并行和性能发展部分解除。我认为，未来 TD-MPC2 这样的模型会成为日常具身的主流。

## TD-MPC2 模型解析
### 模型预测控制（MPC）
MPC 是 TD-MPC2 的基础框架，用一段有限时长的动作序列 $a_{t:t+H}$,使时域 $H$ 内的回报最大（或代价最小）:$$\pi(s_{t})=\arg\max_{a_{t:t+H}}\ \mathbb{E}\!\left[\sum_{i=0}^{H}\gamma^{t+i}\mathcal{R}(s_{t+i},a_{t+i})\right]$$
其中，时间步为 t ~ t+H-1 的奖励为 $\hat r = R(z,a,e)$，时间步为 t+H 时奖励为终端价值$\hat q = Q(z,a,e)$。$q_t = r_t + \gamma Q(z_{t+1},a_{t+1},e_{t+1})$

### 隐式世界模型
组件|	公式|	作用
|-|-|-|
编码器 Encoder|	$z=h(s,e)$|	把观测映射到潜表示
潜动力学 Latent dynamics|	$z′=d(z,a,e)$|	建模（潜空间）前向动力学
奖励 Reward|	$r^=R(z,a,e)$	|预测一次转移的奖励 r
终端价值 Terminal value	|$q^​=Q(z,a,e)$|	预测折扣奖励和（回报）
策略先验 Policy prior	|$a^=p(z,e)$|	预测使 Q 最大的动作 


$e$ 是可学习的任务嵌入。若一个模型要同时学会多个任务。它需要一个选择任务的开关 / 标签向量，这就是任务嵌入 $e$

**模型目标**:联合优化$h,d,R,Q$
$$\mathcal{L}(\theta)=\mathbb{E}_{(s,a,r,s')_{0:H}\sim\mathcal{B}}\!\left[\sum_{t=0}^{H}\lambda^{t}\Big(\lVert z'_{t}-\mathrm{sg}(h(s'_{t}))\rVert_{2}^{2}+\mathrm{CE}(\hat r_{t},r_{t})+\mathrm{CE}(\hat q_{t},q_{t})\Big)\right]$$

该式中的三项分别对应联合嵌入预测（潜表示一致性）、奖励预测、价值预测。

其中 $\mathrm{CE}$ 为交叉熵，利用对数变换空间中的离散回归（桶），对奖励量级鲁棒

**策略目标**：
$$\mathcal{L}_{p}(\theta)=\mathbb{E}_{(s,a)_{0:H}\sim\mathcal{B}}\!\left[\sum_{t=0}^{H}\lambda^{t}\big[\alpha Q(z_{t},p(z_{t}))-\beta H(p(\cdot|z_{t}))\big]\right],\quad z_{t+1}=d(z_{t},a_{t}),\ z_{0}=h(s_{0})$$

H 是 p(策略先验) 的熵，可闭式计算。$\mathcal{L}_p(\theta)$ 的梯度只对 p 求取。

最大熵策略:策略 p 既要分数高（Q 大），又要动作带随机性（熵 H 大）。$\alpha,\beta$ 是在优化和探索之间的配重。

**$z$ 归一化方案：SimNorm**
$$z^{\circ}=[g_{1},\dots,g_{L}],\qquad g_{i}=\frac{e^{z_{i:i+V}/\tau}}{\sum_{j=1}^{V}e^{z_{i:i+V}/\tau}}$$
其中 $z^\circ$ 是 $z$ 的单纯形(由 n+1 个顶点凸包成的最基本凸体,)嵌入。$\tau$ 即温度

### 带策略先验的模型预测控制
以 **MPPI** (Model Predictive Path Integral) 作为无导数优化器做局部轨迹优化:

采样长度为 H 的动作序列 $(a_t,a_{t+1},\dots,a_{t+H})$，用模型展开潜轨迹来评估。每个决策步，估计一个随时间变化、对角协方差的多元高斯参数 $\mu^*,\sigma^*$，使期望回报最大，即：潜轨迹来评估。每个决策步，我们估计一个随时间变化、对角协方差的多元高斯参数 $\mu^*,\sigma^*$，使期望回报最大，即：

$$\mu^*,\sigma^*=\arg\max_{(\mu,\sigma)}\ \mathbb{E}_{(a_t,a_{t+1},\dots,a_{t+H})\sim\mathcal{N}(\mu,\sigma^{2})}\!\left[\gamma^{H}Q(z_{t+H},a_{t+H})+\sum_{h=t}^{H-1}\gamma^{h}R(z_{h},a_{h})\right]$$
其中 $\mu,\sigma\in\mathbb{R}^{H\times m}$ ， $\mathcal{A}\in\mathbb{R}^{m}$

借助学到的终端价值函数在时域 H 之外做引导，从而估计出完整 RL 目标。TD‑MPC2 把这一迭代规划过程重复固定次数，然后在环境中执行第一个动作 $a_t\sim\mathcal{N}(\mu_t^*,\sigma_t^*)$。为加速规划收敛，一部分动作序列来自策略先验 p；并用上一个决策步的解平移 1 步来热启动 $(\mu,\sigma)$。