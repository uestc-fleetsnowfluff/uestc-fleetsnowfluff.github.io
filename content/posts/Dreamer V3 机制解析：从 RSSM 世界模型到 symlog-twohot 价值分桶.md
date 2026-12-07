---
title: "Dreamer V3 机制解析：从 RSSM 世界模型到 symlog-twohot 价值分桶"
date: 2026-12-07T15:24:00+08:00
draft: false
author: "uestc-fleetsnowfluff"
tags: ["大一学习笔记","论文","强化学习","世界模型"]
categories: ["ML"]
math: true
---

引入：终于看完了之前提到过几次的 Dreamer V3 ——《Mastering Diverse Domains through World Models》

## 论文解读
### 框架解析
Dreamer V3 算法包含三个神经网络：
- **世界模型**：预测动作可能带来的环境结果
- **Critic（评价网络）**：评估每个结果的回报价值
- **Actor（策略网络）**：选择动作，实现最大化回报
### 世界模型（采用循环状态空间模型 RSSM）
#### 模型解析
输入序列长度为 $T$ 时，端到端优化世界模型参数$\phi$对应的损失为

$$\mathcal{L}(\phi) \doteq \mathbb{E}_{q_{\phi}}\left[\sum_{t=1}^{T}\left(\beta_{pred } \mathcal{L}_{pred }(\phi)+\beta_{dyn } \mathcal{L}_{dyn }(\phi)+\beta_{rep } \mathcal{L}_{rep}(\phi)\right)\right]$$
其中，**预测损失**：训练解码器、奖励预测器（symlog 平方损失）与终止标记预测器（逻辑回归）

**动力学损失**：最小化动力学预测分布与真实后验分布之间 KL 散度，训练序列模型 (让转移模型学会预测后验)

**表征损失**：进一步让表征更容易被动力学模型预测，提升想象阶段采样速度 (让编码器产生的后验保持可预测(正则))



的具体表达式：
$\begin{aligned}
\mathcal{L}_{pred }(\phi) & \doteq-\ln p_{\phi}\left(x_{t} | z_{t}, h_{t}\right)-\ln p_{\phi}\left(r_{t} | z_{t}, h_{t}\right)-\ln p_{\phi}\left(c_{t} | z_{t}, h_{t}\right) \\
\mathcal{L}_{dyn }(\phi) & \doteq \max \left(1, \text{KL}\left[sg\left(q_{\phi}\left(z_{t} | h_{t}, x_{t}\right)\right) \parallel p_{\phi}\left(z_{t} | h_{t}\right)\right]\right) \\
\mathcal{L}_{rep }(\phi) & \doteq \max \left(1, \text{KL}\left[ q_{\phi}\left(z_{t} | h_{t}, x_{t}\right) \parallel sg\left(p_{\phi}\left(z_{t} | h_{t}\right)\right)\right]\right)
\end{aligned}$

如果用$$\begin{aligned}\mathcal{L}_{}(\phi) & \doteq \max \left(1, \text{KL}\left[ q_{\phi}\left(z_{t} | h_{t}, x_{t}\right) \parallel \left(p_{\phi}\left(z_{t} | h_{t}\right)\right)\right]\right)
\end{aligned}$$
替代动力学损失和表征损失，则 $p$ 与 $q$ 两个分布可能一起漂到一个“折中位置”，而不是让先验真正学会预测后验。此外，编码器可能通过把后验坍缩到先验附近来“作弊”，绕过重建需求，导致表示退化。

#### KL散度
衡量两个概率分布之间差异的一个核心量。它回答的问题是：如果用分布 $Q$来近似真实分布 $P$，平均会多付出多少“信息代价”:
$$
D_{KL}(P \parallel Q)
= \int p(x)\log\frac{p(x)}{q(x)} dx
$$
假设真实数据来自分布 
$P$，但用基于$Q$ 设计的编码方案去压缩它。最优编码长度由 
$P$ 的熵 $H(P)$决定；用 $Q$ 编码时，平均码长变成交叉熵$H(P,Q)$。两者之差正好是 KL

KL有一种关键性质：**不对称性**
$$D_{KL}(P \parallel Q) \neq D_{KL}(Q \parallel P)$$

因此前向 $D_{KL}(P \parallel Q)$：如果 
$P$ 在某处有质量而 $Q$ 没有，惩罚极大,因此 $
Q$ 会倾向于覆盖 
$P$ 的所有模态。

而反向$D_{KL}(Q \parallel P)$同理，Q 会倾向于只拟合 
$P$ 的某一个模态，避免在 
$P$ 概率低的地方放质量

早期实验观察 KL 损失偶尔尖峰爆炸，和深度变分自编码器现象一致。为此，编码器、动力学预测器的分类分布设置为**99% 网络输出 +1% 均匀分布混合**，避免分布完全确定，保证 KL 数值稳定。

### Critic
#### 模型解析
$$\mathcal{L}(\psi) \doteq-\sum_{t=1}^{T} \ln p_{\psi}\left(R_{t}^{\lambda} | s_{t}\right) \\quad
R_{t}^{\lambda} \doteq r_{t}+\gamma c_{t}\left((1-\lambda) v_{t}+\lambda R_{t+1}^{\lambda}\right) ,\quad R_{T}^{\lambda} \doteq v_{T}$$

其中：$v_t = v_ψ(s_t)$ 是价值网络输出的预测。 $\R_{t}^{\lambda}$ 包含真实奖励$r_t$，但也包含自举项 $v_t$ 的估计误差。

同时使用了**指数移动平均（EMA）**：
$$
x_t = \alpha y_t + (1-\alpha) x_{t-1}
$$
$α$ 接近 1：几乎只看当前值，EMA 紧跟原始信号，平滑弱、滞后小、方差大；

$α$ 接近 0：历史权重衰减慢，EMA 更平滑，滞后大、方差小。

#### 指数间隔分桶的分类分布
回报分布经常存在多峰，并且不同环境回报数值尺度差异巨大，直接用高斯分布会不稳定。于是采用**指数间隔分桶的分类分布**，把梯度大小和预测目标的数值解耦。

桶：把一个连续数值范围切成的若干离散区间/类别

桶的划分：取一个对称对数空间生成等距网格范围通常是 [-20, 20]，默认生成 255 个点（桶）。再通过其逆变换 symexp 映射回原始尺度，公式：
$$symlog(x) = sign(x) * log(|x| + 1) \\ symexp(x) = sign(x) * (exp(|x|) - 1)$$

训练时的 Two-Hot 编码：真实目标 $y$ 通常落在两个桶之间，因此把目标权重按距离分给相邻两个桶，两个权重之和为 1，其余桶为 0。

网络输出与损失:
$$Loss = - Σ twohot(y)_i * log( softmax(logits)_i )$$

预测解码: 取概率加权平均：将每个桶的概率乘以该桶对应的原始尺度数值 $B_i$，然后求和

### Actor
最大化回报，搭配熵正则项实现探索
$$\mathcal{L}(\theta) \doteq -\sum_{t=1}^{T}\operatorname{sg}\left(\left(R_{t}^{\lambda} - v_{\psi}\left(s_{t}\right)\right) / \max\left(1, S\right)\right)\log \pi_{\theta}\left(a_{t} \mid s_{t}\right) + \eta H\left[\pi_{\theta}\left(a_{t} \mid s_{t}\right)\right]$$

$$S \doteq \text{EMA}\big(\text{Per}(R_{t}^{\lambda}, 95)-\text{Per}(R_{t}^{\lambda}, 5),\ 0.99\big)$$

$Per$ 为取分位数

优势估计：$R_{t}^{\lambda} - v_{\psi}(s_{t})$, 代表“该动作比当前状态下的平均表现好多少”

归一化 $\max(1, S)$: 稀疏奖励快速探索，稠密奖励收敛性能高

### 鲁棒预测
Dreamer V3 的鲁棒性主要由 symlog 与 symexp‑twohot 实现


