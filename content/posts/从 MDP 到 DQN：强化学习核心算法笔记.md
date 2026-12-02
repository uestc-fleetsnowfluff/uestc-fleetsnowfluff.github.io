---
title: "从 MDP 到 DQN：强化学习核心算法笔记"
date: 2026-12-01T15:56:05+08:00
draft: false
author: "uestc-fleetsnowfluff"
tags: ["大一学习笔记","论文","强化学习"]
categories: ["ML"]
math: true
---

引入：为了解强化学习，我阅读了《强化学习：教程与综述》这一篇论文。

## 1.引言
强化学习的思路和训练狗这类动物的逻辑类似。

假设要训练一条狗，可以把食物作为正向奖励、饥饿作为负向奖励，教会它在特定场景下完成指定动作，依靠奖励信号完成对狗的训练。在强化学习中，机器就如同这条狗，被训练在环境的不同状态下输出合适的动作。

## 2.组成要素
- **环境**：智能体所处的交互环境
- **动作**：智能体执行的行为
- **状态**：环境某一时刻的现实表征，环境在每个时刻都对应一个状态
- **奖励**：智能体执行动作后获得的反馈；越优的动作获得的奖励越高

## 3. 马尔可夫决策过程（MDP）

前提：每一个状态仅由上一时刻状态决定，全部历史信息都封装在上一时刻状态中。

MDP 是五元组 $\{S,A,R,P,\gamma\}$：

- 状态：$s\in S$
- 动作：$a\in A$
- 奖励：$r\in R$；奖励模型：$\mathbb{P}(r_t\mid s_t,a_t)$
- 状态转移模型：$\mathbb{P}(s_{t+1}\mid s_t,a_t)$
- 折扣因子：$\gamma\in[0,1]$
  - 折扣模式：$\gamma<1$；无折扣模式：$\gamma=1$
  - 折扣总奖励：$$G_t=r_t+\gamma r_{t+1}+\gamma^2 r_{t+2}+\cdots=\sum_{k=0}^{\infty}\gamma^k r_{t+k}$$
  - 有限视界下可写为：$$G_t=\sum_{k=0}^{h-t}\gamma^k r_{t+k}$$

策略：策略 $\pi$ 是从状态到动作的映射，策略分为**确定性策略**与**随机性策略**：

- 确定性策略：$a_t=\pi(s_t)$；给定状态输出唯一动作。
- 随机性策略：$a_t\sim \pi(a_t\mid s_t)$；给定状态输出动作的概率分布。

MDP 的目标是求解最优策略 $\pi^*$，最大化长期期望奖励：

$$\pi^*=\arg\max_{\pi}\mathbb{E}_{\pi}\left[\sum_{t=0}^{h}\gamma^t r_t\right]$$

## 4. 贝尔曼方程

状态价值：智能体从某状态出发，可以获取的最优期望折扣总奖励。$v(s_t)$ 或 $v_t(s)$ 代表时刻 $t$ 状态 $s_t$ 的价值。

若要求解最优状态价值，可定义：

$$v^*(s_t)=\max_{\pi}\mathbb{E}_{\pi}\left[\sum_{k=0}^{h-t}\gamma^k r_{t+k}\mid s_t=s\right]$$

若要推导出贝尔曼方程，则可从最后一步倒推。设视界最后一步为 $h$。

视界最后一步时刻 $h$ 的状态价值为：

$$v_h(s_h)=\max_{a_h} r(s_h,a_h)$$

倒数第二步：

$$v_{h-1}(s_{h-1})=\max_{a_{h-1}}\left[r(s_{h-1},a_{h-1})+\gamma\sum_{s_h}\mathbb{P}(s_h\mid s_{h-1},a_{h-1})v_h(s_h)\right]$$

以此递推，得到一般形式的**贝尔曼方程**：

$$v_t(s_t)=\max_{a_t}\left[r(s_t,a_t)+\gamma\sum_{s_{t+1}}\mathbb{P}(s_{t+1}\mid s_t,a_t)v_{t+1}(s_{t+1})\right]$$

贝尔曼方程的常用简写：$s$ 表示当前状态，$s'$ 表示下一状态；$v^\pi(s)$ 代表策略 $\pi$ 下的状态价值。

最优贝尔曼方程可写为：

$$max_{a}\left\{r(s,a)+\gamma\sum_{s'}\mathbb{P}(s'\mid s,a)v(s')\right\}$$

同时，贝尔曼方程还有将

$$max_{a}\left\{r(s,a)+\gamma\sum_{s'}\mathbb{P}(s'\mid s,a)v(s')\right\}$$

替换为期望形式的表述：

$$v^\pi(s)=\mathbb{E}\left[r\mid s,\pi(s)\right]+\gamma\sum_{s'}\mathbb{P}\left(s'\mid s,\pi(s)\right)v^\pi(s')$$

对于随机策略 $\pi(a\mid s)$，策略评估形式的贝尔曼方程可写为：

$$v^\pi(s)=\sum_{a}\pi(a\mid s)\left[r(s,a)+\gamma\sum_{s'}\mathbb{P}(s'\mid s,a)v^\pi(s')\right]$$

## 5. 求解马尔可夫决策过程

### 1. 价值迭代（需要五元组已知）

价值迭代通常需要已知奖励模型 $r(s,a)$ 与状态转移模型 $\mathbb{P}(s'\mid s,a)$；若进行策略评估，则还需要给定策略 $\pi$。有限视界下，可从视界终点 $h$ 反向迭代。

初始化终端价值：

$$v_{h+1}(s)=0$$

从 $t=h,h-1,\dots,0$ 反向迭代：

$$v_t(s)=\max_{a}\left[r(s,a)+\gamma\sum_{s'}\mathbb{P}(s'\mid s,a)v_{t+1}(s')\right]$$

等价地，若直接以最后一步初始化，则：

$$v_h(s)=\max_{a}r(s,a)$$

然后对 $t=h-1,h-2,\dots,0$ 进行反向递推：

$$v_t(s)=\max_{a}\left[r(s,a)+\gamma\sum_{s'}\mathbb{P}(s'\mid s,a)v_{t+1}(s')\right]$$

由价值函数可提取最优动作：

$$\pi_t^*(s)=\arg\max_{a}\left[r(s,a)+\gamma\sum_{s'}\mathbb{P}(s'\mid s,a)v_{t+1}(s')\right]$$

若为无限视界价值迭代，则可写为：

$$V_{k+1}(s)=\max_{a}\left[r(s,a)+\gamma\sum_{s'}\mathbb{P}(s'\mid s,a)V_k(s')\right]$$

初始化 $V_0(s)=0$，迭代收敛后得到最优价值函数 $V^*(s)$，并由下式提取最优策略：

$$\pi^*(s)=\arg\max_{a}\left[r(s,a)+\gamma\sum_{s'}\mathbb{P}(s'\mid s,a)V^*(s')\right]$$

### 2. 策略迭代（需要 $\pi$ 已知）

#### 1. 策略评估

评估当前策略 $\pi$ 对应的状态价值：

$v^{\pi}(s)\leftarrow r(s,\pi(s))+\gamma\sum_{s'}\mathbb{P}\left(s'\mid s,\pi(s)\right)v^{\pi}(s'),\quad \forall s$

#### 2. 策略提升

基于价值函数更新策略，选择使得总回报最大的动作：

$\pi(s)\leftarrow\arg\max_{a}\left[r(s,a)+\gamma\sum_{s'}\mathbb{P}\left(s'\mid s,a\right)v^{\pi}(s')\right],\quad \forall s$

### 两种迭代对比：

#### 复杂度：

- 价值迭代：每轮只对所有状态各更新一次，轮数多。每次扫描 $n$ 个状态、每个状态 $|A|$ 个动作、每个动作 $|S|$ 个后继，每轮成本为 $O(n\cdot |A|\cdot n)=O(|A|\cdot n^2)$。
- 策略迭代：内层策略评估必须反复扫描所有状态直到 $V$ 收敛，轮数少。假设内层要扫 $K$ 次才收敛，则每轮成本为 $O(K\cdot n\cdot |A|\cdot n)=O(K\cdot |A|\cdot n^2)$。
- 总体来说复杂度各有优劣：如果策略评估收敛很快（$K$ 小），策略迭代总成本可能更低；如果 $\gamma$ 接近 $1$、价值迭代要很多轮，策略迭代可能更划算。反之亦然。

那有没有更好的方法呢？👇

### 改进策略迭代

策略评估仅迭代有限 $k$ 次，不需要评估完全收敛，再执行策略提升。

## 6. 终于来到强化学习

相比于 MDP，强化学习环境的状态转移模型 $P$ 未知。

**基于模型强化学习**：先学习环境的转移模型、奖励模型，再求解 MDP。

**无模型强化学习**：不显性学习转移与奖励模型，直接从交互经验中得到策略，模型隐式蕴含在数据中。👍

## 7. 时序差分评估

### 蒙特卡洛评估

无模型 RL 中，给定策略 $\pi$，需要在不知道转移模型的条件下估计状态价值 $v^\pi(s)$。状态价值定义为策略下期望总折扣回报：

$v^{\pi}(s)=\mathbb{E}_{\pi}\left[\sum_{t=0}^{h}\gamma^{t}r_{t}\right]\approx\frac{1}{n(s)}\sum_{k=1}^{n(s)}\left[\sum_{t=0}^{h}\gamma^{t}r_{t}^{(k)}\right]$

后面的平均式就是蒙特卡洛方法。

但是需要完整运行整个 $\sum_{t=0}^{h}\gamma^{t}r_{t}^{(k)}$，采样量大才能保证精度。因此👇

### 时序差分（TD）评估

令 $G_k$ 代表单条轨迹的总折扣回报：

$G_k:=\sum_{t=0}^{h}\gamma^{t}r_{t}^{(k)}$

蒙特卡洛可以写成增量更新形式：

$v_{n}^{\pi}(s)=v_{n-1}^{\pi}(s)+\alpha_{n}\left(G_{n}-v_{n-1}^{\pi}(s)\right)$

其中 $n$ 等价于 $n(s)$，$\alpha_n=1/n(s)$ 为学习率。

推导如下：

$v_1=v_0+\frac{1}{1}\left(G_1-v_0\right)=G_1$

$v_2=v_1+\frac{1}{2}\left(G_2-v_1\right)=G_1+\frac{1}{2}\left(G_2-G_1\right)=\frac{1}{2}G_1+\frac{1}{2}G_2$

$v_3=v_2+\frac{1}{3}\left(G_3-v_2\right)=\frac{1}{3}\left(G_1+G_2+G_3\right)$

$\cdots$

$v_n=\frac{1}{n}\sum_{i=1}^{n}G_i$

$\alpha_n$ 的两种典型选择：
- $\alpha_n$ = 1/n:严格算术平均
- $\alpha_n$ = 常数α：指数加权移动平均，适应策略、环境在变的场景。指数衰减地忘掉旧数据，同时任何时间记住的新数据数据强度相同，相比严格算术平均更接近于人

时序差分不等待回合结束，把完整轨迹回报 $G_n$ 替换成一步估计 $r+\gamma v^\pi(s')$，得到 TD 更新公式：

$v_{n}^{\pi}(s)=v_{n-1}^{\pi}(s)+\alpha_{n}\left(r+\gamma v_{n-1}^{\pi}(s')-v_{n-1}^{\pi}(s)\right)$

通俗理解时序差分：不需要计算完整未来全部奖励，用即时奖励加上下一时刻价值预测作为目标。

加上计算流程辅助理解：

1. 初始化
    ```python
    V = {s: 0 for s in all_states}   # 所有状态初始化为 0（或随机）
    s = env.reset()
    ```
2. 按策略走一步，采样
    ```python
    a = π(s)                       # 按当前策略选动作
    s_next, r = env.step(s, a)     # 环境返回下一状态 s' 和奖励 r
    ```
    得到样本 (s, r, s')
3. 计算 TD 目标和 TD 误差
    ```python
    td_target = r + γ * V[s_next]  # 目标：一步真实奖励 + 下一状态当前估计
    td_error  = td_target - V[s]   # 误差
    ```
    V[s_next] 用的是当前估计,也叫自举
4. 只更新当前状态 s
    ```python
    V[s] = V[s] + α * td_error
    ```
5. 推进到下一状态，继续
    ```python
    s = s_next
    ```


## 8. Q 学习
### Q 函数（状态‑动作价值函数）
### $Q$ 函数 $Q^\pi(s,a)$ 描述

在状态 $s$ 执行动作 $a$ 之后，按照策略 $\pi$ 能获得的总期望回报。和状态价值一样，$Q$ 函数本质也是奖励的累积。

### $Q$ 函数的贝尔曼方程

$Q(s,a)=\mathbb{E}[r\mid s,a]+\gamma\sum_{s'}\mathbb{P}(s'\mid s,a)\max_{a'}Q(s',a')$

最优状态价值与最优 $Q$ 函数：

$v^{*}(s)=\max_{a}Q^{*}(s,a),\quad Q^{*}(s,a)=\mathbb{E}[r\mid s,a]+\gamma\sum_{s'}\mathbb{P}(s'\mid s,a)\max_{a'}Q^{*}(s',a')$

得到最优 $Q$ 函数，可以直接求解最优价值与最优策略：

$v^{*}(s)=\max_{a}Q^{*}(s,a),\quad \pi^{*}(s)=\arg\max_{a}Q^{*}(s,a)$

### 使用 $Q$ 函数做策略迭代

$Q$ 函数蒙特卡洛增量更新：

$Q_{n}^{\pi}(s,a)=Q_{n-1}^{\pi}(s,a)+\alpha_{n}\left(G_{n}-Q_{n-1}^{\pi}(s,a)\right)$

### $Q$-Learning

运用时序差分思想，得

$Q_{n}^{*}(s,a)=Q_{n-1}^{*}(s,a)+\alpha_{n}\left(r+\gamma\max_{a'}Q_{n-1}^{*}(s',a')-Q_{n-1}^{*}(s,a)\right)$

也就是 $Q$ 学习更新公式。

### $Q$ 与 $V$ 的比较

$V(s)$ 表达状态；$Q(s,a)$ 表达状态+动作。$Q$ 可直接 $\arg\max$ 选动作、不需要 $P$；$V$ 必须知道 $P$ 才能导出策略，因此无模型 RL 更爱用 $Q$。

### $\epsilon$-贪心策略

有这样两种矛盾的行为：

- **利用**：直接选取 $Q$ 值最大的动作；收敛快，但是容易陷入局部最优。
- **探索**：随机选取动作；尝试更多行为，但收敛慢。

贪心策略就是为了平衡两者：

**$\epsilon$-贪心策略**（Watkins,1989）平衡两者：

$a\leftarrow
\begin{cases}
\arg\max_{a}Q(s,a) & \text{概率 }1-\epsilon\\
\text{随机动作} & \text{概率 }\epsilon
\end{cases}$

$\epsilon\in(0,1)$。

工程常用前期增大 $\epsilon$，偏向探索，后期降低 $\epsilon$，偏向利用。

### $Q$ 函数近似

当状态空间巨大，无法储存 $Q$ 时，用函数 $Q_w(s,a)$（神经网络，参数 $w$）拟合 $Q$ 函数。构造损失，让网络输出逼近时序差分目标 $r+\gamma\max_{a'}Q_w(s',a')$：

$\ell(w)=\frac{1}{2}\left(Q_w(s,a)-r-\gamma\max_{a'}Q_w(s',a')\right)^2$

但是该 loss 存在**目标漂移问题**：目标项和预测项共享同一套参数 $w$；更新参数时，拟合目标本身也同步变化，就像追逐移动靶子。线性近似可以收敛；非线性神经网络不一定收敛。

于是有了两种缓解目标漂移的方法：

- **梯度 $Q$-Learning**：使用两套网络：评估网络（参数 $w$）、目标网络（参数 $\overline{w}$）。目标网络参数每隔 $k$ 步复制评估网络参数，其余步时不变，于是目标暂时固定。

  loss：

  $\ell(w)=\frac{1}{2}\left(Q_{w}(s,a)-r-\gamma\max_{a'}Q_{\overline{w}}(s',a')\right)^{2}$

  梯度：

  $\frac{\partial \ell(w)}{\partial w}=\left(Q_{w}(s,a)-r-\gamma\max_{a'}Q_{\overline{w}}(s',a')\right)\frac{\partial Q_{w}(s,a)}{\partial w}$

- **经验回放**：维护回放缓冲区，存储历史交互样本 (s,a,s',r) 。训练时从缓冲区采样小批量样本训练网络。重复使用旧样本，降低目标剧烈抖动。

### 深度 Q 网络 Deep Q-Network（DQN）
世界上第一个深度强化学习算法，卷积神经网络作为 Q 函数拟合器，融合梯度 Q 学习、经验回放两大技术和贪心策略。

伪代码：
```python
初始化 Q 网络 w、目标网络 w⁻ ← w、经验缓冲区 D
for 每个回合:
    s = 初始状态
    while 未终止:
        # ① ε-greedy 选动作
        a = 随机动作 if rand() < ε else argmax_a Q_w(s,a)

        # ② 与环境交互
        执行 a，得到 r, s'

        # ③ 存进经验池
        D.add((s, a, r, s'))

        # ④ 从池中随机采样 mini-batch
        batch = D.sample()

        # ⑤ 用目标网络算 TD 目标，算损失，梯度下降
        target = r + γ max_a' Q_{w⁻}(s', a')
        loss = ½ (Q_w(s,a) − target)²
        loss.backward(); optimizer.step()

        # ⑥ 每隔 C 步同步目标网络
        if step % C == 0:
            w⁻ ← w

        s = s'
```
标志性突破：同一个网络架构、同一套超参，只改输入的游戏画面和奖励，就能玩 49 个不同的游戏，且超越人类在部分游戏上的表现。

## 9. 策略梯度
Q 学习属于**基于值函数的无模型方法**，隐式求出策略。策略梯度**基于策略的无模型方法**，显式学习策略，隐式中间量是价值。

策略 $\pi_w(a\mid s)$ 由参数 $w$ 控制，可以是随机策略：

- 离散动作空间：softmax 输出动作概率

  $\pi_{w}(a\mid s)=\frac{\exp(f(s,a;w))}{\sum_{\overline{a}}\exp(f(s,\overline{a};w))}$

- 连续动作空间：高斯分布输出动作均值、协方差

  $\pi_{w}(a\mid s)=\mathcal{N}\left(a\mid \mu(s;w),\Sigma(s;w)\right)$

监督学习可以用状态-最优动作对 $\{(s_1,a_1^*),\dots\}$，最大化对数似然更新参数。

但是强化学习没有最优动作标签，只有 $(s,a,r)$ 样本，依靠奖励信号，梯度上升最大化期望折扣回报：

$w_{n+1}\leftarrow w_{n}+\alpha_{n}\gamma^{n}G_{n}\nabla_{w}\log\pi_{w}(a_{n}\mid s_{n})$

其中 $\alpha_n$ 指学习率。$\nabla$ 指对所有参数求偏导，然后排成一个向量；负梯度方向是函数下降最快的方向。

对比监督学习梯度，强化学习多乘回报权重 $G_n$（从时刻 0 起算）：回报高则放大梯度更新，回报低削弱梯度。


### REINFORCE 算法

需要完整跑完一个回合 episode（$t$ 从 $0$ 到 $T$）获取整条轨迹回报。

- 与环境交互，生成完整轨迹：

  $\{(s_0,a_0,r_0),\dots,(s_T,a_T,r_T)\}$

- 计算从时刻 $n$ 起算的折扣回报：

  $G_n=\sum_{t=0}^{T-n}\gamma^{t}r_{n+t}$

- 更新策略参数：

  $w\leftarrow w+\alpha G_n\nabla_w\log\pi_w(a_n\mid s_n)$

- 返回策略网络 $\pi_w(a\mid s)$。

## 10 想法
接下来我会尝试复现DQN

顺带一提，文章结尾AlphaGo预训练策略后的**自博弈策略梯度训练**（策略网络和自己旧版本对战，回合胜利\(G=1\)，失败\(G=-1\)，使用 REINFORCE 式梯度更新）简直是天才的想法
