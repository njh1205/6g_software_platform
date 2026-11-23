# 当前论文：完整理论骨架 + 引用审计与补全

> 依据版本：
> - 完整稿（canonical）：`_archive_20261018/sidetrack_tvt_20261024/tvt_long/`
>   （`main.tex` 依次输入 `sections/{system,model,threshold,algorithms,comparator,csi,experiments,appendix_zynq}` 与 `appendices.tex`，结论 + 附录）
> - 推导笔记（本仓库根目录）：`阈值闭式解推导/main.tex`（= 正文 §2/§4 + CSI 的浓缩版）
> - 严格界补充：`mix_precode/paper/theory_framework/theory_threshold_bounds.tex`（表插值误差、Newton–Kantorovich、有限 SNR 区间）
>
> 说明：本文件第一部分把整条理论链按“结果 → 数学表述 → 证明位置 → 支撑文献”完整列出；
> 第二部分是引用审计表——正文实际引了哪些、bib 里有但正文没引的（含每处建议补引位置）、以及建议新增文献。

---
## Part I —— 整体理论骨架

### 0. 一句话逻辑与依赖图

**逻辑主线**：有限字母表混合预编码必须在“能量集中的并行 SVD”和“均衡的 GMD/UCD + THP”之间每个调度时刻选一个。
两条支路共享 RF、BD 基与等功率预算，只差一个酉旋转和接收机；
因此“选谁”=“同一等功率族里取哪个旋转”，可以解析求解：
**赤字模型**（星座求积，无拟合）给出两条支路的速率 → **高 SNR 渐近**（Lemma 4）给出赤字衰减指数 →
**指数平衡**（Theorem 1）给出闭式阈值 → 闭式作括界的 **5 步 Newton** 精化到精确根 →
**收缩谱**（Lemma 5）把同一套推导搬到非理想 CSI。
配套的**最优性机制**（Prop 3/4）解释为什么“交叉”本质上是同一标量赤字的凹→凸转变。

```
星座 → 比特度量赤字 D_M(γ)（eq:deficit，2D_axis 求积）
         │
         ├─→ R_SVD = Tm − Σ D^fin(ρλ)        ─┐
         ├─→ R_THP = Tm − d Σ D^mod(γ•)      ─┼─→ Φ(u)=R_THP−R_SVD=0 → 闭式 u₀* → Newton
         │        （η：Lemma 3 折叠功率）       │
Lemma 2 输出 SINR 恒等式 ─→ Prop 2（高 SNR 排序）┘
         └─→ Prop 3/4（等功率族最优性：Schur/AM–GM，γ_cvx 凹→凸）
Lemma 4 赤字系数（π/ln2、L/(L−1)）── 闭式里 exp 指数与 (4πu)^{-1/2} 抵消
Lemma 5 收缩谱 λ̃ ── 同一闭式作用在 λ̃ 上 = CSI 阈值
Prop 1 / Cor 2 ── 阈值误差 |τ̂−τ|≤E_R/c 与 regret ½p_max c(τ̂−τ)²（所有精度声明的依据）
```

### 1. 系统模型与问题（`sections/system.tex`）

- **符号**：$K$ 用户 × $d$ 流，$N_t$ 发、$N_r$ 收/用户、$N_{\rm RF}$ 共享 RF 链，$T=Kd$；
  $\gamma_{\rm tot}$ 总 SNR，$\rho=\gamma_{\rm tot}/T$ 每流参考 SNR，在线判决量 $s=10\log_{10}\gamma_{\rm tot}$（dB）。
- **功率白化约简**（eq:whitened）：$C_k=N_k^H F^H F N_k\succ0$，
  $$G_k=\widehat H_k F N_k C_k^{-1/2},\quad T_k=F N_k C_k^{-1/2},$$
  $d$ 个主奇异值 $\sigma_{k,i}$，$\lambda_{k,i}=\sigma_{k,i}^2$。
  因为 $T_k^HT_k=I$：任意数字矩阵的 Frobenius 功率保持、BD 零空间保持
  （附录 ap:proofs「Exact RF–BD reduction」；注意 THP 的 $\E[vv^H]\ne I$，名义功率≠波形功率）。
  → **支路选择是分解选择，不是功率选择**。
- **两条支路**：A = 并行 SVD + 每流检测；B = GMD（γ 无关几何均值对角）/ MMSE-UCD（γ 相关等输出 SINR）+ 数据域 THP。
- **Lemma 2（理想 MMSE 反馈等输出 SINR）**：《*》$\prod_i(1+u_{k,i})=\det(I+\rho A_k^HA_k)=\prod_i(1+\rho\lambda_{k,i})$，
  等对角分解给出 $u_{k,\rm eq}=[\prod_i(1+\rho\lambda_{k,i})]^{1/d}-1$。*
  即增广 QR 的 Gram 恒等式 $u_{k,i}=|R_{k,ii}|^2-1$（`\cite{Jiang2005UCD,Yang2025MARTBICM}`）。
- **目标**：$\Delta(s)=R_{\rm THP}(s)-R_{\rm SVD}(s)$，策略“THP 当且仅当 $s\ge\hat\tau$”，在线产出标量 $\hat\tau$。
- **三个驱动性质**：(i) 低 SNR 由 AM–GM $\sum_i\lambda_{k,i}\ge dg_k$ 决定，能量集中支路赢；
  (ii) 高 SNR 由最弱流的有限字母赤字决定，均衡支路赢（Prop 2）；(iii) 中间 $\Delta$ 单次上穿（**验证而非假设**：500 条留出信道中唯一上穿全部成立，仅 2 条 $d=2$ 例外）。
- **Prop 1（解析根迁移）**：`|τ̃−τ| ≤ E_R/c`（$E_R=\sup|\Delta-\widetilde\Delta|$，$c=\inf\Delta'>0$，中值定理；$E_R$ 的接收机级分解在附录 ap:pn:transfer）。这是全文对“基于模型的阈值”唯一的精度声明。

### 2. 速率模型：精确的比特度量赤字（`sections/model.tex`）

- **赤字定义**（eq:deficit）：$M=2^m$, $L=\sqrt M$, $\delta_M^2=6/(M-1)$，匹配比特度量
  $L_b=\log\sum_{x:b(x)=0}e^{-d^2}-\log\sum_{x:b(x)=1}e^{-d^2}$：
  $$D(\gamma)=m-\sum_{b=1}^m\Big(1-\mathbb E\log_2\big(1+e^{-(2c_b-1)L_b}\big)\Big).$$
  解释：$\sum_b(1-\mathbb E\log_2(1+e^{-(2c_b-1)L_b}))$ 即每流 BMD/GMI 可达速率，$D$ 是它对满 $m$ 比特的损失。
  **参考文献**：BICM/GMI 框架 → `\cite{Caire1998BICM,Martinez2009BICM}`（当前只在 intro 引，建议 eq:deficit 处补）。
- **两个变体**：$D^{\rm fin}_M$（普通 Gray 星座，SVD 支路）；$D^{\rm mod}_M$（按 $V=L\delta_M$ 折叠、对半径-1 周期副本集匹配，**就是链路里实现的 THP 接收机**）。
  $D_M=2D_{\rm axis}$（两个相同 Gray PAM 轴之积），自适应 Gauss–Legendre 一维求积，无拟合、无标签、无信道数据；与 Monte-Carlo 比特度量估计器一致到 $3\times10^{-4}$ bit（γ=1）/ $4\times10^{-5}$ bit（γ=256）。
- **Lemma 3（折叠功率惩罚）**：THP 用户第 1 条流不折叠（$x_1=s_1$，已在 $[-V/2,V/2)$ 内），$i\ge2$ 折叠（Voronoi 均匀）。
  每轴二阶矩：QAM $(L^2-1)\delta_M^2/12$ vs 折叠 $L^2\delta_M^2/12$，比值 $M/(M-1)$；对 $d$ 条流平均：
  $$\eta=\frac{P_Q+(d-1)\frac{M}{M-1}P_Q}{d\,P_Q}=1+\frac{d-1}{d(M-1)}.$$
  链的波形校准把每条流增益除以 $\eta$（证明附录 ap:pn:eta；独立功率实测 RawSvd/Gmd/Ucd=0.9998/1.0110/1.0109 vs 推导 $\eta=1.0119$，最坏偏差 0.8%）。
  **注意**：$\eta$ 不是无限星座分析的“modulo loss”$M/(M-1)$；$d=1$ 时 $\eta=1$，$d\to\infty$ 时 $\eta\to M/(M-1)$。
  **参考文献**：THP 起源 → `\cite{Tomlinson1971THP,Harashima1972THP}`（当前 bib 有但正文未引）；折叠/成形建模可补 Fischer 专著（见 Part II-C）。
- **支路速率**（eq:ratesvd/ratethp）：
  $$R_{\rm SVD}=Tm-\sum_{k,i}D^{\rm fin}_M(\rho\lambda_{k,i}),\qquad
    R_{\rm THP}=Tm-d\sum_k D^{\rm mod}_M(\gamma^{\bullet}_k),$$
  $\gamma^{\bullet}_k=\rho g_k/\eta$（GMD）或 $\big[(\prod_i(1+\rho\lambda_{k,i}))^{1/d}-1\big]/\eta$（UCD，由 Lemma 2）。
  $Tm=Kdm$ 是总比特天花板；两式共享同一天花板，差别只在“亏损如何分摊”（$\sum_{k,i}$ vs $d\sum_k$）。
- **Prop 2（高 SNR 支路排序）**：$u_{k,\rm eq}\ge\rho g_k\ge\rho\min_i\lambda_{k,i}$（等号仅平谱），
  且当 $g_k>\eta\min_i\lambda_{k,i}$ 时 $dD^{\rm mod}_M(\rho g_k/\eta)\le D^{\rm fin}_M(\rho\min_i\lambda_{k,i})$ 对充分大 $\rho$ 成立 → $R_{\rm THP}\ge R_{\rm SVD}$。
  证明要点：$\prod_i(1+\rho\lambda)\ge(1+\rho g_k)^d$（AM–GM 于初等对称和），配合 Alvarado 赤字渐近
  $D_M(\gamma)\sim c_M\gamma^{-1/2}e^{-\delta_M^2\gamma/4}$，比值按 $\exp(\rho\delta_M^2(g_k/\eta-\min_i\lambda)/4)$ 发散。
  **参考文献**：渐近形态 → `\cite{Alvarado2014HighSNR}`（当前只在 proof_note.tex 出现，正文未引，需补）。
  条件 $g_k>\eta\min_i\lambda$ 很弱：$\eta-1=O(1/M)$，只对 $1+O(1/M)$ 内的平谱失效（Cor 2 退化区）。

### 3. 机制：等功率族与均衡支路最优性（`sections/model.tex` §Equal-power optimality）

- **可实现族**（eq:family）：$A_k=G_kV_{k,d}=U_k\Lambda_k^{1/2}$，$\Lambda_k^{1/2}\Phi=QR$，
  $$\gamma_i^{\rm zf}=\frac{\rho}{\eta}|r_{ii}|^2,\qquad 1+\eta\gamma_i^{\rm mmse}=|r^z_{ii}|^2,$$
  $\Phi=I$ = 并行支路，常 $R$ 对角 = GMD，常增广对角 = UCD。
- **Prop 3（等功率下均匀对角化的最优性）**：
  (a) 乘积不变量：$\prod_i\gamma_i^{\rm zf}=(\rho g_k/\eta)^d$、$\prod_i(1+\eta\gamma_i^{\rm mmse})=\prod_i(1+\rho\lambda_{k,i})$，与 $\Phi$ 无关；
  (b) 因而 $\min_i\gamma_i\le\bar\gamma_k$（等号仅常对角）→ GMD/UCD 在**每个 SNR** 最大化最弱流载荷 $m-D^{\rm mod}_M(\min_i\gamma_i)$；
  (c) 若 $\phi(s)=D^{\rm mod}_M(e^s)$ 在 $\{\log\gamma_i\}$ 区间凸，则 $\sum_iD^{\rm mod}_M(\gamma_i)\ge dD^{\rm mod}_M(\bar\gamma_k)$ → 均匀旋转也最大化**和载荷**；
  最近邻区无条件成立：$\phi''/\phi=a^2\gamma^2+\tfrac14+o(1)>0$，$a=\delta_M^2/4$；
  (d) $u_{k,\rm eq}\ge\rho g_k$（Prop 2）→ UCD 支配 GMD，是等功率族最优成员；
  (e) 低 SNR $D=m-\kappa_1\gamma+O(\gamma^2)$，$\kappa_1>0$ → $\phi''(s)=-\kappa_1e^s+O(e^{2s})<0$，Jensen 在 $\gamma_{\rm cvx}(M)$ 之下反转，均衡成为和赤字最差选择。
  **证明要点**：$QR$ 三角性 → $\prod_i|r_{ii}|^2=\det(R^HR)=\det(\Phi^H\Lambda\Phi)=\prod_i\lambda_{k,i}$；Schur–Horn 给出 $\eta\gamma^{\rm zf}/\rho\prec\lambda_k$；AM–GM/等号条件；Jensen 与 Schur 凸/凹。
  **参考文献**：Schur–Horn/主化 → `\cite{Fan1950KyFan}`（现在 bib 有、正文没引，附录 ap:pn:optimal Step 1 处补）+ Marshall–Olkin 专著（新增，见 Part II-C）。
- **Prop 4（区间最优支路）**：$\gamma_{\rm cvx}(M)$ 为凸性证书仍失败的最大每流 SNR。
  (i) 低总 SNR（$\rho\lambda_{\max}\le\gamma_{\rm cvx}$，全在凹区）：并行 SVD（$\Phi=I$，族内最“分散”、主化一切可行向量）最大化和载荷（非平谱严格）；
  (ii) 最近邻区：均匀成员最大化和载荷，UCD 是等功率族最优成员，且最弱流 max-min 在**每个** SNR 被均匀成员最大化（Prop 3b）。
  证明即 Schur 论证：凹区 $\sum\phi(s_i)$ Schur-凹 → 最分散最好；凸区 Schur-凸 → 均匀最好。
  → **交叉 = 同一标量赤字的凹→凸转变**：SVD 是最分散成员，UCD/GMD 是其重心。

### 4. 阈值：渐近、闭式、精化与条件数（`sections/threshold.tex`）

- **Lemma 4（赤字系数）**：令 $t=\delta_M\sqrt{\gamma/2}$，$Q$ 高斯尾；$\gamma\to\infty$ 时每 PAM 轴
  $$D_{\rm axis}(\gamma)=n_{\rm nb}\frac{\pi}{\ln2}Q(t)(1+O(t^{-2})),$$
  $n_{\rm nb}=2$（折叠轴）/ $2(L-1)/L$（有限轴）；故 $C_{\rm mod}=4\pi/\ln2$，$C_{\rm fin}=C_{\rm mod}(L-1)/L$，比值 $L/(L-1)$。
  证明（附录 ap:pn:coeff + ap:pn:rigor）：最近相反比特邻居的匹配 LLR $L\sim\mathcal N(\mu,\sigma^2)$，$\mu=\gamma\delta^2,\sigma=\delta\sqrt{2\gamma}$，
  $t=\mu/\sigma$，$\sigma=2t$；换元 + 控制收敛 → $\mathbb E\log(1+e^{-L})/Q(t)\to J(1/2)/(2\ln2)=\pi/\ln2\approx4.53236$ bits/事件，
  其中 $J(1/2)=\int_0^\infty\log(1+u)u^{-3/2}du=2\pi$（分部积分 + 反射恒等式，Beta 积分表）。
  **参考文献**：高 SNR BICM 渐近 → `\cite{Alvarado2014HighSNR}`；$J(\alpha)$ 恒等式为经典积分表（Gradshteyn–Ryzhik），通常不单引。
  求积八位复现 $L/(L-1)$，$C_{\rm mod}=18.1106\to4\pi/\ln2=18.1294$（从下方，$O(t^{-2})$ 修正 $-0.11\%$ 与 $\tfrac12J(3/2)/(J(1/2)t^2)=1.2\times10^{-3}$ 一致）。
- **交叉方程**（eq:phi）：$u=\delta_M^2\rho/4$ ⇒ $t^2/2=u\lambda$，$\rho=4u(M-1)/6$；
  $$\Phi(u)=\sum_{k,i}D^{\rm fin}_M\!\Big(\frac{4u\lambda_{k,i}}{\delta_M^2}\Big)-d\sum_kD^{\rm mod}_M\!\Big(\frac{4u\,\tilde g_k(u)}{\delta_M^2}\Big),$$
  $\tilde g_k=g_k/\eta$（GMD）或 $\rho^{-1}[(\prod_i(1+\rho\lambda_{k,i}))^{1/d}-1]/\eta$（UCD）。
- **Theorem 1（阈值）**：$\tau=10\log_{10}(4T(M-1)u^\ast/6)$，$\Phi(u^\ast)=0$；工作区间上 $\Phi$ 严格增、根唯一；
  只保留并行支路主导流 $\lambda_{\min}$（重数 $\mu_\lambda$）与 THP 主导用户 $g_{\min}$，两条 $Q$ 渐近的公共 $(4\pi u)^{-1/2}$ 因子**相消**，得闭式
  $$u^\ast_0=\frac{\ln\frac{dC_{\rm mod}}{\mu_\lambda C_{\rm fin}}-\frac12\ln\frac{g_{\min}}{\eta\lambda_{\min}}}{\frac{g_{\min}}{\eta}-\lambda_{\min}},\qquad
    \hat\tau_{\rm cf}=10\log_{10}\frac{4T(M-1)u^\ast_0}{6}.$$
  证明要点（附录 ap:pn:thm1/ap:pn:closedform）：$\Phi\in C^1$（被积函数可微性）；低 SNR $\Phi=-\kappa_1\frac{4u}{\delta_M^2}[\sum\lambda-d\sum g]+O(u^2)<0$（AM–GM）；
  高 SNR 一侧按 $e^{-u\lambda_{\min}}$ vs $e^{-ug_{\min}/\eta}$ 一个指数速率一边 → 符号确定、单交叉；丢弃项 $\le\ln(1+Te^{-u\Delta_\lambda\lambda_{\min}})$，故闭式报为标度律、精确根才是预测器。
- **Cor 1（标度）**：固定谱下 $\hat\tau_{\rm cf}$ 随 $10\log_{10}(M-1)$、$10\log_{10}T$ 增长，微弱 $\ln\ln$ 修正（经 $u^\ast_0$ 与 $\eta$）；
  对 $N_t,N_{\rm RF}$、传播环境只依赖 $\lambda_{\min},g_{\min}$（“channel-blind but spectrum-aware”）。
  实测 $M=16/64/256$ 阈值 15.66/20.14/24.76 dB，步进 +4.48/+4.62 dB vs 主导项 +6.23/+6.07 dB。
- **Algorithm 1（部署预测器）**：闭式作初值 + 括界 $[u^\ast_0/4,4u^\ast_0]$，5 步安全 Newton（出界步换二分）在精确 $\Phi$ 上迭代；
  $\Phi'$ 用 $D'(\gamma)=\frac{D(\gamma)}{\gamma}\frac{d\log D}{d\log\gamma}$ 与 $\partial\tilde g_k/\partial\rho$（GMD: $g_k/\eta$；UCD: $(1+u_{k,\rm eq})\overline{\lambda/(1+\rho\lambda)}/\eta$）。
  表：$\log D$ 在每调制每支路 1600 点均匀 $\log\gamma$ 网格 + 解析尾 $CQ(t)$；离线建表一次。
  与 Brent 根一致到 $1.5\times10^{-3}$ dB（200 信道）；3 步 0.077–0.083 dB vs 5 步 0.063–0.068 dB，故部署 5 步。
  退化：$g_{\min}/\eta\le\lambda_{\min}$ 时闭式无定义 → 固定几何扫描找 $\Phi$ 变号（100 条 $d=2$ 信道中 7 条）。
- **Cor 2（条件数）**：$|\hat\tau-\tau|\le E_R/c$；分支选择 regret $\le\tfrac12p_{\max}c(\hat\tau-\tau)^2$。
  实测 $(64,4,8)$：$c=2.6$ bit/s/Hz per dB，$E_R=0.141$，$E_R/c=0.054$ dB ≈ 实测 MAE 0.068 dB；$d=2$ 时 $c\to0$（最强信道 0.03 bit/s/Hz per dB）→ 同一 0.03 误差变多 dB 阈值误差（max 4.12 dB）而 regret 仍最低 → **只报 dB 会误导**。

### 5. 比较器与在线代价（`sections/comparator.tex`）

- (a) **接收机忠实二分**：对 $\Delta(a)<0<\Delta(b)$ 二分，每次中点跑**两个物理接收机**（配对符号/噪声）；精度参考、延迟最差。
- (b) **最近邻 $Q$ 代理**：$D_Q(s)=\sum Q(\sqrt{\delta_M^2\rho\lambda/2})-\frac{dL}{L-1}\sum Q(\sqrt{\delta_M^2\tilde u_k/2})$。
  结构 = 模型的高 SNR 极限，常数（$L/(L-1)$）正确但**工作点错误**：交叉处 $t\in[1.5,4]$，$D/Q$ 比极限低 8–27%，
  且两支路自变量不同（$\lambda_{\min}$ vs $g_{\min}/\eta$）误差不抵消 → 几乎纯偏移（$M=64$ 时 $-0.37$ dB 偏差、0.12 dB 散布，十六倍 MC 不缩小）。
- (c) **学习型选择器**：双参数对数能量回归 $\hat\tau=a-b\cdot10\log_{10}\bar\lambda$；谱注意力专家（$T$ 个 token，
  $[\,\log\sigma_{k,i},\ \log\sigma_{k,i}-\frac1d\sum_j\log\sigma_{k,j},\ \sigma_{k,i}^2/\sum_j\sigma_{k,j}^2\,]$，宽度 $h$ 注意力池化）；
  都按配置训练（600/200/200 划分），**天然不可迁移**。
- **代价核算**：二分 $C_{\rm FE}+(\lceil\log_2(W/\epsilon)\rceil+2)C_\Delta$，$C_\Delta=C_{\rm digital}+C_{\rm propagation}+O(BNTmM[1+(2J+1)^2])$；
  专家 $O(Tph+Th^2+T^2h)$；解析预测器 $O(n_{\rm it}T)$ + 离线 $O(mL^2)$ 每调制一次，迭代数固定不随容差。
  实测（$T=32$，单核）：闭式 14.5 µs；部署预测器 0.257 ms；宽度-32 专家 0.163 ms；接收机二分（0.1 dB）7.383 s；共享前端 3.2 ms；专家 ~3000 MACs vs 5 步 Newton ~3000 FLOPs（$T$ 线性）。
- **书签不等式**：$\sup|\widehat\Delta-\Delta|\le\eta_R$ 时 $|\widetilde\tau-\tau|\le\epsilon/2+\eta_R/c$ → $\epsilon$ 减到随机项以下无收益（十六倍 MC 分离模型误差与参考噪声）。

### 6. 非理想 CSI：估计感知阈值（`sections/csi.tex`）

- **动机**：直接把完美 CSI 闭式套在 $\hat\lambda$ 上是系统性错的（LMMSE 跟踪集偏差 $-2.40$ dB、散布 0.29 dB）。
- **LMMSE 后验**（eq:csi-lmmse）：$h\sim\mathcal{CN}(0,R_h)$，$y=h+n$，$n\sim\mathcal{CN}(0,nv\,I)$，$nv=10^{-{\rm psnr}/10}$，
  $$\hat h=V{\rm diag}\!\Big(\frac{{\rm eig}_j}{{\rm eig}_j+nv}\Big)V^Hy,\qquad
    R_e=V{\rm diag}\!\Big(\frac{{\rm eig}_j\,nv}{{\rm eig}_j+nv}\Big)V^H;$$
  $R_e$ 只依赖先验谱与导频噪声 → 标量
  $$\varepsilon_s=\frac{{\rm tr}(R_e)}{{\rm tr}(R_h)}=\frac{\sum_j\frac{{\rm eig}_j\,nv}{{\rm eig}_j+nv}}{\sum_j{\rm eig}_j}$$
  是**确定性、可部署**量（估计器设计即得，无需实测误差统计）。
- **Lemma 5（估计感知有效谱）**：$h=\hat h+e$、$e\perp\hat h$，流接收 $y_i=\sqrt{\rho\hat\lambda_i}s_i+\sqrt\rho(\hat v_i^HE\hat u_i)s_i+n_i$，
  分数误差读法 $\sigma_{e,i}^2=\varepsilon_s\hat\lambda_i$ → 有效 SINR
  $$\gamma_{{\rm eff},k,i}=\frac{\rho\hat\lambda_{k,i}}{1+\rho\hat\lambda_{k,i}\varepsilon_s}\ \Longleftrightarrow\ \tilde\lambda_{k,i}=\frac{\hat\lambda_{k,i}}{1+\rho\hat\lambda_{k,i}\varepsilon_s}$$
  （Wiener 收缩谱；证明见附录 ap:pn:csi）。
- **Cor 3（非理想 CSI 阈值）**：收缩映射严格增、保序 → §2–§4 推导原样搬移：闭式直接作用在 $\tilde\lambda_{\min},\tilde g_{\min}$ 上；
  $O(T)$ 标量运算、非迭代、无训练；5 步 Newton 不变。
  实测（200 信道，$(64,4,8)$，UCD）：无收缩 2.40 dB → 收缩（$\kappa=1$）0.76 dB → 过收缩（$\kappa=2$）0.63 dB；
  残差 $-0.76$ dB 是各向异性（$\varepsilon_s$ 是平均分数误差，最弱流被 Wiener 收缩得更狠）；
  精确逐流后验方差 2.10/2.18 dB 反而不行——$\varepsilon_s$ 是**聚合失配预算**（含估计扰动 BD 零空间的用户间泄漏、白化对估计的敏感、折叠接收机 LLR 尺度误差），不是逐流自误差。
  **参考文献**：训练/估计框架 → `\cite{Hassibi2003Training,Biguesh2006TrainingMIMO}`（bib 有、正文未引，需补）。

### 7. 实验协议与验证（`sections/experiments.tex`）

- **协议**：Sionna 1.1.0 CDL-A 快照（CPU，3.5 GHz，30 ns 时延扩展，零多普勒，上行阵列约定），1000 组联合信道 600/200/200 划分；
  参考配置 $(K,N_t,N_r,N_{\rm RF},d)=(8,128,4,32,4)$、64-QAM；迁移研究 $M=16/256,\ d=2,\ K=4$；
  完美 CSI + 共享相位提取 RF + 全接收空间 BD；载荷 = 配对比特度量 GMI（256 符号 ×2 重复；40 信道 ×1024×4 求 MC 噪声底）。
  **参考文献**：`\cite{Hoydis2022Sionna}`（已引）+ `\cite{TR38901}`（CDL-A 信道模型，bib 有、正文未引，需补）。
- **模型验证三件套**（无速率标签）：(1) 速率表：均值误差 <0.05% 天花板、散布 = MC 散布、高 MC 重复后均值误差不变（残差是参考噪声）；
  (2) 波形功率比 vs 推导 $\eta$（0.8% 最坏偏差）；(3) 赤字系数 $C_{\rm mod}/C_{\rm fin}=L/(L-1)$ 八位、$C_{\rm mod}\to4\pi/\ln2$。
- **迁移**：同一代码/表格/常数跨 $M,d,K$ 不重拟合，MAE 0.06–0.10 dB、regret<0.02 bit/s/Hz；冻结的学习器在 $M=16/256$ 直接退化（专家只在训练配置上有效、回归特征含配置能量尺度，$d=2/K=4$ 结构上不可用）；解析预测器输入是物理量（$\lambda,M,d,K$）无需改。
- **最优性实验**：每用户 100 次 Haar 随机旋转 × 40 信道 vs 均匀对角化；不变量机器精度验证（ZF 4.2e-15 / MMSE 5.1e-15）；worst-stream 违反 0.000；凸性转变点 $\gamma_{\rm cvx}(M)$（有限 5.07/14.19/46.68，mod 5.11/10.36/37.65）；$M=256$ 高 SNR 下不均衡功率的诚实代价（-2.15 bits/user）。
- **CSI 实验**：2.40→0.76 dB（见 §6）。
- **时延**：见表（§5）；离线建表 $\sim$ 秒级 vs 训练小时级。
- **诚实边界**：$d=2$ 病态（斜率崩溃、dB 误导）；模型假设（折叠复制半径、匹配度量、波形校准，换接收机需重新离线制表而非重拟合）；GMD 三角残差 <1e-15 vs UCD 1.9e-2（被 Lemma 2 的 MMSE 等 SINR 吸收）。

### 8. 严格界补充（`paper/theory_framework/theory_threshold_bounds.tex`）

同一对象、相同常数，但把经验断言换成可核不等式（正文 §4/§5 的审计层）：
- **Lemma（表插值误差→τ）** + **Cor（网格规模）**：$|\hat\tau-\tau|\le\varepsilon_{\rm dB}$ 所需点数
  $N\ge1+0.5210\,\Lambda\delta_M\sqrt{\gamma_{\rm hi}/(\nu\varepsilon_{\rm dB})}$；调制阶越高反而越容易（$\propto\sqrt{\gamma_{\rm hi}/(M-1)}$），工作区间（不是表区间）才是施加曲率界 (A2) 的地方。
- **Prop（安全 Newton：不变量、全局收敛、Newton–Kantorovich 二次界）**：符号不变量保持；$|u_{n+1}-\hat u|\le\frac{M_2}{2m_1}|u_n-\hat u|^2$；
  混合界 $\le\min(2^{-b}W_0,\frac1\kappa(\kappa2^{-b}W_0)^{2^{n-b}})$；阈值误差 $\le\frac{20}{\ln10}(\frac{|u_n-\hat u|}{\hat u}+\varepsilon_{\log})$。
- **Prop（有限 SNR 阈值区间）**：全正轴有效的双向包络 $\Phi^-(u)\le\Phi(u)\le\Phi^+(u)$（不用渐近，用赤字全局界 $0\le D\le m$ 与低 SNR 凹界），
  得 $\tau^-\le\tau\le\tau^+$——渐近单交叉换成**区间**结论。
- **Cor（循环内免费的后验证书）**：用末次迭代已算的 $\hat S,\widehat\Phi'$ 给出可在部署时打印的误差证书。
- （附录 `theory_ao_convergence.tex` 是学习型软交替优化比较器的收敛分析，属学习支路，非本骨架核心。）

### 9. 范围与非声明（`appendices.tex` ap:pn:scope）

THP 支路建模为“严格三角部分已预消”的独立标量信道（并行支路精确、THP 近似；残差 1.9e-2 被 Lemma 2 吸收）；不做 RF 最优性、不做全局单交叉定理、不做有限 SNR 精确排序（Prop 2 是 $g_k>\eta\min_i\lambda$ 下的**渐近**排序）；非理想 CSI 的折叠接收机 LLR 尺度需先校准。无高 SNR 渐近被当作有限 SNR 误差界，无常数被拟合。

---
## Part II —— 引用审计与补全

### A. 正文目前已实际 `\cite` 的（tvt_long 编译稿，6 条）

| bib key | 引用位置 | 支撑的结论 |
|---|---|---|
| `Caire1998BICM` | main.tex（Intro） | BICM 框架：有限字母表改变最优先分解 |
| `Martinez2009BICM` | main.tex（Intro） | BMD/GMI 失配解码视角（eq:deficit 的度量来源） |
| `Jiang2005GMD` | main.tex、model.tex、appendices.tex | GMD 构造：等对角 QR / 几何均值对角 |
| `Jiang2005UCD` | system.tex、main.tex、appendices.tex | 增广 QR 恒等式 $u_{k,i}=|R_{ii}|^2-1$；UCD 构造 |
| `Yang2025MARTBICM` | system.tex、main.tex、appendices.tex | 最近 MIMO-BICM 统一收发机设计（Lemma 2 的并列引用） |
| `Hoydis2022Sionna` | experiments.tex | 协议：CDL-A 快照、仿真平台 |

### B. bib 里有、但正文（tvt_long 编译稿）**没有 `\cite` 的**（19 条）——建议补引位置

| bib key | 该支撑什么内容 | 建议补引位置（文件:行 + 句子） |
|---|---|---|
| `Tomlinson1971THP` | THP 起源（数字域模运算） | system.tex:23 “data-domain Tomlinson–Harashima precoding, in two variants…” 处 |
| `Harashima1972THP` | THP 起源（匹配传输 ISI 消除） | 同上，与 Tomlinson1971 并列 |
| `Spencer2004ZF` | 块对角化（BD）基 $N_k$ 与多用户下行 ZF-BD | system.tex:7 “per-user block-diagonalization bases $\mathbf N_k$ are built…” 处 |
| `Fan1950KyFan` | Schur–Horn / diag≺eig（Prop 3(a) 证明的 $\eta\gamma^{\rm zf}/\rho\prec\lambda$） | appendices.tex:104 “By \eqref{ap:eq:rh} and Schur–Horn, $\eta\boldsymbol\gamma^{\rm zf}/\rho\prec\boldsymbol\lambda_k$” 处（也可在 model.tex Prop 3 证明处） |
| `Alvarado2014HighSNR` | 高 SNR BICM 赤字渐近 $D_M(\gamma)\sim c_M\gamma^{-1/2}e^{-\delta_M^2\gamma/4}$ | model.tex:87（Prop 2 证明）与 threshold.tex Lemma 4 处并列；当前只在未编译的 proof_note.tex 出现 |
| `Hassibi2003Training` | 训练导频所需的训练量（LMMSE 估计设定） | csi.tex:15 “Estimation follows the standard Wiener model…” 处 |
| `Biguesh2006TrainingMIMO` | 训练型 MIMO 信道估计、最优训练信号 | csi.tex:15 同处（与 Hassibi 并列） |
| `TR38901` | CDL-A 信道模型定义（实验协议） | experiments.tex:3 “Pinned Sionna~1.1.0 CDL-A snapshots…” 处（与 Hoydis 并列） |
| `Xiao2011FiniteAlphabet` | 有限字母表预编码（related work：为什么有限字母是核心难点） | main.tex Intro 第一段（BICM 之后一句） |
| `Alkhateeb2015MUHybrid` | 多用户 mmWave 混合预编码（related work：混合架构） | main.tex Intro 或 related-work 段 |
| `Liang2014MassiveMU` | 大规模多用户混合预编码低复杂度 | 同上（related work） |
| `Yu2016AltMinMUOFDM` | 交替最小化混合预编码（OFDM 多用户） | 同上（related work） |
| `Gao2020FreqSelectiveMU` | 频选信道混合多用户预编码 | 同上（related work） |
| `Jin2018FiniteAlphabetHybrid` | 有限字母混合预编码矩阵分解 | 同上（related work，与 Xiao2011 呼应） |
| `Elbir2020DLHybrid` | 深度学习混合预编码（学习型选择器的背景） | comparator.tex §Learned selectors 处，或 Intro |
| `Yuan2021BDUCDHybrid` | BD-UCD 非线性混合预编码（与本文 B 支路同源） | system.tex 支路 B 描述处或 related work |
| `Liu2022MultiAntennaMUHybrid` | 低复杂谱效混合预编码 | 同上（related work） |
| `Wang2024GNNHybrid` | GNN 端到端混合预编码（学习型专家近亲） | comparator.tex §Learned selectors 处 |
| `Yang2025ScalableBICM` | 大规模 MIMO-BICM 复杂度可扩展收发机（近作） | main.tex Intro 或结论（与 Yang2025MARTBICM 成对） |

> 注意：上述 19 条的 bib 元数据已存在（无需新增条目），只要在正文补 `\cite`。补完之后 wcl 版与 paper_old 的引用也会随之一致（那些版本里部分条目已引）。

### C. 建议**新增**到 bib 的文献（经典支撑，当前 bib 没有）

| 建议条目 | 支撑内容 | 状态 |
|---|---|---|
| A. W. Marshall, I. Olkin, B. C. Arnold, *Inequalities: Theory of Majorization and Its Applications*, 2nd ed., Springer, 2011（1st ed. Academic Press, 1979） | Prop 3(c)/Prop 4 的 Schur-凸/凹与主化术语、Jensen 反转的规范出处 | 需核验出版社/年份元数据后入库 |
| R. F. H. Fischer, *Precoding and Signal Shaping for Digital Transmission*, Wiley, 2002 | THP 折叠/成形损耗、Voronoi 均匀假设（Lemma 3 与 $D^{\rm mod}_M$ 的教科书出处） | 同上 |
| （可选）C. B. Peel, B. M. Hochwald, A. L. Swindlehurst, “A vector-perturbation technique for near-capacity multiantenna multiuser communication—Part I,” IEEE Trans. Commun., 2005 | 非线性预编码/模运算的 MIMO 层面背景（related work 可选） | 同上 |

### D. 其他与引用相关的提示

1. **proof_note.tex 未编译入稿**：`tvt_long/proof_note.tex` 是独立笔记，`main.tex` 不含它；目前 `Alvarado2014HighSNR` 的 `\cite` 只出现在那里 → 编译出的 PDF 里该文献“不在引用列表”。要么把正文对应处补上 `\cite{Alvarado2014HighSNR}`（B 表已给位置），要么删掉这份游离文件以免混淆。
2. **Lemma 4 的 $J(1/2)=2\pi$ / $\pi/\ln2$**：是本文自证常数（Beta/反射恒等式 + 控制收敛），无现成单一文献，正文已注明数值八位验证；不要为它硬造引用——可引的是 Alvarado（高 SNR BICM 渐近形态）与积分表。
3. **等功率族不变量 (a)** 的“diag≺eig”论证目前正文写的是 “Schur–Horn” 但没有文献：至少补 `Fan1950KyFan`（bib 已有），最好再补 Marshall–Olkin（Part II-C）作为术语出处。
4. **年份/卷期核查**：`Yang2025MARTBICM`（TSP vol.73, pp.3346–3361）与 `Yang2025ScalableBICM`（arXiv:2504.09233）都是 2025 年新文献，投稿前建议按 DOI 复核一次页码与卷号；`Wang2024GNNHybrid`（TMLCN vol.2）同理。
5. **两套 bib 一致性**：`tvt_long/refs.bib` 与 `wcl/refs.bib` 内容基本一致但分散在归档目录；若按 TWC framing 重组（见 `paper/twc_framing/README_重构说明.md`），建议把补全后的 refs.bib 提升到 `paper/` 根目录做唯一真相源（single source of truth），正文只 `\cite` 不重复维护。

---
*（本文件由 Codex 依据 tvt_long 完整稿 + theory_framework 生成；Part II-B/C 中的“建议补引位置”均为文件:行 级别的具体插入点，可直接落成 `\cite` 修改。）*
