# TWC 重构说明（framing only，零新增声明）

## 改了什么
| 位置 | 原版 | 重构版 |
|---|---|---|
| 摘要第一句 | "must choose ... between SVD and GMD/UCD" （问题背景） | "the choice is not a trade-off between two receivers but a single mechanism"（结论先行） |
| 摘要主线 | deficit 模型 → 闭式阈值 → 数字 | **机制（等功率族 + 凹凸反转）→ 机制推出阈值 → 数字** |
| 贡献第 1 条 | exact deficit model | **Prop 3/4 机制**（worst-stream 无条件最优、machine-precision 验证、Schur 论证） |
| 贡献第 4 条 | optimality Prop 3（被埋在中间） | 提到第 1 条 |
| CSI 部分 | 只有正文 Section VI，**没进贡献列表** | **新增为独立贡献**（Lemma 5 / Cor 3，2.40→0.76 dB，且"per-stream 方差是错的对象"本身是结果） |
| 每条贡献 | 只说做了什么 | 每条都挂**验证方式 + 具体数字**（round-off、零违反次数、迁移误差、FLOPs） |

## 所有声明的出处（逐条可查，没有一个是新编的）
| 重构版里的话 | 稿内出处 |
|---|---|
| 同一个等功率族、SVD 最分散、uniform 是重心 | `model.tex` Prop 3(e) 原文 |
| Schur-concave / Schur-convex、γ_cvx 之下 Jensen 反转 | `model.tex` Prop 4 证明 |
| worst-stream 每 SNR 最优、round-off 级验证、零违反 | `model.tex` Prop 3(b) + `experiments.tex` §optexp（\EpoInvZf/\EpoInvMmse/\EpoWorstViol） |
| 0.06 bit/s/Hz、\BrentMaeMain dB、\TransferWorst dB | 原摘要同款数字（gen_numbers.tex） |
| 2.40 → 0.76 dB、per-stream 方差 2.10/2.18 dB 是错的对象 | `csi.tex` + `experiments.tex` CSI 小节原文 |
| L/(L-1)、π/ln2、-\QProxyBias dB、\QProxyImprovement× | `threshold.tex` Lemma 4 + `experiments.tex` Q-proxy 段 |
| \FastMs ms vs \MCSec s、\AnalyticFlops FLOPs vs \NnMacs MACs、\TableBuildS s | `experiments.tex` §latency + Table bench |
| d=2 病态、\RegretDTwo regret、dB 指标误导 | `threshold.tex` Cor 2 + `experiments.tex` §honest limits |
| M=256 不等功率仍值 \|\EpoWfHiC\| bits/user | 原摘要/intro 原文（honest scope） |

## 还没做 / 需要你决定
1. **编译验证**：Mac 上没装 LaTeX（pdflatex/latexmk 都没有），我只做了宏存在性 + 花括号/环境配平检查
   （全部通过；\pi、\eta 是内置希腊字母）。要真编译，需要在有 TeX 的机器上跑，或者我在 WSL 里装 texlive。
2. **正文顺序**：建议把 `model.tex` 里的 §Equal-power optimality（Prop 3/4）**整段前移**到 system model 之后、
   deficit 模型之前——让审稿人先看到机制再看机器。这一步会动章节编号和 \ref，我没擅自改。
3. **落地方式**：这两个 .tex 是 drop-in 替换块，我没有改动 `_archive_.../tvt_long/` 里的任何文件。
   要我建一份 `paper/twc_submission/`（tvt_long 的副本 + 应用新摘要/贡献/标题）就说一声。

## 残余风险（重构解决不了的）
- TWC 审稿人仍可能说"机制 = Schur 凸性 + AM-GM 的重新包装"。**防线**：exact deficit 模型（非高斯近似）、
  推导出的常数（不是数邻居）、Cor 2 的条件数分析、CSI 收缩。这四条是真材料，重构只是让它们被看见。
- Prop 3(c) 的"凸性区间"证明在 `appendices.tex`（562 行），**这是全文最该被第三方复核的地方**，
  重构不能替代证明审计。
