# 实验流水线审计报告 — Sionna CDL-A 信道 与 交替优化(AO) 产物

**审计日期**: 2026-10-26
**审计范围**: `/Users/ning/Desktop/源文件/biren/mix_precode`（含其 `_archive_20261018/` 归档）
**审计模式**: 只读。本报告是唯一新建文件；未修改仓库任何已有文件。
**目标期刊**: IEEE TWC
**约定**: 所有路径相对于仓库根 `mix_precode/`，除非写成绝对路径。行号对应当前工作树（`git status` 显示 HEAD = `d93258d`）。

---

## 摘要（先给结论）

| 问题 | 结论 |
|---|---|
| CDL-A 是否真的来自 Sionna？ | **是**。`cdl_a_channel.py:21-23` 直接 `from sionna.phy.channel.tr38901 import AntennaArray, CDL`；`results_generalization/*/run.log:2-3` 记录了运行时命中 `cdl_a_channel.py:346` 的 **TensorFlow→torch 转换分支**，该分支只在 Sionna ≥ 1.0（TF 后端）时执行。 |
| 论文声称的 "200 archived CDL-A channels" 是否存在？ | **部分存在**。200 条 = `_archive_20261018/sidetrack_tvt_20261024/wcl/data/final_results.npz` 里的 `test_indices (200,)`，其 rate/BER/features/diag 数组**齐全**；但**底层信道矩阵 `pool.npz` 已丢失**（sha256 有记录，全盘无匹配文件）。 |
| 跑实验缺什么环境？ | 缺 **sionna==1.1.0 + tensorflow==2.15.1 + torch（版本从未锁定）**，且本机 `python3` 是 3.9.6 而容器用 3.10。仓库内**没有任何** requirements/environment/pyproject/lockfile/Dockerfile。 |
| AO 收敛曲线（目标值 vs 迭代）有没有被记录过？ | **没有**。`SoftJointAOResult.history` / `.debug_rows` 在内存里存在，但**四个 AO 脚本没有一个读取或落盘**（grep 零命中），`debug` 默认 `False`。磁盘上无任何含迭代轴的产物。 |
| AO vs SVD/GMD/UCD/AI 对比曲线数据是否存在？ | **存在，但只在被 gitignore 的归档目录**：`_archive_20261018/bulk/ai_results/letter_k8_d4_softao_avg100_model1000_gray_ao15_d3_a1{,_mmse_fullcov}/`（100 信道 × 8 SNR，`progress.json` 标记 `"status": "complete"`）。活跃树里的 `results_generalization/`、`mainline_rates_perfect/` **不含 AO 列**。 |

---

## ① CDL-A 信道来源与参数表

### 1.1 三份 CDL-A 代码及其用途

| # | 文件 | 行数 | 用途 | 是否被主实验调用 |
|---|---|---|---|---|
| 1 | `cdl_a_channel.py`（仓库根） | 747 | **唯一的活跃 Sionna 后端**。CDL/TDL/UMa 三类 TR 38.901 模型的构建、采样、CIR→频域矩阵转换，外加 Sionna 版本兼容层。 | **是**（经 `classical/channel_model.py` 间接调用） |
| 2 | `classical/channel_model.py` | 123 | 混合预编码主线的**薄封装门面**：`ChannelModel` 类，支持 `cdl-a` / `rayleigh` / `sionna-cdl-*` / `sionna-tdl-*` / `sionna-uma`。**自身不含任何 Sionna 调用**，用 `importlib` 懒加载 #1。 | **是**（主入口） |
| 3 | `full_digital_mu/cdl_a_channel.py` | 439 | 全数字 MU-MIMO 支线自带的 **#1 的旧快照分叉**。缺少 Sionna ≥1.0 兼容 wrapper，且假定 CIR 返回 torch 张量。 | 名义上是（`full_digital_mu/channel_model.py`），实际大概率被 #1 抢占，见下 |

### 1.2 import 关系（grep 溯源）

主线调用链（**这是论文数据实际走的路径**）：

```
ai/run_k8_d3_softao_average.py:30      from classical.multiuser_simulation_environment import MultiUserSimulationEnvironment
ai/run_k8_d3_softao_average.py:32      from classical.soft_joint_ao_optimizer import optimize_soft_joint_ao
ai/run_k8_d3_softao_average.py:692-700 MultiUserSimulationEnvironment(K=8, Nt=128, Nr=4, Nrf=32, channel_type="cdl-a")
        │
classical/multiuser_simulation_environment.py:20    from channel_model import ChannelModel
classical/multiuser_simulation_environment.py:104   channel_type: str = "cdl-a"        # 默认值
classical/multiuser_simulation_environment.py:137-141  self.channel_model = ChannelModel(...)
classical/multiuser_simulation_environment.py:150-152  generate_user_channels()
        │
classical/channel_model.py:11-20       _load_cdl_backend() -> importlib.import_module("cdl_a_channel")
                                       （失败时把仓库根插入 sys.path 再试，L16-19）
classical/channel_model.py:87-97       channel_type == "cdl-a" 分支 -> backend.sample_cdl_a_channels_numpy(...)
        │
cdl_a_channel.py:532-555               sample_cdl_a_channels_numpy  -> sample_cdl_channels_numpy(model="A")
cdl_a_channel.py:502-529               -> sample_cdl_channels_torch
cdl_a_channel.py:350-386               -> _build_cdl_model + cdl_model(...) + _channel_matrix_from_cir
cdl_a_channel.py:157-201               -> AntennaArray(...) ×2 + CDL(model="A", ...)
```

其他消费者（同一后端）：

- `classical/compare_hybrid_svd_gmd_ucd.py:53` — `--channel-type` 默认 `"cdl-a"`；`:171-178` 生成信道；`:229` 把 `env.channel_model.channel_type` 打进日志。**`results_generalization/` 与 `mainline_rates_perfect/` 的全部数据都由这个脚本产出。**
- `classical/channel_estimation_mmse.py:61,78` — 用 `channel_model.generate_channel()` 估计先验协方差。
- `classical/export_channel_pool.py:10,77-85` — 信道池导出脚本（见 §2）。
- `ai/plot_k2_ai_softao_single_combined.py:479` — `channel_model=env.channel_model`。
- `full_digital_mu/channel_model.py:5-18`、`full_digital_mu/multiuser_simulation_environment.py:19,34,122`、`full_digital_mu/fd_mu_environment.py`、`full_digital_mu/mu_thp_mart/run_experiment.py:11,20,99`、`full_digital_mu/mode_selector_dataset/generator.py:12,16,290` — 全数字支线。

**#3 的实际归属存在歧义（风险点）**：`full_digital_mu/channel_model.py:5-18` 是
`try: from cdl_a_channel import ...  except ModuleNotFoundError: from .cdl_a_channel import ...`。
裸名 `cdl_a_channel` 优先命中**仓库根**的 #1（因为 `full_digital_mu/_bootstrap.py:5-14` 明确把仓库根插入 `sys.path`），只有仓库根不在 `sys.path` 时才回落到本地 #3。也就是说 #3 是一份**大部分时候不会被执行的死代码分叉**，但一旦被执行就会在 Sionna ≥1.0 下崩溃（见 §1.4）。

### 1.3 CDL-A 关键参数（逐项 + 行号）

| 参数 | 取值 | 出处（文件:行号） |
|---|---|---|
| CDL 模型 | `"A"`（`model.upper()`），即 3GPP TR 38.901 CDL-A | `cdl_a_channel.py:192`；`:404`（`sample_cdl_a_channels_torch` 硬编码 `model="A"`）；`:545`（numpy 包装） |
| 载波频率 | **3.5 GHz**（Sub-6G 默认档） | `cdl_a_channel.py:71` `DEFAULT_CDL_A_CARRIER_FREQUENCY = 3.5e9`；频段表 `:102-134`（≥250 GHz→300 GHz/2 ns/245.76 MHz `:103-110`；≥100 GHz→140 GHz/5 ns/122.88 MHz `:111-118`；≥20 GHz→28 GHz/15 ns/61.44 MHz `:119-126`；else→3.5 GHz `:127-134`） |
| 时延扩展 | **30 ns** | `cdl_a_channel.py:72` `DEFAULT_CDL_A_DELAY_SPREAD = 30e-9`；默认形参 `:358` |
| 采样频率 | **30.72 MHz** | `cdl_a_channel.py:73` `DEFAULT_CDL_A_SAMPLING_FREQUENCY = 30.72e6`；默认形参 `:359`，实际传入 `:382` |
| **子载波数** | **1 个零频点**（不是真实 OFDM 栅格） | `cdl_a_channel.py:332-337` 构造 `frequencies = torch.zeros(1)` 或 `tf.zeros([1])`；`:338-343` `cir_to_ofdm_channel(frequencies, a, tau, normalize=True)`；`:344` 取 `channel_frequency[:, 0, :, 0, :, 0, 0]` → 单一零频扁平快拍 |
| 归一化 | `normalize=True`（逐链路功率归一，`mean|H|²=1`） | `cdl_a_channel.py:342`；独立生成器 `generate_cdla_tf.py:39` 用 `np.testing.assert_allclose(..., 1., rtol=1e-5)` 断言 |
| 天线阵型（类型） | `AntennaArray`，`polarization="single"`，`polarization_type="V"`，`antenna_pattern="omni"` | `cdl_a_channel.py:172-189` |
| 天线阵型（几何） | 由 `_factor_array_shape()` 做**最接近正方形的因子分解**：`rows = 最大的 r ≤ √N 且 r | N`，`cols = N/rows` | `cdl_a_channel.py:145-154`；调用 `:169-170`。例：Nt=128 → 8×16；Nr=4 → 2×2；Nt=256 → 16×16 |
| 阵列角色映射 | **UT = 发射端（大阵列 Nt），BS = 接收端（小阵列 Nr）**，`direction="uplink"` | `cdl_a_channel.py:195-197`；归档生成器同样约定并显式注明 `generate_cdla_tf.py:29`（注释）、`:30`、`:55`（`convention_note`） |
| 速度 / 多普勒 | **min_speed = 0.0，max_speed = 0.0**（完全静态，零多普勒） | `cdl_a_channel.py:360-361`（形参默认）、`:373-374`（传入）、`:398-399`；`generate_cdla_tf.py:30` |
| LOS / NLOS | **代码从不显式设置 `los`**。CDL-A 在 TR 38.901 中本身即 NLOS 簇模型，Sionna `CDL` 默认按模型表给出 LOS 概率；本仓库未覆写、未记录该开关 | 缺失（`cdl_a_channel.py:191-201` 的 `CDL(...)` 实参列表里没有 `los`） |
| 随机种子 | **不在 CDL 层固定**，逐次调用注入。`classical/channel_model.py:88` 每次 `seed = int(np.random.randint(0, 2**31-1))` 从**全局 numpy RNG** 抽取 → 可复现性完全依赖调用方的 `np.random.seed(...)` | `classical/channel_model.py:88`（cdl-a 分支）、`:108`（其他 sionna 分支）；种子注入实现 `cdl_a_channel.py:275-317`；调用方定种：`ai/run_k8_d3_softao_average.py:764` `np.random.seed(int(args.seed) + channel_idx)`、`classical/compare_hybrid_svd_gmd_ucd.py:172` `np.random.seed(config.base_seed)`、`classical/export_channel_pool.py:124` `np.random.seed(seed + 1_000_003*config_id + channel_idx)` |
| Sionna 计算设备 | TR 38.901 模型**恒定在 CPU** 上构建/采样；torch 输出设备另由 `--device` 决定 | `cdl_a_channel.py:366` `sionna_device = "cpu"`、`:375`；torch 侧 `:365, :386` |
| 时间步 | `num_time_steps=1`（单快拍，无时变） | `cdl_a_channel.py:381` |
| XL-MIMO 门限 | `Nt ≥ 256` 标记为 XL-MIMO（仅用于 UI/分支判断，不改 CDL 参数） | `cdl_a_channel.py:77, 80-81` |

### 1.4 Sionna API 用法与版本兼容处理

**导入的 Sionna 符号**（`cdl_a_channel.py`）：

| 行号 | 语句 | 用途 |
|---|---|---|
| 21 | `from sionna.phy.channel import cir_to_ofdm_channel, gen_single_sector_topology` | CIR→频域信道；单扇区拓扑（仅 UMa 用） |
| 22 | `from sionna.phy.channel.tr38901 import AntennaArray, CDL` | **CDL-A 核心** |
| 23 | `from sionna.phy import config as sionna_config` | 全局种子/RNG 控制 |
| 24-27 | `try: from ... import TDL` | 可选，失败置 `None` |
| 28-32 | `try: from ... import PanelArray, UMa` | 可选，失败置 `None` |

**API 使用位置**：`cir_to_ofdm_channel` → `:338-343`；`gen_single_sector_topology` → `:481-488`（只在 `sample_uma_channels_torch` 里，CDL 路径**不用**拓扑，靠 `CDL.__call__(batch_size, num_time_steps, sampling_frequency)` 内部生成，`:379-383`）；`AntennaArray` → `:172-189`；`CDL` → `:191-201`。

**"Sionna >= 1.0 dropped the device keyword" 兼容 wrapper**（`cdl_a_channel.py:35-68`，由 commit `e63d831`（2026-10-24 19:54:57 +0800，"cdl_a_channel: Sionna 1.1.0 compatibility"）引入）：

```
:39-40   import inspect as _inspect / from functools import wraps as _wraps
:43-59   def _compat_device_kwarg(constructor):
:45-46       constructor is None -> None                       # TDL/UMa 缺失时安全
:47-50       inspect.signature 失败（C 扩展/builtin）-> 原样返回
:51-52       签名里有 "device" 或有 **kwargs  -> 原样返回      # 旧 API 路径
:54-59       否则包一层 _wrapper，kwargs.pop("device", None)   # 新 API 路径
:62-67   应用到 AntennaArray / CDL / TDL / PanelArray / UMa / gen_single_sector_topology
```

**它兼容哪些版本**（这是鸭子类型判断，不是版本号判断）：

| Sionna 版本 | 行为 |
|---|---|
| **0.x**（torch 后端，构造函数接受 `device=`） | `_compat_device_kwarg` 在 `:51-52` 直接返回原构造函数；`_channel_matrix_from_cir` 走 torch 分支 `:332-333`；`_sample_with_optional_seed` 的 `finally` 恢复原 seed `:302-305` |
| **≥ 1.0，含 1.1.0**（TF-only，构造函数**不**接受 `device=`） | `_wrapper` 静默丢弃 `device=`（`:54-59`）；`_channel_matrix_from_cir` 走 TF 分支 `:334-337`（`import tensorflow as tf; frequencies = tf.zeros([1])`），再 `:345-347` 转回 torch；`:300-305` 把 `None` seed 替换成新整数，规避 "convert a value (None)" 报错 |
| 未来若重新加回 `device=` | `:51-52` 自动直通，无需改代码 |

同一 commit 还修了另外两处（`git show e63d831` 提交信息 + diff）：
1. `:300-305` — `sionna_config.seed = None` 会让下一次 TF 随机算子失败，改为恢复一个 `np.random.randint(1, 2**31-1)` 的新整数。
2. `:320-347` — `_channel_matrix_from_cir` 原先假定 torch 张量，现改为**在 CIR 到达时的后端里构造频率向量**，然后统一转 torch。

提交信息明确写道：*"The server container runs Sionna 1.1.0 (TF-only)"*，并声明已在服务器上端到端验证 `classical/compare_hybrid_svd_gmd_ucd.py`（K=8, Nt=128, Nrf=32, d=3, CDL-A, perfect CSI）。

**⚠️ 兼容层的三个隐患**：
1. `cdl_a_channel.py:282-317` 读写 Sionna **私有属性** `sionna_config._py_rng`、`._np_rng`、`._torch_rngs`。这些不是公开 API，Sionna 小版本升级即可能失效。
2. `full_digital_mu/cdl_a_channel.py` **完全没有这个兼容层**（diff 确认根文件 L35-70 在该文件中不存在），并且：
   - `full_digital_mu/cdl_a_channel.py:260` 仍是 `sionna_config.seed = previous_seed`（None-seed bug 未修）；
   - `:373-378` 硬编码 `frequencies=torch.zeros(1, dtype=torch.float32)`，`:270-...` 的 `_torch_channel_samples_to_numpy` 假定 torch 张量 → 在 Sionna ≥1.0 下必然抛错。
3. 兼容层用 `lru_cache(maxsize=64)` 缓存模型对象（`:157`），缓存键包含 `device` 字符串；wrapper 丢弃 `device=` 之后**缓存键仍带 device**，不会串味，但会多占条目。

### 1.5 "CDL-A 真的来自 Sionna" 的运行时铁证

`results_generalization/base_cdla_k8_nt128_nrf32_d4_64qam/run.log:2-3`（其余 12 个配置的 run.log 同样）：

```
/work/wcl/cdl_a_channel.py:346: UserWarning: The given NumPy array is not writable, and PyTorch does
not support non-writable tensors. ...
  channel_matrix = torch.as_tensor(np.asarray(channel_matrix))
```

- `cdl_a_channel.py:345-346` 是 `if not isinstance(channel_matrix, torch.Tensor): channel_matrix = torch.as_tensor(np.asarray(channel_matrix))` —— **只有当 `cir_to_ofdm_channel` 返回的不是 torch 张量（即 TF 张量）时才会执行**。该行被触发 = 运行时确实在用 Sionna ≥1.0 的 TensorFlow 后端生成 CDL-A。
- 路径前缀 `/work/wcl/` 与 `tools/collect_mainline.py:33-34`、`results_generalization/run_gen_sweep.sh:5,41` 记录的容器工作目录一致。
- 警告内容还解释了 `classical/channel_model.py:44-47` 为什么要 `np.array(copy=True)` + `setflags(write=False)`。

---

## ② 信道池存档核实结果

### 2.1 论文里 "200" 的出处

- `paper/theory_framework/theory_opencl_framework.tex:702` — *"On the archived $200$-channel held-out CDL-A set with per-SNR tracking pilots ($(M,d,K)=(64,4,8)$, UCD branch)"*，随后 `:709-711` 给出 MAE 2.40 / 0.76 / 0.63 dB 三行表。
- `paper/theory_framework/theory_opencl_framework.tex:818` — *"On the archived $200$-channel, $2.5$-dB test set ... ($0.079$ vs $0.0683$~dB; regrets $0.00079$ vs $0.00033$~bit/s/Hz against a $192$~bit/s/Hz ceiling)"*。
- `paper/twc_framing/abstract_twc.tex:17,21` — *"On held-out 3GPP CDL-A channels it reproduces the simulated rate ..."*、*"shrinkage cuts the LMMSE bias from $2.40$ to $0.76$~dB"* → **TWC 摘要直接复用了这 200 条的数字**。

### 2.2 这 200 条到底是什么 —— 已核实

**它是 WCL/TVT 支线研究里 1000 组 CDL-A 信道的 test 划分（600/200/200 中的最后一个 200）。**

存档文件：`_archive_20261018/sidetrack_tvt_20261024/wcl/data/final_results.npz`
（绝对路径 `/Users/ning/Desktop/源文件/biren/mix_precode/_archive_20261018/sidetrack_tvt_20261024/wcl/data/final_results.npz`，**7,986,425 字节**，mtime 2026-10-08 16:07）

用 numpy 2.0.2 实读全部键（下表为实测输出，非推断）：

| 键 | 形状 | dtype | 说明 |
|---|---|---|---|
| `modes` | (3,) | `<U8` | `['perfect', 'fixed', 'tracking']` |
| `snrs` | (13,) | float64 | 5 : 2.5 : 35 dB |
| `methods` | (5,) | `<U5` | `['svd', 'gmd', 'ucd', 'rzf', 'svdwf']` |
| `channels` | (1000,) | int64 | 信道组 id |
| `rate` | (3, 1000, 13, 5) | float64 | 逐信道逐 SNR 速率 |
| `ber` | (3, 1000, 13, 5) | float64 | |
| `features` | (3, 1000, 13, 36) | float64 | 阈值预测器输入（slot-34 = pNMSE） |
| `nmse` | (3, 1000, 13) | float64 | |
| `diag` | (3, 1000, 13, 5, 4) | float64 | `diag_names = ['iui_ratio','tri_res','min_gain','raw_waveform_ratio']` |
| `train_indices` | **(600,)** | int64 | |
| `validation_indices` | **(200,)** | int64 | |
| **`test_indices`** | **(200,)** | int64 | ← **论文说的 "200 archived channels"** |
| `pool_sha256` | () | `<U64` | `69275f6666d4665e24844434f870aade5e7e756f41231359617e240ffe71ca54` |
| `config_sha256` | () | `<U158` | `{"main": "a763baff...", "extra_eval": "6f5ff092..."}` |

交叉验证：
- `wcl/data/summary.json` → `meta.pool_sha256` 同上；`n_channels = 1000`；`splits = {'train': 600, 'validation': 200, 'test': 200}`；`methods` 同上。
- `wcl/data/digest.md:1` 标题即 *"1000 channels, splits {'train': 600, 'validation': 200, 'test': 200}"*，`:3` 给出 `ceiling=192.0 bits`（与 tex:820 的 "192 bit/s/Hz ceiling" 一致）。
- 消费脚本：`_archive_20261018/sidetrack_tvt_20261024/experiments/gen_sweep/imperfect_csi_estaware.py:25`（数据路径）、`:54`（`idx = np.asarray(z['test_indices'], int)`）、`:62`（`K, d, bits = 8, 4, 6` → 即 tex 里的 `(M,d,K)=(64,4,8)`）。
- 产出的 JSON 里 `"n_test": 200` 实测确认：`experiments/gen_sweep/results/imperfect_csi_estaware.json:22`、`results/imperfect_csi.json:22`、`results/per_stream_eps_v3.json:3`。
- `experiments/gen_sweep/eval_on_archived.py:1-8,17` 文档串：*"Uses paper/wcl/data/final_results.npz (1000 CDL-A groups, perfect CSI, SNR 5:2.5:35 dB, **200 held-out test channels**)"*。
- `_archive_20261018/sidetrack_tvt_20261024/wcl/REPRODUCIBILITY.md:10` 把 `pool_sha256 = 69275f66...` 与生成脚本 `generate_cdla_tf.py`（Sionna 1.1.0 / TF 2.15.1, CPU）绑定记录。

### 2.3 生成脚本

**(a) 该 200 条所属池的生成器**（纯 TF，独立于 torch 适配器）：
`_archive_20261018/sidetrack_tvt_20261024/experiments/wcl_cpu/generate_cdla_tf.py`（57 行）

| 项 | 值 | 行号 |
|---|---|---|
| CLI 默认 | `--count 1000 --prior-links 2048 --seed 20261008 --nt 128 --nr 4 --k 8 --model A` | `:20` |
| 载频 | `fc = 3.5e9` | `:24` |
| 阵列 | `AntennaArray(num_rows, num_cols, 'single', 'V', 'omni', carrier_frequency=fc, precision='single')`，行列用同样的 √N 因子分解 | `:25-28` |
| CDL | `CDL('A', 30e-9, fc, array(nt), array(nr), 'uplink', min_speed=0., max_speed=0., precision='single')` | `:30` |
| 采样 | `config.seed = seed + 1000003*i`（每组一个种子）；`model(batch_size=K, num_time_steps=1, sampling_frequency=30.72e6)` | `:32, :34, :44` |
| 频域 | `cir_to_ofdm_channel(tf.zeros([1], tf.float32), paths, delays, normalize=True)` → `h[:,0,:,0,:,0,0]` | `:35-36` |
| 断言 | `shape == (size, nr, nt)`；全有限；`mean(|h|²) == 1 ± 1e-5` | `:37-39` |
| prior | 额外 2048 条独立单链路样本，`seed + 1e9 + i` | `:47-50` |
| 划分 | `perm = np.random.default_rng(seed + 91).permutation(count)`；`tr=0.6N`, `va=0.8N` | `:51-53` |
| 落盘 | `np.savez_compressed(out/'pool.npz', channels, prior_channels, train_indices, validation_indices, test_indices, channel_type='cdl-a', seed)` | `:54` |
| 溯源 | `generation.json` 写入 `sionna.__version__`、`tf.__version__`、`np.__version__`、`platform.node()`、`pool_sha256`、`script_sha256`、`gpu_devices`、`convention_note` | `:55-56` |
| 防覆盖 | `if (out/'pool.npz').exists(): raise FileExistsError` | `:22` |

同目录还有 `gen_rayleigh_pool.py`（Rayleigh 对照池，`:25-28`）和 `PROTOCOL.md`（完整实验协议）。

**(b) 主线（混合预编码）信道池生成器**：`classical/export_channel_pool.py`（169 行，**活跃树内**）
- `--channel-type` 默认 `"cdl-a"`（`:33`），`--seed` 默认 `20260327`（`:34`），`--config-pool-file` / `--out-dir` 必填（`:27-32, :35`）。
- 数组形状 `(num_channels, K, Nr, Nt)`，`complex64`（`:111-119`）。
- 逐信道种子 `np.random.seed(seed + 1_000_003*config_id + channel_idx)`（`:124`），随后 `env.generate_user_channels()`（`:125`）→ 走 §1.2 的 Sionna 链路。
- 落盘键：`channels` / `config_json` / `channel_type` / `seed`（`:127-133`）；`--split-per-user` 另存每用户 `(num_channels, Nr, Nt)`（`:135-145`）；`--resume` 支持增量续写并校验形状（`:92-109`）。
- 配置池 JSON：`classical/config_pools/{generalization_pool_2_4_8.json, generalization_pool_2_4_8_fair.json, generalization_pool_2_4_8_mainline.json, generalization_pool_v1.json, generalization_pool_v2_3x4000.json, letter_k8_d3.json, paper_sweep.json}`；`ai/config_pools/{generalization_pool_v1.json, generalization_pool_v2_3x4000.json}`。
  注意 `letter_k8_d3.json` 是唯一带 K=8/Nt=128/Nr=4/Nrf=32/d=3 且 `num_channels: 80` 的配置（**80，不是 200**）。

**(c) 池→标签数据集**：`ai/generate_threshold_dataset_from_channel_pool.py`（`--channel-pool-dir`/`--out-dir` 必填，`:40-41`；`:62-69` 校验目录里必须有 `.npz`）。

### 2.4 实际存在于磁盘上的信道池清单（逐个 npz 实读）

我对 `/Users/ning/Desktop/源文件/biren` 下**全部 110 个 .npz** 做了枚举，凡含 `channels`/`prior_channels` 键的都实读了形状。结果：

| 路径 | 大小 | `channels` 形状 | dtype | `channel_type` | seed |
|---|---|---|---|---|---|
| `_archive_20261018/bulk/results/channel_pool_248_per_user/channel_pool_248_config2_k8.npz` | 32.77 MB | **(2000, 8, 4, 64)** | complex64 | `cdl-a` | 20260327 |
| 同上 `_user0.._user7.npz`（8 个） | 4.10 MB each | (2000, 4, 64) | complex64 | `cdl-a` | 20260327 |
| `.../channel_pool_248_per_user/channel_pool_248_config1_k4{,_user*}.npz` | 4.61 / 1.15 MB | (1500, 4, 4, 24) / (1500, 4, 24) | complex64 | `cdl-a` | 20260327 |
| `.../channel_pool_248_per_user/channel_pool_248_config0_k2{,_user*}.npz` | 1.03 / 0.51 MB | (1000, 2, 4, 16) / (1000, 4, 16) | complex64 | `cdl-a` | 20260327 |
| `_archive_20261018/bulk/results/channel_pool_248_mainline_v2_per_user/channel_pool_248_mainline_v2_config2_k8{,_user*}.npz` | 32.77 / 4.10 MB | **(4000, 8, 2, 64)** | complex64 | `cdl-a` | — |
| `.../channel_pool_248_mainline_v2_per_user/..._config1_k4{,_user*}.npz` | 6.15 / 1.54 MB | (2000, 4, 3, 32) | complex64 | `cdl-a` | — |
| `.../channel_pool_248_mainline_v2_per_user/..._config0_k2{,_user*}.npz` | 1.03 / 0.51 MB | (1000, 2, 4, 16) | complex64 | `cdl-a` | — |
| `_archive_20261018/uncommitted/cached_cdla_k8_nt64_first20.npz` | 0.30 MB | **(20, 8, 4, 64)** | complex64 | `cdl-a` | 源自 `channel_pool_248_config2_k8.npz` 前 20 条，附 `cached_cdla_k8_nt64_first20.json`（含 `source_sha256 = 737b08b0...`、`selected_indices`、`original_config`、`note: "Nt=64, NOT the paper main Nt=128; no new Sionna generation."`） |
| `_archive_20261018/bulk/root_results/xeon_review_20261007/results_cdla_cached64/used_channels.npz` | 0.30 MB | (20, 8, 4, 64) | complex64 | **`stored-cdl-a`** | 复用上面 20 条 |
| `_archive_20261018/bulk/root_results/xeon_review_20261007/results_rayleigh/receiver_audit_k8/used_channels.npz` | 12.56 MB | **(200, 8, 4, 128)** | complex128 | **`iid-Rayleigh-CN(0,1)`** ⚠️ | — |
| `_archive_20261018/sidetrack_tvt_20261024/wcl/data/final_results.npz` | 7.99 MB | `channels (1000,)` **仅 id，无矩阵** | int64 | — | `pool_sha256 = 69275f66...` |
| `_archive_20261018/sidetrack_tvt_20261024/wcl/data/theory_lambdas.npz` | 0.32 MB | `channels (40,)` 仅 id | int64 | — | — |

**核实结论**：

1. ✅ **"200 条 CDL-A held-out 集合"作为索引 + 全部派生量（rate/ber/features/nmse/diag）是真实存在的**，位于 `final_results.npz`，形状与划分（600/200/200）与 `summary.json`、`digest.md`、`REPRODUCIBILITY.md` 三处互相印证。
2. ❌ **这 200 条（乃至 1000 条）的信道矩阵 `H` 本身不在磁盘上。** `generate_cdla_tf.py` 写出的 `pool.npz`（应为 `channels (1000,8,4,128)` + `prior_channels (2048,4,128)`）以及同批 `generation.json` **均未找到**。搜索方式：
   - `find /Users/ning/Desktop/源文件/biren -type f \( -name "*.npz" -o -name "*.npy" -o -name "*.pt" -o -name "*.pth" -o -name "*.h5" -o -name "*.pkl" \)` → 110 个 npz，逐个 shasum -a 256 比对 `69275f6666d4665e24844434f870aade5e7e756f41231359617e240ffe71ca54` → **0 命中**；
   - `find /Users/ning/Desktop/源文件/biren -name "pool.npz" -o -name "generation.json"` → **0 命中**；
   - `mdfind -name "pool.npz"` / `mdfind "kMDItemFSName == 'pool.npz'"`（Spotlight 全盘）→ **0 命中**；
   - `find /Users/ning/Desktop -maxdepth 6 -name "pool.npz"` → **0 命中**。
3. ⚠️ **易混淆陷阱**：磁盘上唯一一个形状为 `(200, 8, 4, 128)` 的信道张量是 `results_rayleigh/receiver_audit_k8/used_channels.npz`，但它的 `channel_type` 实测为 `'iid-Rayleigh-CN(0,1)'`（20 字符，与 dtype `<U20` 吻合），`mean|H|² = 0.9998`。**它是 Rayleigh，不是 CDL-A，不能拿来充当论文的 200 条 CDL-A。**
4. ⚠️ 活跃树（非归档）里 **一个信道池 npz 都没有**：`find . -type f \( -name "*.npz" -o -name "*.npy" -o -name "*.pt" \) -not -path "./_archive*"` → **0 结果**。原因是 `.gitignore:23-31` 明确排除 `/classical/results/`、`/ai/results/`、`/results/`、`*.pt`，`:34` 排除 `_archive_20261018/`。
5. ✅ 派生标签数据集仍在（归档）：`_archive_20261018/bulk/results/channel_pool_248_mainline_v2_threshold/pool248_mainline_v2_thr_dataset.npz`，8.80 MB，实读键 `tokens (7000,16,5)`、`token_masks (7000,16)`、`config_features (7000,10)`、`config_ids (7000,)`、`thresholds_db (7000,)`、`crossing_types (7000,)`、`channel_indices (7000,)`、`svd_rates/ucd_rates/delta_rates (7000,31)`、`snr_values_db (31,)`、`args_json`（内含 `channel_pool_dir: "classical\\results\\channel_pool_248_mainline_v2_per_user"`、`labeling: "nr_like"`、`channel_type: "cdl-a"`）。

---

## ③ 环境与版本锁定现状

### 3.1 本机实测（2026-10-26）

`python3` = `/usr/bin/python3`，**Python 3.9.6**（Clang 21.0.0 构建）。逐模块探测结果：

| 模块 | 状态 | 版本 |
|---|---|---|
| numpy | ✅ OK | 2.0.2 |
| scipy | ✅ OK | 1.13.1 |
| matplotlib | ✅ OK | 3.9.4 |
| **torch** | ❌ **MISSING** (`ModuleNotFoundError`) | — |
| **tensorflow** | ❌ **MISSING** | — |
| **sionna** | ❌ **MISSING** | — |
| h5py | ❌ MISSING | — |
| pytest | ❌ MISSING | — |
| pandas | ❌ MISSING | — |

`which -a python3 python` → 只有 `/usr/bin/python3`。无 `conda` / `mamba` / `micromamba`；`~/miniconda3`、`~/anaconda3`、`~/opt/anaconda3` 均不存在；`find /Users/ning -maxdepth 4 -name pyvenv.cfg` 只返回一个结果（见下）。

### 3.2 `/Users/ning/Desktop/源文件/biren/.venv-surr` 是个空壳

```
drwxr-xr-x  3 ning  staff   96 Sep 29 16:24 .
-rw-r--r--  1 ning  staff  104 Sep 24 23:44 pyvenv.cfg      ← 目录里唯一的文件
```
`pyvenv.cfg` 内容：
```
home = /Library/Developer/CommandLineTools/usr/bin
include-system-site-packages = false
version = 3.9.6
```
**没有 `bin/`、没有 `lib/`、没有 `site-packages/`** → 这个 venv 无法激活、无法安装、无法使用。它只是一个残留的配置文件。

### 3.3 版本锁定文件：**完全不存在**

搜索命令与结果：

```
find /Users/ning/Desktop/源文件/biren -maxdepth 4 -type f \
  \( -name "requirements*.txt" -o -name "environment*.yml" -o -name "environment*.yaml" \
     -o -name "pyproject.toml" -o -name "setup.py" -o -name "Pipfile*" \
     -o -name "conda*.yml" -o -name "*.lock" \) -not -path "*/.git/*"
→ 唯一命中：/Users/ning/Desktop/源文件/biren/vllm_src/extracted/vllm_tools/requirements.txt（与本项目无关）

git log --all --pretty=format: --name-only --diff-filter=A | grep -iE "requirement|environment|pyproject|setup\.py|Pipfile|conda|\.lock|Dockerfile|docker"
→ 只匹配到文件名里含 "environment" 的源码（multiuser_simulation_environment.py / fd_mu_environment.py）
→ 仓库 33 个 commit（2026-05-19 f3518f0 "Initial import" → 2026-10-24 d93258d）的历史中，
   从未提交过任何依赖清单、lockfile 或 Dockerfile。

grep -rn "torch==|torch>=|pytorch" --include="*.md" --include="*.txt" --include="*.sh" --include="*.py" .
→ 0 命中。torch 版本在整个仓库里从未被记录。
```

### 3.4 能找到的最接近"版本锁定"的东西（都在归档里，都是文档级）

**(a) `_archive_20261018/sidetrack_tvt_20261024/experiments/wcl_cpu/download_bootstrap.py:12-23`** —— 一个硬编码的 `REQS` 字符串，用于在联网工作站下载 wheel 再搬到 Xeon：

```
目标平台：Python 3.10（cp310），manylinux2014/2_17/2_28/2010/1_x86_64      (:24)
numpy==1.26.4  scipy==1.14.1  matplotlib==3.10.8  h5py==3.11.0
importlib-resources==6.4.5  absl-py==2.1.0  astunparse==1.6.3  flatbuffers==24.3.25
gast==0.4.0  google-pasta==0.2.0  libclang==18.1.1  ml-dtypes==0.3.2  opt-einsum==3.3.0
protobuf==4.25.3  setuptools==75.1.0  six==1.16.0  termcolor==2.4.0  typing-extensions==4.12.2
wrapt==1.14.1  tensorflow-io-gcs-filesystem==0.37.1  grpcio==1.66.2  tensorboard==2.15.2
tensorflow-estimator==2.15.0  keras==2.15.0  sionna==1.1.0  wheel==0.44.0
packaging==24.1  contourpy==1.3.0  cycler==0.12.1  fonttools==4.54.1  kiwisolver==1.4.7
pillow==11.0.0  pyparsing==3.2.0  python-dateutil==2.9.0.post0  zipp==3.20.2
requests==2.32.3  charset-normalizer==3.4.0  idna==3.10  urllib3==2.2.3  certifi==2024.8.30
markdown==3.7  werkzeug==3.0.4  markupsafe==2.1.5  tensorboard-data-server==0.7.2
google-auth-oauthlib==1.2.1  google-auth==2.35.0  requests-oauthlib==2.0.0  oauthlib==3.2.2
cachetools==5.5.0  pyasn1-modules==0.4.1  pyasn1==0.6.1  rsa==4.9
```
⚠️ **`tensorflow` 本体不在这个列表里**（只有 `tensorflow-estimator` / `tensorflow-io-gcs-filesystem` / `tensorboard`），尽管 PROTOCOL.md 与 REPRODUCIBILITY.md 都写 TF 2.15.1。
⚠️ **`torch` 不在这个列表里** —— 而主线每个脚本都 `import torch`（`cdl_a_channel.py:9`、`ai/run_k8_d3_softao_average.py:12`、`classical/soft_joint_ao_optimizer.py` 等）。这份清单只覆盖 TF-only 的支线，**不覆盖产生 AO 结果的主线**。

**(b) `_archive_20261018/sidetrack_tvt_20261024/experiments/wcl_cpu/PROTOCOL.md:10`**
> *"Pinned Sionna 1.1.0/TensorFlow 2.15.1 on CPU, independent CDL-A snapshots. Nt=128, Nr=4, K=8, Nrf=32, d=4, fc=3.5 GHz, delay spread=30 ns, zero velocity, one zero-frequency bin, per-link normalization."*

**(c) `_archive_20261018/sidetrack_tvt_20261024/wcl/REPRODUCIBILITY.md:10`**
> *"`generate_cdla_tf.py` (Sionna 1.1.0 / TF 2.15.1, CPU), script sha `8e0d403d...`"*
同文件 `## Regeneration commands` 段给出完整重跑命令，并注明 **"Xeon host, container `mix_sionna_cpu`, workdir `/work/wcl`"**。

**(d) commit `e63d831`（2026-10-24）提交信息**
> *"The server container runs Sionna 1.1.0 (TF-only), which broke live CDL-A sampling in two ways..."*
> *"Verified on the server: classical/compare_hybrid_svd_gmd_ucd.py now runs end-to-end (K=8, Nt=128, Nrf=32, d=3, CDL-A, perfect CSI)"*

**(e) 运行环境坐标**
- `tools/collect_mainline.py:32-34`：`SSH = ["ssh", "-i", "~/.ssh/ati_cluster", "-p", "30001", "ubuntu@222.95.84.251"]`，`CONTAINER = "mix_sionna_cpu"`，`REMOTE_DIR = "/work/mainline"`
- `tools/collect_generalization.py:27-29`：同一主机/容器，`REMOTE_DIR = "/work/mainline/generalization"`
- `results_generalization/REPORT_generalization.md:4`：*"Outputs: `/work/mainline/generalization/<config>/` inside container `mix_sionna_cpu` on 222.95.84.251"*
- `results_generalization/run_gen_sweep.sh:5,41`：`ROOT=/work/mainline/generalization`，`cd /work/wcl && OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 NUMEXPR_NUM_THREADS=6 TF_CPP_MIN_LOG_LEVEL=3 python3 classical/compare_hybrid_svd_gmd_ucd.py ...`
- `mainline_rates_perfect/launch_shards.sh`：20 shards × 5 channels，`OMP_NUM_THREADS=4`，seed `20260706 + s*100000`

**(f) Python 小版本的物证**（`.pyc` 文件，均在归档内）：
- `cpython-310.pyc` ×35 → 全部位于 `_archive_20261018/sidetrack_tvt_20261024/experiments/analytic_threshold/server_output*/analytic_threshold/scripts/__pycache__/` ⇒ **服务器容器 = Python 3.10**（与 download_bootstrap.py 的 cp310 一致）
- `cpython-312.pyc` ×60 → 位于 `_archive_20261018/bulk/{patent,modular_ui,photo}/__pycache__/` 等 ⇒ **本地开发机 = Python 3.12**
- `git ls-files | grep -c pycache` → **0**（pyc 未被 git 跟踪，`.gitignore:2-3` 排除）
- 本机 `python3` 是 **3.9.6** ⇒ 与上述两者都不匹配

### 3.5 代码完整性哈希：**已记录且已验证通过** ✅

`results_generalization/REPORT_generalization.md:273-280` 与 `tools/report_generalization.py:432-439` 记录了三个核心文件的 sha256。我用 `shasum -a 256` 对**工作树**和 `git show HEAD:<file>` **分别重算**，六个值全部逐字符吻合：

```
9ab7b2769e9b7fc4a1d4632762f3cd198f6e5c658c2b1de89e884cdaa239abad  classical/compare_hybrid_svd_gmd_ucd.py   ✅
80b07d73ffde49d9df97cd81714b2fc0c0ab8cc8aa6873dbb76a2a11ba44b860  classical/multiuser_simulation_environment.py  ✅
dd489b8602aa2a67550815521ae40832d3964b0a47419b5580d955798503d1b8  classical/channel_model.py                ✅
```
这是本仓库可复现性做得最好的部分：算法代码未被改动，且可独立验证。

### 3.6 结论：要复现实验需要装什么

**A. 主线（AO + 混合预编码对比，即 TWC 论文的主要实验）—— 需要但当前完全缺失：**

| 依赖 | 版本 | 依据 | 本机状态 |
|---|---|---|---|
| Python | **3.10**（容器实测） | `.pyc` = cpython-310；`download_bootstrap.py:24` cp310 | ❌ 本机 3.9.6 |
| **sionna** | **1.1.0** | `download_bootstrap.py:17`；`PROTOCOL.md:10`；`REPRODUCIBILITY.md:10`；commit `e63d831` | ❌ 缺失 |
| **tensorflow** | **2.15.1**（CPU 即可） | `PROTOCOL.md:10`；`REPRODUCIBILITY.md:10`；keras==2.15.0 / tf-estimator==2.15.0 / tensorboard==2.15.2 三件套佐证 | ❌ 缺失，且**不在 REQS 清单里** |
| **torch** | **未锁定**（≥2.x；CPU 可跑，但归档的 d4 100 信道跑在 `device: cuda`） | `ai/run_k8_d3_softao_average.py:109` 默认 `cuda if available else cpu`；`letter_k8_d4_.../k8_d4_64qam_perfect_avg100_progress.json` → `"device": "cuda"` | ❌ 缺失，且**全仓库无版本记录** |
| numpy | 1.26.4（容器） | `download_bootstrap.py:12` | ⚠️ 本机 2.0.2（大版本不同） |
| scipy | 1.14.1 | 同上 | ⚠️ 本机 1.13.1 |
| matplotlib | 3.10.8 | 同上 | ⚠️ 本机 3.9.4 |
| pytest | 未锁定 | `tests/` 下 8 个测试文件 | ❌ 缺失 |

**B. 支线分析脚本（`_archive_20261018/sidetrack_tvt_20261024/experiments/gen_sweep/*.py`）—— 本机已可直接跑：**
`per_stream_eps.py:17` 明确 *"Only numpy/scipy"*；`imperfect_csi*.json` 里记录的 `data` 路径是 `/Users/ning/Desktop/源文件/biren/mix_precode/paper/wcl/data/final_results.npz`，证明**这批分析当时就是在这台 Mac 上跑的**，只需 numpy + scipy（本机均有）。⚠️ 但路径已失效：`paper/wcl/` 已被 commit `8484f8a` 归档到 `_archive_20261018/sidetrack_tvt_20261024/wcl/`。

**C. 明确的可复现性缺口**：
> **仓库内不存在任何机器可读的依赖锁定文件**（无 requirements.txt / environment.yml / pyproject.toml / setup.py / Pipfile / poetry.lock / conda-lock.yml / Dockerfile），git 全部 33 个 commit 的历史中也从未有过。唯一的版本信息散落在 3 个归档 Markdown/Python 文件的**注释与字符串常量**里，且**互相不完整**（REQS 缺 tensorflow 与 torch；PROTOCOL 只有 sionna/TF；commit message 只有 sionna）。**torch 版本在任何地方都没有被记录过。**

---

## ④ AO 实验脚本与产物清单

### 4.1 四个脚本各自的产出与默认输出目录

#### (1) `ai/run_k8_d3_softao_average.py`（1176 行）—— 主力：多信道平均对比曲线

| 项 | 值 | 行号 |
|---|---|---|
| `--out-dir` 默认 | **`ai/results/letter_k8_d3_softao_avg`** | `:44` |
| `--model-dir` 默认 | **`ai/results/letter_k8_d3_threshold_model`**（AI 阈值 checkpoint，必需） | `:45`, `:702-706` |
| 几何（硬编码） | K=8, Nt=128, Nr=4, Nrf=32, `channel_type="cdl-a"`, bits=6 | `:692-700`, `:1078-1083` |
| 其他默认 | `--mode perfect`(`:51`)、`d=3`(`:52`)、`seed 20260706`(`:66`)、SNR 5→45 步长 5(`:67-69`)、`--num-channels 8`(`:63`)、AO: outer 1 / digital 10 / analog 5 / lr 0.03 / 0.01(`:84-88`) | |
| 文件名 stem | `k8_d{d}_64qam_{mode}_avg{N}` | `:708` |
| 产出 | `{stem}_raw.csv`（逐信道逐 SNR，`--checkpoint-every` 增量落盘）、`{stem}.csv`（跨信道平均 + std/sem/ci95）、`{stem}.png`（dpi=600）、`{stem}.pdf`、`{stem}_meta.json`、`{stem}_progress.json`（断点续跑签名） | `:709-714`, `:494-503`, `:514-519`, `:673-674`, `:1029-1046`, `:1068-1074`, `:1075-1160` |
| **raw csv 列（17 列）** | `channel_index, snr_db, svd, gmd, ucd, rzf, ai_threshold, soft_ao, soft_ao_gain_over_ai_threshold, gaussian_upper_bound, predicted_threshold_db, effective_threshold_db, soft_ao_accepted, acceptance_num_channel_samples, acceptance_validation_gain, acceptance_validation_gain_sem, acceptance_validation_lower_bound` | `:994-1018` |
| avg csv 列 | 上述每个量 × {mean, std, sem, ci95} = 52 列 | `:444-491`, `:1047-1068` |
| AO 调用点 | `optimize_soft_joint_ao(...)`，只取 `ao_result.optimized_f_rf` / `.optimized_f_bb` | `:901-924`, `:929-930`, `:959-960`, `:969-970` |
| 接受/回退规则 | 独立 acceptance batch 上的成对 hard-GMI 增益下置信界 ≥ margin 才接受 AO，否则回退到 SVD/UCD 初始化 | `:1129-1138`（写进 meta.json） |

#### (2) `ai/run_k8_d3_softao_ablation.py`（约 265 行）—— AO 初始化消融

| 项 | 值 | 行号 |
|---|---|---|
| `--out-dir` 默认 | **`ai/results/letter_k8_d3_softao_ablation`** | `:33` |
| `--model-dir` 默认 | `ai/results/letter_k8_d3_threshold_model` | `:34` |
| 其他默认 | `--snr-db 10 25 40`(`:40`)、`--num-channels 8`(`:41`)、`seed 20260706`(`:42`)、AO outer 1/digital 10/analog 5(`:45-47`) | |
| 产出 | `k8_d3_64qam_softao_ablation_raw.csv`、`_summary.csv`、`.png`、`.pdf`、`_meta.json` | `:249-259`, `:114-115`, `:58-64` |
| raw csv 列（13） | `channel_index, snr_db, predicted_threshold_db, ai_strategy, oracle_strategy, svd, ucd, ai_switch, oracle_switch, ao_svd, ao_ucd, ao_ai, ao_oracle` | 实测归档文件表头 |
| 逻辑 | 对 4 种初始化（svd / ucd / ai 预测 / oracle）各跑一次 AO，比较 AI 阈值选择 vs 事后最优 | `:198-225` |
| 复用 | 从 `ai.run_k8_d3_softao_average` 导入 `EVAL_LABELING`、`build_threshold_engine`、`build_threshold_from_design_channels` | `:19-23` |

#### (3) `ai/plot_k2_ai_softao_single_combined.py`（约 705 行）—— 单信道 K=2 合并图

| 项 | 值 | 行号 |
|---|---|---|
| `--dataset` 默认 | **`classical/results/channel_pool_248_mainline_v2_threshold/pool248_mainline_v2_thr_dataset.npz`** ⚠️ 路径已失效 | `:44-48` |
| `--model-dir` 默认 | **`ai/results/per_config_pool248_mainline_v2`** ⚠️ 路径已失效 | `:49-53` |
| `--out` 默认 | **`ai/results/k2_ai_softao_combined_5to45_step2p5.png`** | `:59-63` |
| 其他默认 | `--config-id 0`(`:64`)、`--channel-type cdl-a`(`:70`)、`--mode perfect`(`:71`)、SNR 5→45 步长 2.5(`:80-82`)、AO **outer 5 / digital 80 / analog 40**(`:85-87`)、`seed 20260327`(`:78`) | |
| 产出 | `<out>.png`（dpi=260, `:403`）、同名 `.csv`（8 列：`snr_db, svd, gmd, ucd, ai_threshold, soft_ao, gaussian_upper_bound, predicted_threshold_db`）、`<stem>_meta.json` | `:643-660`, `:644`, `:661-700` |
| 特点 | 从**存档 npz 数据集**取单条信道（不是现场采样），`--reuse-csv/--reuse-meta` 可跳过重算 | `:95-96` |
| AO 调用点 | `optimize_soft_joint_ao(...)` | `:592` |

#### (4) `ai/run_k8_d4_paper_experiments.py`（167 行）—— **编排器，本身不做实验**

| 项 | 值 | 行号 |
|---|---|---|
| 作用 | `subprocess.run` 调 `ai/run_k8_d3_softao_average.py` 两次（perfect + mmse_fullcov），再调两个绘图脚本 | `:10-12`, `:58-60`, `:152-163` |
| `--model-dir` 默认 | `ai/results/letter_k8_d4_threshold_model_1000` | `:26-30` |
| `--perfect-out-dir` 默认 | **`ai/results/letter_k8_d4_softao_avg100_model1000_gray_ao15_d3_a1`** | `:31-35` |
| `--mmse-out-dir` 默认 | **`ai/results/letter_k8_d4_softao_avg100_model1000_gray_ao15_d3_a1_mmse_fullcov`** | `:36-42` |
| 其他默认 | `--mode both`(`:19-23`)、`--num-channels 100`(`:24`)、`--seed 20260706`(`:25`)、`--checkpoint-every 1`(`:44`)、`--overwrite`(`:45-49`)、`--skip-paper-figures`(`:50-54`) | |
| 透传给 runner 的关键参数 | `d=4`、SNR 5→40 步长 5、`--threshold-feature-schema legacy_unwhitened`、`--allow-legacy-checkpoint`、**AO outer 15 / digital 3 / analog 1 / init-temp 1**、train 32×1、eval 128×2、accept 32×1 posterior 4 z=1.96、pilot 128、cov 2048、`--resume`（或 `--overwrite`） | `:68-125` |
| 期望的结果 csv 名 | `{out_dir}/k8_d4_64qam_{mode}_avg{num_channels}.csv` | `:131-132` |
| ⚠️ **外部依赖缺失** | `letter/scripts/generate_k8_d4_standard_fig.py`、`letter/scripts/generate_k8_d4_lmmse_fig.py` | `:11-12` |

### 4.2 产出是否已存在

#### `ai/results/` —— **不存在**

```
$ ls -la ai/results
ls: ai/results: No such file or directory
$ ls -la ai/          # 只有 config_pools/ 与 10 个 .py，无 results/
$ find . -type d -name "results*" -not -path "./_archive*"
./results_generalization                       ← 唯一一个
```
原因：`.gitignore:23-31` 排除 `/ai/results/`、`/classical/results/`、`/results/`、`*.pt`；commit `1d31dcd` *"chore: clean repo for public sharing — source only, artifacts/personal out"* 与 `8484f8a` 把产物移出活跃树。

#### 活跃树里**确实存在**的结果（但**不含 AO**）

**`results_generalization/`**（mtime 2026-10-24 23:33，13 个配置目录 + 汇总）：

```
results_generalization/
├── REPORT_generalization.md                     27,017 B  2026-10-24 23:36
├── generalization_summary.json                  28,654 B  2026-10-24 23:33
├── summary.tsv                                   1,126 B  2026-10-24 23:28   ← 13 行，全部 rc=0
├── sweep_driver.log / sweep_driver2.log          4,072 / 881 B
├── run_gen_sweep.sh / run_gen_sweep2.sh / wait_then_sweep2.sh   3,826 / 2,345 / 565 B
└── <13 个配置目录>，每个含 4 个文件：
      run.log                                     ~22 KB
      多用户混合SVD_GMD_UCD对比_*.csv              4.5–5.6 KB
      多用户混合SVD_GMD_UCD对比_*.png              ~105–131 KB
      多用户混合SVD_GMD_UCD对比_*_ber.png          ~96–109 KB
```
13 个配置（`summary.tsv` 实测，全部 `rc=0`，墙钟 456–1664 s）：`base_cdla_k8_nt128_nrf32_d4_64qam`、`mod16_*`、`mod256_*`、`d2_*`、`d3_*`、`k4_cdla_nt64_nrf16_d4_64qam`、`k4_cdla_nt128_nrf16_d4_64qam`、`rayleigh_k8_nt128_*`、`cdlc_k8_nt128_*`、`poolgeom_{rayleigh,cdlc,cdla}_k8_nt64_*`、`array256_cdla_k8_nt256_nrf32_d4_64qam`。

CSV 表头（实测 `base_cdla_.../*.csv`）：
```
snr_db, svd, gmd, ucd, gaussian_ub, gap_to_gaussian_ub, gain_gmd_vs_svd, gain_ucd_vs_svd,
gain_ucd_vs_gmd, svd_ber, gmd_ber, ucd_ber, svd_leakage, gmd_leakage, ucd_leakage,
svd_triangular_residual, gmd_triangular_residual, ucd_triangular_residual,
svd_diag_cv, gmd_diag_cv, ucd_diag_cv
```
→ **21 列里没有任何 `soft_ao` / `ai_threshold` 列。**

**`mainline_rates_perfect/rates_perfect/{d3,d4}/`**（mtime 2026-10-24 20:28）：
```
d3/  merged_20shards_100ch.csv 10,280 B | merged_d3_rate.{png 201,291 B, pdf 25,294 B}
     merged_d3_ber.{png 183,633 B, pdf 15,638 B} | stats_d3.txt 2,769 B
d4/  merged_20shards_100ch.csv 10,473 B | merged_d4_rate.{png 221,355 B, pdf 25,876 B}
     merged_d4_ber.{png 182,261 B, pdf 15,638 B} | stats_d4.txt 2,769 B
```
CSV 表头 42 列：`snr_db, {svd,gmd,ucd,gaussian_ub,gap_to_gaussian_ub,gain_*}×{mean,__std_across_shards}, {svd,gmd,ucd}_{ber,leakage,triangular_residual,diag_cv}×2, gap_to_gaussian_ub_from_means, best_branch` → **同样没有 AO 列**。
生成方式：`launch_shards.sh`（20 shard × 5 信道，seed `20260706 + s*100000`）→ `merge_shards.py`。

#### AO 产物：**存在，但全部在 `_archive_20261018/bulk/ai_results/`（49 个条目）**

**✅ 已完成的 "AO vs SVD/GMD/UCD/RZF/AI-threshold/Gaussian-UB" 对比曲线数据（最重要）**：

| 目录 | 文件（大小，mtime） |
|---|---|
| `_archive_20261018/bulk/ai_results/letter_k8_d4_softao_avg100_model1000_gray_ao15_d3_a1/` | `k8_d4_64qam_perfect_avg100_raw.csv` **177,149 B**（801 行 = 表头 + **800 行 = 100 信道 × 8 SNR**）<br>`k8_d4_64qam_perfect_avg100.csv` 7,678 B（52 列聚合）<br>`k8_d4_64qam_perfect_avg100.png` 252,797 B / `.pdf` 22,312 B<br>`k8_d4_64qam_perfect_avg100_meta.json` 10,173 B<br>`k8_d4_64qam_perfect_avg100_progress.json` 1,474 B<br>全部 **2026-07-22 22:15** |
| `_archive_20261018/bulk/ai_results/letter_k8_d4_softao_avg100_model1000_gray_ao15_d3_a1_mmse_fullcov/` | 同构一套，`raw.csv` **191,790 B**，`.png` 261,812 B，全部 **2026-07-23 14:08** |

`progress.json` 实测内容（关键字段）：
```json
{ "status": "complete", "completed_rows": 800, "expected_rows": 800,
  "signature": { "model_dir": "ai\\results\\letter_k8_d4_threshold_model_1000",
    "allow_legacy_checkpoint": true, "mode": "perfect", "num_streams_per_user": 4,
    "threshold_feature_schema": "legacy_unwhitened", "num_channels": 100, "seed": 20260706,
    "snr_start_db": 5.0, "snr_stop_db": 40.0, "snr_step_db": 5.0,
    "ao_outer_iterations": 15, "ao_digital_steps": 3, "ao_analog_steps": 1,
    "ao_digital_lr": 0.03, "ao_analog_lr": 0.01, "ao_initial_temperature": 1.0,
    "device": "cuda", "runner_version": "k8_paper_avg_v5_gray" } }
```
→ 与 `ai/run_k8_d4_paper_experiments.py:68-125` 构造的命令**逐项一致**，可确认这批数据就是该编排器产出的。
→ `"device": "cuda"` 且 `"model_dir"` 是 Windows 反斜杠路径 ⇒ **这批 AO 数据既不是在当前 Mac、也不是在 `mix_sionna_cpu` 容器里跑的，而是在一台 CUDA + Windows 路径习惯的机器上跑的**（第三套环境，无任何记录）。

**其他 AO 相关归档产物**：

| 路径 | 内容 | mtime |
|---|---|---|
| `_archive_20261018/bulk/ai_results/letter_k8_d3_softao_avg/` | `k8_d3_64qam_perfect_avg8{_raw.csv 8,712 B, .csv 2,222 B, .png 201,902 B, .pdf 20,399 B, _meta.json 550 B}` + `perfect_run.log` 5,812 B + `perfect_run.err.log` 0 B。**raw csv 只有 9 列**（`channel_index, snr_db, svd, gmd, ucd, ai_threshold, soft_ao, gaussian_upper_bound, predicted_threshold_db`）→ **schema 比当前 runner 旧**（无 rzf / 无 acceptance 列）。meta 显示 `num_channels: 8`、`ao_outer_iterations: 1`、SNR 5→45 步长 5 | 2026-07-02 00:07 |
| `_archive_20261018/bulk/ai_results/letter_k8_d3_softao_ablation/` | `k8_d3_64qam_softao_ablation{_raw.csv 3,747 B, _summary.csv 980 B, .png 101,942 B, .pdf 16,109 B, _meta.json 556 B}` | 2026-07-11 14:56 |
| `_archive_20261018/bulk/ai_results/letter_k8_d3_softao_ablation_smoke/` | 同构 smoke 版 | 2026-07-11 14:53 |
| `_archive_20261018/bulk/ai_results/letter_k8_d3_threshold_model/` | `config_0_model.pt` **109,965 B**、`config_0_metrics.json` 952 B、`per_config_summary.json` 1,020 B ← runner 的 `--model-dir` | 2026-07-01 23:56 |
| `_archive_20261018/bulk/ai_results/letter_k8_d4_threshold_model_1000/` | `config_0_model.pt` **408,397 B**、`config_0_metrics.json`、`per_config_summary.json` ← d4 编排器的 `--model-dir` | 2026-07-11 18:03 |
| `_archive_20261018/bulk/ai_results/letter_k8_d4_threshold_model/` | `config_0_model.pt` + metrics | 2026-07-11 15:41 |
| `_archive_20261018/bulk/ai_results/letter_k8_d4_softao_avg/`、`..._avg_seed20260721/`、`..._avg_margin2/`、`..._avg_model1000/`、`..._avg_model1000_mmse_fullcov/`、`..._avg_model1000_corrected_seed20260801/`（**空目录**）、`..._avg100_model1000/`、`..._avg100_model1000_gray/`、`..._avg100_model1000_gray_mmse_fullcov/`、`..._avg100_model1000_mmse_fullcov/` | 9 个历史/中间版本 | 2026-07-11 ~ 07-22 |
| `_archive_20261018/bulk/ai_results/k{2,4}[_mmse]_ai_softao_combined_5to45_step2p5.{csv,png}` + `_meta.json` | `plot_k2_ai_softao_single_combined.py` 的 4 组产出（k2 2,096 B csv / 228,762 B png；k2_mmse；k4；k4_mmse） | 2026-05-29 ~ 06-14 |
| `_archive_20261018/bulk/ai_results/{per_config_pool248_mainline_v2, per_config_poolv2_3x1000, svd_ucd_threshold_*, approach_comparison, validation_k8_d4_*, smoke_*}` | 阈值模型训练与验证产物 | 2026-05 ~ 07 |
| `_archive_20261018/bulk/results/letter_k8_d3_threshold/`、`letter_k8_d4_threshold/`、`letter_k8_d4_threshold_1000/` | 阈值标签数据集 npz（`letter_k8_d4_1000_dataset.npz` 1.75 MB 等） | 2026-07 |

**格式盘点**：csv ✅、json ✅、png ✅、pdf ✅、pt（模型权重）✅、**npz（AO 结果）❌ 无**。

---

## ⑤ AO 收敛曲线是否可得

# **答：否。**

### 5.1 依据（逐条）

**(1) 收敛信息在内存里是存在的**，`classical/soft_joint_ao_optimizer.py`：

| 字段 | 定义 | 语义 | 行号 |
|---|---|---|---|
| `SoftJointAOResult.history: list[float]` | `:55` | **每个 outer 迭代结束后的选择温度目标值**（soft-rate 均值）。`:811-812` 用 baseline 速率初始化第 0 项，`:922-929` 每轮 append。长度 = `outer_iterations + 1` | `:55, :811-812, :922-929, :981, :1085, :1121` |
| `SoftJointAOResult.training_temperature_history: list[float]` | `:56` | 退火温度序列 | `:743-758, :813-817, :1122` |
| `SoftJointAOResult.debug_rows: list[dict[str,float]]` | `:57` | **每个 inner step 的完整轨迹**，仅当 `debug=True` 时填充 | `:57, :818, :846-859, :903-920, :983, :1087, :1123` |

`debug_rows` 的字段（实测源码）：

- 数字域相位 `phase = 0.0`（`:847-859`）：`phase, outer_iter, inner_iter, temperature, rate, loss, grad_norm, grad_abs_max, step_delta_norm`
- 模拟域相位 `phase = 1.0`（`:904-920`）：上述 9 项 + `pre_eval_rate, post_eval_rate, f_rf_step_delta, f_bb_step_delta`

这两个字段足以画出 TWC 级别的收敛图（objective vs iteration、grad norm vs iteration、step size vs iteration、数字/模拟交替块结构）。

**(2) `debug` 默认关闭**：`optimize_soft_joint_ao(..., debug: bool = False, ...)` — `classical/soft_joint_ao_optimizer.py:1008`，透传到 `:1108`。

**(3) 没有任何 runner 打开它，也没有任何 runner 读取 `history` / `debug_rows`**：

```
$ grep -n "history\|debug" ai/run_k8_d3_softao_average.py ai/run_k8_d3_softao_ablation.py \
                          ai/plot_k2_ai_softao_single_combined.py ai/run_k8_d4_paper_experiments.py
（零输出）
```
四个 AO 调用点全部只消费 `optimized_f_rf` / `optimized_f_bb`：
- `ai/run_k8_d3_softao_average.py:901-924`（调用）→ `:929-930`、`:959-960`、`:969-970`（仅取 precoder）
- `ai/run_k8_d3_softao_ablation.py:203-225`（调用，**未传 `debug`**）
- `ai/plot_k2_ai_softao_single_combined.py:592`（调用）
- `ai/run_k8_d4_paper_experiments.py` 不直接调 AO（只 subprocess）

**(4) 全仓库唯一的 `debug_rows` 消费者是一个单元测试**：
`tests/test_k8_designed_chain_pipeline.py:357` 传 `debug=True`，`:361-363` 断言
`digital_rows = [row for row in result.debug_rows if row["phase"] == 0.0]`；`len == 1`；`step_delta_norm > 1e-8`。
→ 只验证接口可用，**不落盘、不绘图**。

**(5) 落盘的 meta.json 只记录 AO 超参，不记录轨迹**：
`ai/run_k8_d3_softao_average.py:1100-1107` 写入 `ao_outer_iterations / ao_digital_steps / ao_analog_steps / ao_digital_lr / ao_analog_lr / ao_initial_temperature / ao_final_temperature / ao_selection_temperature`；`:1108` 写 `device`。**没有 history、没有 debug_rows、没有 per-iteration 任何东西。**

**(6) 归档产物里没有任何迭代轴**（逐个实测表头）：
- `letter_k8_d4_.../k8_d4_64qam_perfect_avg100_raw.csv` → 17 列，索引只有 `(channel_index, snr_db)`
- `letter_k8_d3_softao_avg/k8_d3_64qam_perfect_avg8_raw.csv` → 9 列，同上
- `letter_k8_d3_softao_ablation/k8_d3_64qam_softao_ablation_raw.csv` → 13 列，同上
- 全仓库 `grep -rn "iteration" --include="*.csv"` 类的迭代列：**未找到**

**结论：磁盘上不存在任何可以还原 "目标值 vs 迭代" 曲线的文件。要出这张图必须重跑。**

### 5.2 需要在哪儿加几行才能记录（只给位置与方案，未改任何代码）

> 三种方案，按侵入性从小到大。全部复用已有的 `write_json`（`ai/run_k8_d3_softao_average.py:514-519`）和 `write_csv`（`:494-503`）两个原子写盘 helper。

**方案 A —— 最小改动（约 5 行，改 1 个文件）**
1. `ai/run_k8_d3_softao_average.py:901-924` 的 `optimize_soft_joint_ao(...)` 调用里加一个实参 `debug=True`（放在 `:923` 的 `return_best_selection=True` 旁边）。
2. 紧接着在 `:924` 之后插入一次落盘：把 `ao_result.history`、`ao_result.training_temperature_history`、`ao_result.debug_rows` 三个对象组成 dict，用现成的 `write_json(...)` 写到 `out_dir / f"{stem}_ao_convergence_ch{channel_idx}_snr{int(snr_db)}.json"`。
3. 建议同时在 `parse_args()`（`:40-110` 区间）加一个 `--ao-convergence-trace` 开关（`action="store_true"`），只在需要出图时打开，避免 800 行的正式跑批被拖慢/撑大。
- **体量估算**：d4 论文配置下 `debug_rows` 每 (channel, SNR) 有 `15×(3+1) = 60` 行，× 800 组 = 48,000 行 ≈ 8–12 MB JSON。可接受，但建议改成 JSONL 或只对少数信道开启。
- **工作量**：**0.5 小时编码 + 需要重跑实验**（重跑成本见下）。

**方案 B —— 面向 TWC 出图（约 10–15 行，改 1 个文件）**
在方案 A 的基础上，把轨迹聚合成两张表而不是每信道一个 json：
- `out_dir / f"{stem}_ao_history.csv"`，列 `channel_index, snr_db, outer_iter, selection_rate, temperature` ← 直接来自 `ao_result.history` + `training_temperature_history`（`soft_joint_ao_optimizer.py:981-982`）
- `out_dir / f"{stem}_ao_inner_trace.csv`，列 `channel_index, snr_db, phase, outer_iter, inner_iter, temperature, rate, loss, grad_norm, grad_abs_max, step_delta_norm, pre_eval_rate, post_eval_rate, f_rf_step_delta, f_bb_step_delta` ← 直接来自 `debug_rows`
然后在 `plot_average()`（`:673-674` 附近，`:711-712` 定义输出名）旁边加一个 `plot_convergence()`，画 mean ± sem 的 objective-vs-iteration（跨信道聚合，与 `average_rows()` `:444-491` 同样的 CI 口径）。
- **工作量**：**2–3 小时**（含绘图与灰度/色盲安全配色）。

**方案 C —— 零侵入，不动生产流水线（约 40 行，新建 1 个脚本）**
仿照 `tests/test_k8_designed_chain_pipeline.py:338-363`，写一个独立脚本：
`MultiUserSimulationEnvironment(8,128,4,32,d,"cdl-a")` → 取 1 条信道（`np.random.seed(20260706)`）→ 构造 `initial_strategy/initial_f_rf/initial_f_bb` → `optimize_soft_joint_ao(..., outer_iterations=15, digital_steps=3, analog_steps=1, debug=True)` → 直接把 `history` / `debug_rows` 画成图。
- **优点**：不改任何现有文件，跑一次只要几分钟（1 信道 × 3 个 SNR），可立即产出 TWC 的收敛图。
- **缺点**：与 100 信道的正式结果不是同一批信道，需在图注中说明是"代表性单信道"。
- **工作量**：**1–2 小时**。

**⚠️ 写进论文前必须注意的两个语义陷阱**（来自 `classical/soft_joint_ao_optimizer.py` 实读）：
1. `history` 记录的是 **`selection_temperature`** 下的目标值（`:922-927`），而 inner step 优化的是 **`train_temperature`** 下的目标值（`:824-828`、`:869-874`）。两者只有在 `--ao-initial-temperature == --ao-selection-temperature` 时才是同一个量。默认（`:89, :91` 都是 1.0）与 d4 编排器（`run_k8_d4_paper_experiments.py:120-121` 传 `--ao-initial-temperature 1`）满足这个条件，但图注仍需写明。
2. `ai/run_k8_d3_softao_average.py:923` 传了 `return_best_selection=True`，对应 `soft_joint_ao_optimizer.py:930-940`：**最终返回的 precoder 是 `history` 上的 argmax，不是最后一次迭代**。收敛曲线必须把这个"选中的那次迭代"标出来，否则读者会以为 AO 单调收敛。

**重跑成本估算**（用于判断优先级）：`results_generalization/summary.tsv` 显示不含 AO 的 SVD/GMD/UCD 对比在 40 信道 × 13 SNR 下需 456–1664 s/配置。含 AO 的 d4 100 信道 × 8 SNR × (15 outer × 4 inner) 在 CUDA 上跑完过（`progress.json` 有 `completed_rows: 800`），本机（3.9.6 + 无 torch + 无 sionna）**目前无法跑**。

---

## ⑥ 投 TWC 前的可复现性缺口清单（按优先级）

### P0 — 阻断级（不补则论文的核心实证无法被第三方复现）

**P0-1 · 依赖清单完全缺失，torch 版本从未被记录**
- **缺什么**：机器可读的 `requirements.txt` / `environment.yml` / `pyproject.toml` / `Dockerfile`。搜索过的路径：`find /Users/ning/Desktop/源文件/biren -maxdepth 4` 全部常见清单文件名（唯一命中是无关的 `vllm_src/extracted/vllm_tools/requirements.txt`）；`git log --all --diff-filter=A --name-only` 全部 33 个 commit（从未提交过）。现有版本信息只散落在 `_archive_20261018/sidetrack_tvt_20261024/experiments/wcl_cpu/download_bootstrap.py:12-23`（缺 tensorflow 与 torch）、`.../wcl_cpu/PROTOCOL.md:10`、`.../wcl/REPRODUCIBILITY.md:10`、commit `e63d831` 的 message 里。
- **在哪补**：新建 `mix_precode/requirements.txt` + `mix_precode/environment.yml`（或 `pyproject.toml`）；若要真正锁死，补一个 `Dockerfile` 复现 `mix_sionna_cpu` 容器。必须写进清单：`python 3.10`、`sionna==1.1.0`、`tensorflow==2.15.1`、`keras==2.15.0`、`numpy==1.26.4`、`scipy==1.14.1`、`matplotlib==3.10.8`、`h5py==3.11.0`、`ml-dtypes==0.3.2`、`protobuf==4.25.3`、`pytest`、以及**需要向原作者/服务器确认的 `torch` 精确版本**。
- **工作量**：**2–4 小时**（含在容器里 `pip freeze` 取真值；若容器已不可达，则需 1–2 天做版本反推 + 冒烟验证）。

**P0-2 · 定义论文 200 条测试集的 CDL-A 信道池 `pool.npz` 已丢失**
- **缺什么**：`channels (1000, 8, 4, 128) complex64` + `prior_channels (2048, 4, 128)` + 三个索引数组，sha256 应为 `69275f6666d4665e24844434f870aade5e7e756f41231359617e240ffe71ca54`。搜索过：全 `/Users/ning/Desktop/源文件/biren` 下 110 个 npz 逐个 shasum 比对（0 命中）、`find -name "pool.npz" -o -name "generation.json"`（0 命中）、`mdfind` Spotlight 全盘（0 命中）、`find /Users/ning/Desktop -maxdepth 6`（0 命中）。`paper/twc_framing/abstract_twc.tex:17,21` 与 `paper/theory_framework/theory_opencl_framework.tex:702,818` 的 headline 数字全部依赖它。
- **在哪补**：两条路。(a) 找回：检查 Xeon 主机 `222.95.84.251` 上容器 `mix_sionna_cpu` 的 `/work/wcl/cdla_main_pool/pool.npz`（`REPRODUCIBILITY.md` 的 Regeneration commands 段就是这个路径），以及 `wcl_results/{main_eval,extra_eval}`。(b) 重生成：`python3 _archive_20261018/sidetrack_tvt_20261024/experiments/wcl_cpu/generate_cdla_tf.py --out cdla_main_pool --count 1000 --prior-links 2048`（Sionna 1.1.0 / TF 2.15.1 / CPU）。**注意 (b) 不保证 bitwise 相同** —— `generate_cdla_tf.py:1-4` 的 docstring 自己就写明 *"do NOT claim bitwise RNG equivalence across Sionna versions"*；即使同版本，也必须把新 `pool_sha256` 与旧的 `69275f66...` 比对，不一致就必须重跑 `evaluate.py`→`collect.py`→`analyze.py` 全链条，`final_results.npz`/`summary.json`/`digest.md` 里的所有数字都会变。
- **工作量**：找回 = **0.5 天**（取决于服务器是否还在）；重生成 + 重跑全链 = **3–5 天**（`evaluate.py --count 1000 --samples 256 --repeats 2 --workers 16`，13 SNR × 3 CSI 模式 × 5 方法）。

**P0-3 · 所有 AO 产物都在被 gitignore 的归档目录里，活跃树的默认路径全部失效**
- **缺什么**：`ai/results/` 目录本身不存在（`ls: ai/results: No such file or directory`）。四个 AO 脚本的默认 `--out-dir` / `--model-dir` / `--dataset` 全部指向它或 `classical/results/`：`ai/run_k8_d3_softao_average.py:44-45`、`ai/run_k8_d3_softao_ablation.py:33-34`、`ai/plot_k2_ai_softao_single_combined.py:47,52,62`、`ai/run_k8_d4_paper_experiments.py:29,34,40`。**开箱即跑必然 FileNotFoundError。** 实际文件在 `_archive_20261018/bulk/ai_results/`（49 条目）与 `_archive_20261018/bulk/results/`（92 条目），而 `.gitignore:23-31,34` 把这些路径全部排除，clone 仓库的人拿不到任何一个字节。
- **在哪补**：三选一。(a) 把 TWC 论文真正引用的那 ~6 个目录（`letter_k8_d4_softao_avg100_model1000_gray_ao15_d3_a1{,_mmse_fullcov}`、`letter_k8_d4_threshold_model_1000`、`letter_k8_d3_softao_ablation`、`letter_k8_d3_threshold_model`）提升为**受版本控制的 data 目录**（如 `mix_precode/data/ao_results/`），并在 `.gitignore` 里为它开白名单例外。(b) 若体积/许可不允许入库，改为发布到 Zenodo/figshare 并在论文 Data Availability 里给 DOI + sha256。(c) 至少在仓库根新增一个 `REPRODUCE.md`，把归档路径 → 默认路径的映射表、以及每个产物的 sha256 写清楚。
- **工作量**：(a) **0.5–1 天**（含 sha256 清单与 `.gitignore` 例外规则）；(b) **1 天**；(c) **2–3 小时**。

---

### P1 — 高危（审稿人极可能追问）

**P1-4 · AO 收敛曲线从未被记录**
- **缺什么**：objective-vs-iteration 数据。依据见 §5.1（`history` / `debug_rows` 存在于 `classical/soft_joint_ao_optimizer.py:55-57, 811-812, 847-859, 904-920, 922-929`，但 `debug` 默认 `False`（`:1008`），四个 runner 零引用，唯一消费者是 `tests/test_k8_designed_chain_pipeline.py:357-363`）。TWC 审稿人对"交替优化"类论文几乎必然要求收敛性证据。
- **在哪补**：见 §5.2 的方案 A / B / C（分别改 `ai/run_k8_d3_softao_average.py:901-924` + `:40-110`；或新建独立脚本）。
- **工作量**：方案 C **1–2 小时**（推荐先做，零风险）；方案 B **2–3 小时编码 + 重跑成本**。

**P1-5 · `ai/run_k8_d4_paper_experiments.py` 依赖树外的 `letter/scripts/`**
- **缺什么**：`:11-12` 硬编码 `ROOT/"letter"/"scripts"/"generate_k8_d4_standard_fig.py"` 与 `generate_k8_d4_lmmse_fig.py`；`:152-163` 在两次 AO 跑批之后无条件调用它们（除非 `--skip-paper-figures`）。`ls letter` → **No such file or directory**（`.gitignore:29` 排除 `/letter/`）。文件仅存于 `_archive_20261018/bulk/letter/scripts/`（同目录还有 `generate_k8_d4_main_gain_fig.py`、`add_rzf_baseline_to_k8_d4_results.py`、`generate_k8_d3_ao_logdet_fig.py`）。
- **在哪补**：把这两个（或全部 5 个）绘图脚本迁回受版本控制的位置（例如 `tools/figures/`），并更新 `:11-12` 的常量；同时把 `_archive_20261018/bulk/letter/main.tex`、`supplement.tex` 里被引用的图路径一并核对。
- **工作量**：**1–2 小时**。

**P1-6 · `full_digital_mu/cdl_a_channel.py` 是缺少 Sionna-1.x 兼容层的旧分叉**
- **缺什么**：commit `e63d831` 只补了根 `cdl_a_channel.py`（`git show --stat` 显示 `1 file changed, 58 insertions(+), 4 deletions(-)`）。分叉文件里：无 `_compat_device_kwarg`（diff 确认根文件 L35-70 在该文件不存在）；`:260` 仍是未修的 `sionna_config.seed = previous_seed`（None-seed bug）；`:373-378` 硬编码 `frequencies=torch.zeros(1, dtype=torch.float32)`、`:270-...` 的 `_torch_channel_samples_to_numpy` 假定 torch 张量 → **在 Sionna ≥1.0 下必崩**。`full_digital_mu/channel_model.py:5-18` 的 `try 裸名 / except 相对导入` 顺序意味着它多数时候会意外命中根文件而不暴露问题 —— 这是一颗定时炸弹。
- **在哪补**：删除 `full_digital_mu/cdl_a_channel.py`，让 `full_digital_mu/channel_model.py:5-18` 统一走根模块（`full_digital_mu/_bootstrap.py:5-14` 已保证仓库根在 `sys.path` 上）；或把根文件的 L35-68 兼容层 + L300-305 None-seed 修复 + L320-347 后端自适应 CIR 转换三处同步移植过去，并加一个跨两个模块的参数一致性测试。
- **工作量**：删除方案 **1 小时**（含回归 `full_digital_mu/` 的 3 个入口）；移植方案 **3–4 小时**。

**P1-7 · 主线 CDL-A 是运行时现场重采样，不与任何哈希过的信道文件绑定**
- **缺什么**：`ai/run_k8_d3_softao_average.py:762-766` 与 `classical/compare_hybrid_svd_gmd_ucd.py:171-178` 都是 `np.random.seed(...)` 之后现场调 `env.generate_user_channels()`；`classical/channel_model.py:88` 每次再从全局 numpy RNG 抽一个 `seed = np.random.randint(0, 2**31-1)` 传给 Sionna。也就是说**可复现性 100% 依赖"全局 numpy 种子 + 调用顺序 + Sionna 版本的 RNG 比特流"三者同时不变**，而 `generate_cdla_tf.py:1-4` 已经明确警告跨 Sionna 版本不保证比特流一致。`results_generalization/REPORT_generalization.md:114` 也承认：driver *"has **no channel-pool option**"*，池配置只能靠"几何 + 信道类型"重现，不加载 `.npz` 快照。meta.json 里也没有 `pool_sha256` 字段（`ai/run_k8_d3_softao_average.py:1075-1160` 全表已核）。
- **在哪补**：给 `classical/compare_hybrid_svd_gmd_ucd.py` 和 `ai/run_k8_d3_softao_average.py` 增加 `--channel-pool <npz>`（复用 `classical/export_channel_pool.py` 的输出格式），优先从池加载、缺失时才现场生成；并在 meta.json / progress.json 里加 `channel_source` 与 `pool_sha256` 两个字段（照抄 `wcl_cpu/collect.py:111` 的 `hashlib.sha256(Path(a.pool).read_bytes()).hexdigest()` 写法）。
- **工作量**：**1–2 天**（含用同一批信道重跑一遍以验证数值一致）。

---

### P2 — 中低危（清理项，建议投稿前一并处理）

**P2-8 · `classical/README.md` 记录了不存在的入口脚本**
- `classical/README.md` 的 "Main entry points" 段落列出 `compare_hybrid_svd_gmd_ao.py`（*"Hybrid comparison entry point for `svd`, `gmd`, and joint `ao`"*）。`ls classical/compare_hybrid_svd_gmd_ao.py` → **No such file or directory**。目录里只有 `compare_hybrid_svd_gmd_ucd.py`（21,362 B）与 `compare_hybrid_gmd_ucd.py`（1,969 B）。
- **补**：删掉该条目，或改为指向 `ai/run_k8_d3_softao_average.py`（AO 现在的实际入口）。**工作量 10 分钟。**

**P2-9 · `ai/compare_all_approaches.py:636` 硬编码 Windows 绝对路径作为默认值**
- `default="C:/Users/27147/Desktop/mix_precode/classical/results/channel_pool_248_mainline_v2_threshold/pool248_mainline_v2_thr_dataset.npz"`。同类问题：`_archive_20261018/bulk/results/channel_pool_248_mainline_v2_threshold/pool248_mainline_v2_thr_dataset.npz` 的 `args_json` 里也存着 `"channel_pool_dir": "classical\\results\\channel_pool_248_mainline_v2_per_user"`（反斜杠）。
- **补**：改为 `Path(__file__).resolve().parents[1] / "classical/results/..."`，或用 `--dataset` 必填。**工作量 20 分钟。**

**P2-10 · 归档 raw CSV 存在 schema 漂移**
- `letter_k8_d3_softao_avg/k8_d3_64qam_perfect_avg8_raw.csv` = **9 列**（无 `rzf`、无 6 个 `acceptance_*` 列、无 `effective_threshold_db`），而当前 runner（`ai/run_k8_d3_softao_average.py:994-1018`）与 `letter_k8_d4_..._avg100_raw.csv` = **17 列**。`runner_version` 字段（`:1084`，值 `k8_paper_avg_v5_gray`，`:36`）是唯一的版本线索，但 d3 那批的 meta.json 里**没有** `runner_version` 键（实测 550 B 的 meta 只有 15 个键）。
- **影响**：任何跨批次汇总脚本（如 `tools/collect_mainline.py`）都必须容错；论文若同时引用 d3 与 d4 两批数据，需说明 `rzf` 基线在 d3 批次里不存在。
- **补**：在归档目录里各放一个 `SCHEMA.md`，或在汇总表里显式标注缺失列为 N/A。**工作量 1 小时。**

**P2-11 · 依赖 Sionna 私有 API**
- `cdl_a_channel.py:282-317` 读写 `sionna_config._py_rng`、`._np_rng`、`._torch_rngs`、`._torch_rngs[device].set_state(...)`，以及 `:309, :314` 触发 `sionna_config.py_rng` / `.np_rng` 属性重建。这些下划线属性不属于 Sionna 公开契约。
- **补**：加一个 `tests/test_sionna_seed_restore.py`，在装好 sionna 的环境里断言这些属性存在且 seed 恢复后连续两次采样结果一致；把 sionna 版本上限写进 P0-1 的清单（`sionna==1.1.0`，不要写 `>=`）。**工作量 1–2 小时。**

**P2-12 · `.venv-surr` 是一个只有 `pyvenv.cfg` 的空壳，会误导读者**
- `/Users/ning/Desktop/源文件/biren/.venv-surr/` 下仅 1 个 104 字节的 `pyvenv.cfg`（`home = /Library/Developer/CommandLineTools/usr/bin`，`version = 3.9.6`），无 `bin/`、无 `lib/`、无 `site-packages/`。任何 `source .venv-surr/bin/activate` 的尝试都会失败。
- **补**：删除该目录，或用 P0-1 的清单真正重建一个 venv 并在 README 里写激活命令。**工作量 15 分钟（删）/ 1 小时（重建）。**

**P2-13 · 本机 Python 与运行环境不匹配**
- 本机 `/usr/bin/python3` = **3.9.6**；容器 = **3.10**（`.pyc` = cpython-310）；本地历史开发 = **3.12**（`.pyc` = cpython-312）。源码大量使用 `X | None` 联合类型语法（如 `cdl_a_channel.py:86-89`），3.9 下需要 `from __future__ import annotations` 才安全 —— 根 `cdl_a_channel.py` **没有**这一行（`full_digital_mu/cdl_a_channel.py:1` 有），所以在本机 3.9.6 上直接 `import cdl_a_channel` 会因 `str | float | int | None` 在函数签名求值时报 `TypeError`（即使 sionna 装上了）。
- **补**：在 P0-1 的清单里把 `python_requires >= 3.10` 写死，并在 README 顶部注明"不要用系统 python3"。**工作量 30 分钟（含验证）。**

---

## 附录 A · 本次审计执行的检索命令（便于复核）

```bash
# 结构与版本
git log --oneline -25 ; git status --short ; git rev-list --count HEAD
git show --stat e63d831 ; git show e63d831

# CDL-A 溯源
grep -rn "cdl_a_channel" --include="*.py" --include="*.md" --include="*.sh" .
grep -rn "channel_model\|ChannelModel" --include="*.py" .
diff <(sed 's/[[:space:]]*$//' cdl_a_channel.py) <(sed 's/[[:space:]]*$//' full_digital_mu/cdl_a_channel.py)

# 信道池
find /Users/ning/Desktop/源文件/biren -type f \( -name "*.npz" -o -name "*.npy" -o -name "*.pt" \
     -o -name "*.pth" -o -name "*.h5" -o -name "*.pkl" \) -not -path "*/.git/*"     # → 110 npz
find ... | while read f; do shasum -a 256 "$f"; done | grep 69275f66...             # → 0 命中
find /Users/ning/Desktop/源文件/biren -name "pool.npz" -o -name "generation.json"   # → 0 命中
mdfind -name "pool.npz" ; find /Users/ning/Desktop -maxdepth 6 -name "pool.npz"     # → 0 命中
python3 -c "import numpy as np; z=np.load('.../final_results.npz'); ..."            # 实读全部键/形状
grep -rn "200 archived\|archived CDL\|channel_pool" --include="*.tex" --include="*.md" --include="*.py" .

# 环境
python3 -c "import importlib; ..."            # numpy/scipy/matplotlib OK；torch/tf/sionna/h5py/pytest/pandas MISSING
which -a python3 python ; which conda mamba micromamba
find /Users/ning -maxdepth 4 -name pyvenv.cfg
find /Users/ning/Desktop/源文件/biren -maxdepth 4 -type f \( -name "requirements*.txt" -o ... \)
git log --all --pretty=format: --name-only --diff-filter=A | grep -iE "requirement|environment|pyproject|..."
grep -rn "torch==|torch>=|pytorch" --include="*.md" --include="*.txt" --include="*.sh" --include="*.py" .
find . -name "*.pyc" -not -path "./.git/*" | sed 's/.*cpython-//' | sort | uniq -c   # 35×310, 60×312
shasum -a 256 classical/{compare_hybrid_svd_gmd_ucd,multiuser_simulation_environment,channel_model}.py
for f in ...; do git show HEAD:$f | shasum -a 256; done

# AO
grep -n "add_argument\|default=" ai/run_k8_d3_softao_average.py ai/run_k8_d3_softao_ablation.py \
                                  ai/plot_k2_ai_softao_single_combined.py ai/run_k8_d4_paper_experiments.py
grep -n "csv.writer\|writerow\|json.dump\|savefig\|np.savez\|torch.save" ai/run_k8_d3_softao_average.py
grep -n "history\|trace\|debug_rows\|objective" classical/soft_joint_ao_optimizer.py
grep -rn "optimize_soft_joint_ao" --include="*.py" . | grep -v _archive
grep -n "history\|debug" ai/run_k8_d3_softao_average.py ai/run_k8_d3_softao_ablation.py \
                         ai/plot_k2_ai_softao_single_combined.py ai/run_k8_d4_paper_experiments.py   # → 零输出
grep -rn "\.history\|debug_rows\|debug=" --include="*.py" ai classical full_digital_mu tests tools
ls -la ai/results ; find . -type d -name "results*" -not -path "./_archive*"
head -1 <每个归档/活跃 csv>     # 核实列名与是否存在迭代轴
cat <每个 progress.json / meta.json>
```

## 附录 B · "未找到"清单（诚实声明）

以下条目经上述检索后**确认未找到**，报告中不做任何推测性断言：

1. `pool.npz`（sha256 `69275f66...`）及同批 `generation.json` —— 全盘 0 命中。
2. `ai/results/` 目录及其下任何文件 —— 目录不存在。
3. `classical/results/` 目录 —— 不存在（`ls: classical/results: No such file or directory`）。
4. `letter/` 目录及 `letter/scripts/generate_k8_d4_{standard,lmmse}_fig.py` 在活跃树中的副本 —— 不存在，仅归档副本。
5. 任何 `requirements*.txt` / `environment*.yml` / `pyproject.toml` / `setup.py` / `Pipfile` / `*.lock` / `Dockerfile` —— 仓库内与 git 历史内均 0 命中。
6. 任何记录 `torch` 版本的文本 —— 全仓库 grep 0 命中。
7. 任何含"迭代"维度的 AO 落盘产物（csv/json/npz）—— 0 命中。
8. 200 条 **CDL-A** 信道矩阵 —— 0 命中（唯一 (200,8,4,128) 张量是 Rayleigh）。
9. 可用的 Python 虚拟环境 —— `.venv-surr` 只有 `pyvenv.cfg`；无 conda/mamba。
10. `sionna` / `tensorflow` / `torch` 三个包在本机 `python3`（3.9.6）下的安装 —— 全部 `ModuleNotFoundError`。

*— 报告结束 —*
