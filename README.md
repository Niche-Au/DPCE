# DPCE —— DeePMD 压缩模型的通用推理引擎

把 `dp compress` 压缩过的 DeePMD `.pb` 拿来，在 OpenMM 里跑得比原版快一个数量级。

## 真实 MD 结果

**同一张 RTX 4090D，2592 原子水，NPT 262.5 K，dt = 1 fs：**

| | 原版 DeePMD | 本引擎 | **同精度比值** |
|---|---|---|---|
| **float64** | 15.9432 ms/步 = 5.419 ns/day | **8.7644 ms/步 = 9.858 ns/day** | **1.82×** |
| **float32** | 4.2835 ms/步 = 20.171 ns/day | **0.9773 ms/步 = 88.41 ns/day** | **4.38×** |

**头号数字拆得开：**

```
16.31×（对原版 fp64 的总加速）= 3.72×（精度，原版自己也白拿） × 4.38×（本引擎的算法和算子）
```

**这两个数必须分开报**，混在一起就是把精度当算法卖。

**合作方的 2 K 温度判据**（生产段 log 平均温度与设定值之差 < 2 K，200 ps / 400 采样）：

| 量 | 实测 |
|---|---|
| log 平均温度 | **262.592 K**（设定 262.5 K，偏 **+0.092 K**） |
| **判据** | **PASS**，用掉判据的 4.6% |
| 逐帧 σ_T | 4.127 K（理论 `T·sqrt(2/3N)` = 4.210 K） |
| 四段 50 ps 区间均值 | 262.83 / 261.86 / 263.61 / 262.07，无单调漂移 |
| 密度 | 0.95673 ± 0.00541 g/mL |
| **真实 MD 速度** | **0.9916 ms/步 = 87.131 ns/day** |

**准确率**（500 帧真实轨迹，对同一个 fp64 参考）：

| 指标 | 本引擎 fp64 | 本引擎 fp32 | 原版 fp32 |
|---|---|---|---|
| Max \|ΔF\| 矢量模 (meV/Å) | 1.1468e-09 | 0.014894 | 1.499665 |
| Max relative rms(dF)/rms(F) | **1.497e-13** | **2.667e-06** | **2.904e-04** |
| Min correlation | 1.000000000 | 0.999999884 | 0.999999958 |

**原版那张 fp32 图比本引擎粗 109 倍**（2.904e-04 对 2.667e-06），而且它把系数表也压成了
fp32 在访存上占了便宜——**所以 4.38× 是对着"更快但更粗"的对手拿到的，是保守数**。

模型自身相对参考势的力 RMSE 是 ~45 meV/Å ⇒ **引擎误差比模型自身误差低 10 个量级。**

> **加速比是机器相关的**：原版对主机性能敏感（轮间 1.65%），本引擎不敏感（0.002%）。
> **报比值必须带同机同轮的原版数**，跨机器拼出来的比值没有意义。
> 在 Tesla V100S 上（fp64 只被砍到 1/2）：原版 8.0076 ms → 本引擎 3.0901 ms，**2.591×**。

## 为什么 fp32 值这么多

fp64 在消费卡上被砍到 fp32 的 1/64（V100S 是 1/2）。本引擎原来是纯 fp64，
所以 4090D 上大量时间花在 1/64 速率的管线上。改 fp32 之后：

| 段 | fp64 | fp32 |
|---|---|---|
| 邻居表 | 0.184 | 0.183 |
| 描述符前向 | 0.633 | 0.141 |
| 能量 DAG | 5.516 | 0.399 |
| 描述符反向 | 1.976 | 0.264 |
| **合计** | **8.308** | **0.966** |

（离线链，2592 原子。真实 MD 每步 0.9916 ms。）

**邻居表一动不动**（它刻意的部分是 fp64，见下），**变快的是所有算术**。

## 精度：一个开关

```bash
DPCE_FP=double    # 默认，float64 引擎
DPCE_FP=float     # float32 引擎
```

**同一个开关同时管编译和导出**——不会出现"引擎编成 fp32、产物还是 fp64"这种只在运行期才炸的错配。

```bash
DPCE_FP=float bash scripts/build_all.sh      # 编译期开关，只在这一步
python src/tools/export_products.py graph-compress --pdb input/mix.pdb
```

**导出那一步不用再告诉它精度** —— 它去问刚编出来的库本身
（`dpce_se_a_elem_size()`），产物按真实宽度定型与命名。
老的 `bash scripts/export_model.sh <tag>` 仍可用，但它是**另一套布局**（写 `results/`
和 `models/<tag>.plan`，不写 `products/`），不能和上面这条混着用 —— 见 `docs/01` §1。

**fp64 不是被拿掉了——它还在，是一条命令。** 精度敏感的场合用默认的 fp64。
另外，无论哪个引擎：

- **坐标、盒子、邻居表搜索始终是 fp64**（它们是搜索结构，降精度没有收益）
- `se_a.bin` / `plan.bin` / `tensors.bin` 始终是 fp64，CUDA 在 `create` 时转一次 ——
  **一套产物同时服务两个引擎**，所以 fp64-vs-fp32 的对比看的是同一批文件

fp32 引擎相对 fp64 引擎：`rms(dF)/rms(F) = 2.7e-06`，max|dF| = 0.015 meV/Å，
是模型自身误差（45 meV/Å）的 **0.03%**。

## 30 秒上手

包里自带两个压缩好的水模型和配套结构，下面几条可以原样跑。

```bash
# 0. 依赖：一个有 openmm + OpenMMDeepmdPlugin + deepmd-kit + torch 的 Python 环境。
#    CUDA toolkit 在那个环境里自动找（conda 装的 cuda-toolkit 与系统的
#    /usr/local/cuda 都认），所以只需要告诉它一个路径：
export DPCE_ENV=/path/to/conda/env
export DPCE_ARCH=sm_89          # 按卡设：V100=70 / A100=80 / 3090·4090=86·89
export DPCE_FP=float            # 消费卡（4090/3090）用 float；数据中心卡用默认 double
. scripts/env.sh                # 必须在上面几个 export 之后 source

# 1. 编译
bash scripts/build_all.sh       # 认准末尾的 BUILD_OK / STANDALONE_OK / NO_TF_DEPENDENCY_OK

# 2. 导出（产物落在 products/<模型名>/n<原子数>_<元素>_<精度>/）
#    必须点名结构，因为 input/ 里不止一个 .pdb；不给会被拒绝并列出候选
python src/tools/export_products.py graph-compress --pdb input/mix.pdb

# 3. 跑 200 ps 真实 MD
bash scripts/run_production.sh graph-compress 200
```

**第 2 步可以省 —— 但只限 Python API 那条路。**
`import dpce; dpce.DPCE("models/graph-compress.pb", pdb=...)` 会自己判断产物在不在、
不在就导出；`scripts/run_production.sh` **不会**，它只负责跑，产物不在就报
`no products for natoms=...`（报错下一行给了该敲的命令）。上面写出来是为了让流程看得见。

换自己的模型：把 `.pb` 丢进 `models/`，再走第 2、3 步。
**没压过的也行**，导出那步会自动跑 `dp compress`
（需要那台机器上有 `dp`；`env.sh` 自己找到它会记在 `DPCE_DP`，不往 `PATH` 里塞）。

### 两个适配器库，按运行环境挑

| 库 | 运行机需要 | 用在哪 |
|---|---|---|
| `libDpceForceStandalone.so` | OpenMM + CUDA + libtorch | **`dpce.DPCE(...)` 默认**。不装原版插件、**不装 TensorFlow** |
| `libOpenMMDpceIrCUDA.so` | 上面那些 **＋ 原版 OpenMMDeepmdPlugin** | 老脚本的兼容路径：多一行 `loadPluginLibrary` 就接管 |

**产物本身与 TensorFlow 无关**，两种入口读的是同一份产物 ——
所以可以在有 TF 的机器上导出，把 `products/` 拷到没有 TF 的机器上跑。

跑 MD 的完整说明（参数、作业提交、排错）看 `docs/01_使用说明.md`。

## 目录

```
scripts/     用户脚本（全部相对路径，包可以随便放）
src/         源码
  ir/          读图 / 调度 / 两条链
  generic/     描述符 + 能量 DAG 的 CUDA 实现
  torch_shim/  TorchScript / AOTI 产物外面的 C ABI
  adapters/    OpenMM 的 Force
  tools/       真实 MD、导出、对拍、计时
  tests/       测试 harness
models/      两个压缩水模型 + 放 .pb 的地方（tag = 文件名去掉 .pb）
input/       起始结构（PDB）
products/    导出产物，按 <模型>/n<原子数>_<元素>_<精度>/ 分目录（可整个删掉重来）
results/     跑出来的东西：prod/ 下是 MD 的 log/json/dcd，ir/ 是导出的中间产物
             （用旧的 export_model.sh 还会多出 plan/ 和 perf/，见 docs/01 §1）
docs/        01–07 是使用文档；附录/ 是背景材料，跑 MD 不用读
```

**包内没有任何绝对路径。** 整棵树可以随便挪，`DPCE_ROOT` 由 `scripts/env.sh`
按自己的位置推出来。

**但树里会长东西**：编译把 `.so` 落进 `src/`，导出把产物写进 `products/`、
把 `models/<tag>.plan` 软链写到 `models/` 下。想要一份只读的交付物、或者要同时跑
两份互不干扰的，先 `cp -r` 一份再在里面干活。

## 它到底有多通用

**已经验证的**：元素数、`sel`、`rcut`、描述符维度、拟合网层数/宽度/激活/残差，
全都是从 `.pb` 里读出来的，不是写死的。一个 Cu/Ag/Au 三元素压缩模型
（`sel=[16,16,16]`、`rcut=5.0`、`D=128`、9 层网）和水（`sel=[46,92]`、`rcut=6.0`、
`D=1600`、8 层网）走同一套代码，都对到 1e-15。

**不支持的**：只支持**压缩版** `se_e2_a`（`dp compress` 的产物）；未压缩的 MLP 边嵌入
那条路没做完；`se_a_mask` 不支持；混精度改写过的图不支持。
完整清单看 `docs/05_支持范围与限制.md`。

## 已知限制

| | |
|---|---|
| **只支持** `dp compress` 压缩过的 `se_e2_a` | 先 `dp compress` 即可 |
| **`sel` 在高压下会溢出** | 20 kbar 下实测 O 52/46、H 99/92，超出 `sel` 的邻居被静默丢弃。原版同样如此（模型适用域问题），但两边都不报错 —— 见 `docs/附录/09_边界验证.md` |
| AOTI 产物与编译机的 CPU ISA 绑定 | 换机必须重新导出 |
| **仅单卡** | 多 CUDA context 会在启动时**直接报错**，不会静默跑错 |
| 非正交盒子 | 支持三斜盒；退化盒直接报错 |
| **邻居表皮列表** | 实现完整、单几何下邻居表快 15×，但**真实 NPT 下会给错力**，**默认关闭**。原因见 `docs/附录/internal/` |
| **NPT 下有一笔固定开销** | 盒变导致 `dE/dD` arena 被搬，退化成每步一次 16.6 MB 设备拷贝（约 1.8%）。这是正式 MD 87.1 与计时台 88.4 的差额来源 |
| `chain` 引擎比 `torch` 慢 | `path=chain` 是包内的 CUDA DAG 解释器，fp32 下不可用。生产用默认的 `aoti` |

## 文档

**01–07 是使用文档，按顺序读。**

| | |
|---|---|
| `docs/01_使用说明.md` | **部署、跑正式 MD、作业提交、参数、排错** |
| `docs/02_命令速查.md` | 所有脚本与全部环境变量 |
| `docs/03_方法原理.md` | 怎么做到的，为什么这么做，什么没做 |
| `docs/04_技术文档.md` | 文件格式、C ABI、约定与不变量 |
| `docs/05_支持范围与限制.md` | 支持什么、不支持什么（诚实清单） |
| `docs/06_结果.md` | 速度、误差、2 K 判据的全部数据 |
| `docs/07_排错.md` | 按症状查 |

**`docs/附录/` 是背景材料，跑 MD 不用读**：完整踩坑记录、验证基础设施、
与外部专家的往来、开发工作记录。索引见 `docs/附录/README.md`。
