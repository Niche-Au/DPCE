# DPCE —— DeePMD 压缩模型的推理引擎

把 `dp compress` 压缩过的 DeePMD `.pb` 拿进来，在 OpenMM 里跑，比原版快一个数量级。

**运行机不需要装 TensorFlow。**

---

## 一、跑起来

包里自带两个压缩好的水模型和配套结构，下面四条命令可以原样跑。

```bash
. scripts/env.sh                # 一行就够，它自己把环境配好

#    它自己会找：Python 环境、CUDA、dp、显卡架构，以及这台机器上 torch / tensorflow
#    所在的位置。**什么都不用先 export。**
#
#    只有在找不到的时候才需要手工指，写在 source 之前：
#      export DPCE_ENV=/path/to/conda/env      有 openmm + 插件 + deepmd-kit 的那个
#      export DPCE_TORCH_ROOT=/path/to/torch   torch 的 C++ 头文件和库在哪
#      export DPCE_FP=float                    消费卡（3090/4090）设 float，数据中心卡不用设
#    或者直接改包根目录下的 `env.sh`：这台机器特有的路径都放在那一个文件里，
#    换机器只改它。

# 1. 编译（第一次做一次，约一分钟）
bash scripts/build_all.sh
#    认准末尾三行：BUILD_OK / STANDALONE_OK / NO_TF_DEPENDENCY_OK

# 2. 导出（每个模型、每种原子数一次）
python src/tools/export_products.py graph-compress --pdb input/mix.pdb

# 3. 跑 200 ps
bash scripts/run_production.sh graph-compress 200
```

结果在 `results/prod/graph-compress_prod.log` 和 `.json`（`.dcd` 需要设 `DCD=<间隔>`）。

**运行时屏幕输出里必须有 `[dpce-ir] path=` 这一行** —— 它在屏幕上，
不在 `results/prod/*.log` 里（那个文件是能量/温度那些数据列）。
没有这一行就是本引擎没加载上，那次量到的不是它。

### 换你自己的体系

```bash
cp 你的模型.pb   models/            # 没压过的也行，导出那步会自动跑 dp compress
cp 你的结构.pdb  input/
python src/tools/export_products.py 你的模型 --pdb input/你的结构.pdb
bash scripts/run_production.sh 你的模型 200
```

**结构必须点名**：`input/` 里不止一个 `.pdb` 时，不给会被拒绝并列出候选，不会替你挑一个。
换原子数、换盒子、换模型，都要重新导一次。

### 在自己的脚本里用

```python
import sys; sys.path.insert(0, "<包>/src")
import dpce

pdb = dpce.DPCE.structure("input/mix.pdb")     # 别用 OpenMM 的 PDBFile，见下方"限制"
dp  = dpce.DPCE("models/graph-compress.pb", pdb="input/mix.pdb")
system = dp.createSystem(pdb.topology)
system.setDefaultPeriodicBoxVectors(*pdb.topology.getPeriodicBoxVectors())   # 这一行不能漏
```

`dpce.DPCE(...)` 会自己判断产物在不在，不在就导出。**`run_production.sh` 不会**，它只负责跑。

只算能量/力/描述符（不跑动力学）：

```python
E, F, V, D = dp.eval(coords, box, atypes=dp.atypes(names), want_descriptor=True)
```

---

## 二、结果

**RTX 4090D，2592 原子水，NPT 262.5 K，dt = 1 fs：**

| | 原版 DeePMD | 本引擎 | 同精度比值 |
|---|---|---|---|
| float64 | 15.9432 ms/步 = 5.419 ns/day | **8.7644 ms/步 = 9.858 ns/day** | **1.82×** |
| float32 | 4.2835 ms/步 = 20.171 ns/day | **0.9773 ms/步 = 88.41 ns/day** | **4.38×** |

**加速比分两笔**：`16.31× = 3.72×（精度，原版换上 fp32 也能拿到）× 4.38×（本引擎）`。
只报总数就是把精度当算法卖。

**合作方的 2 K 判据**（生产段 log 平均温度与设定值之差 < 2 K）：**PASS**，
实测平均 262.592 K（偏 +0.092 K），密度 0.95673 ± 0.00541 g/mL。

**准确率**（500 帧真实轨迹，对同一个 fp64 参考）：

| 指标 | 本引擎 fp64 | 本引擎 fp32 | 原版 fp32 |
|---|---|---|---|
| Max relative rms(dF)/rms(F) | **1.497e-13** | **2.667e-06** | **2.904e-04** |
| Max \|ΔF\| 矢量模 (meV/Å) | 1.1468e-09 | 0.014894 | 1.499665 |
| Min correlation | 1.000000000 | 0.999999884 | 0.999999958 |

模型自身相对参考势的力 RMSE 约 45 meV/Å ⇒ **引擎误差比模型自身误差低 10 个量级。**

> 加速比是**机器相关**的。报比值必须带同机同轮的原版数。
> 数据、口径、分段计时全部在 `docs/06_结果.md`。

---

## 三、目录

```
env.sh       这台机器特有的路径，换机器只改这个文件
scripts/     命令行脚本（全部相对路径，包可以随便放）
src/         源码
models/      放 .pb 的地方（文件名去掉 .pb 就是 tag）
input/       起始结构（PDB）
products/    导出产物，<模型>/n<原子数>_<元素>_<精度>/（可以整个删掉重来）
results/     跑出来的东西：prod/ 是 MD 的 log/json/dcd
docs/        使用文档
```

**包内没有绝对路径**，整棵树可以随便挪。

**但树里会长东西**：编译把 `.so` 写进 `src/`，导出把产物写进 `products/`。
要一份只读的交付物、或者要同时跑两份互不干扰的，先 `cp -r` 一份再在里面干活。

**两种入口，按运行机挑：**

| 库 | 运行机需要 | 用在哪 |
|---|---|---|
| `libDpceForceStandalone.so` | OpenMM + CUDA + libtorch | `dpce.DPCE(...)` 默认，**不需要原版插件、不需要 TensorFlow** |
| `libOpenMMDpceIrCUDA.so` | 上面那些 **＋ 原版插件** | 老脚本兼容：多一行 `loadPluginLibrary` 就接管 |

**产物与 TensorFlow 无关**：可以在有 TF 的机器上导出，把 `products/` 拷到没有 TF 的机器上跑。

---

## 四、已知限制

| | |
|---|---|
| **只吃 `dp compress` 压缩过的 `se_e2_a`** | 没压的先 `dp compress` 一下 |
| **结构用 `dpce.DPCE.structure()` 读，别用 `PDBFile()`** | 后者遇到同残基内重名的原子会**静默丢原子**（1296 → 864），只给一行警告 |
| **建 Context 时 `setDefaultPeriodicBoxVectors` 不能漏** | 漏了不报错，能量会变成看着合理的错数 |
| **一个进程只跑一个体系** | 第二个 Context 会**直接报错**（不会静默算错）。一次跑多个用 `dpce.run_many` 或多进程 |
| **`sel` 在高压下会溢出** | 20 kbar 下超出 `sel` 的邻居被静默丢弃。原版同样如此（模型适用域问题） |
| **AOTI 产物与编译机的 CPU 绑定** | 换机器要重新导出 |
| **仅单卡** | |
| 非正交盒子 | 支持三斜盒；退化盒直接报错 |
| 邻居表皮列表 | 实现完整，但真实 NPT 下会给错力，**默认关闭**，不要打开 |
| `chain` 引擎 | 包内 CUDA 解释器，比 `torch` 慢，fp32 下不可用。生产用默认的 |

完整的支持/不支持清单：`docs/05_支持范围与限制.md`。

---

## 五、出问题看哪里

`docs/07_排错.md` 按症状查。最常见的一条：

> `[dpce-ir] no products for natoms=...` —— 这个原子数还没导出过。
> **报错下一行就给了该敲的命令**，照着敲。

**长期跑要清的地方只有 `/tmp` 一处**（AOTI 解包目录，每个进程约 4.7 MB，
进程退出不自动删，也不是本包产生的）。清理命令见 `docs/01_使用说明.md` §3.0。

---

## 六、文档

| | |
|---|---|
| `docs/01_使用说明.md` | 部署、跑正式 MD、作业提交、参数、排错 |
| `docs/02_命令速查.md` | 所有脚本与全部环境变量 |
| `docs/05_支持范围与限制.md` | 支持什么、不支持什么 |
| `docs/06_结果.md` | 速度、误差、2 K 判据的全部数据 |
| `docs/07_排错.md` | 按症状查 |
| `用户操作手册.md` | 从头到尾用一遍（面向第一次上手） |

