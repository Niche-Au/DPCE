# DPCE · Deep Potential Compilation Engine

**Compile a compressed Deep Potential once and evaluate forces on the GPU at each OpenMM step.**

[简体中文](#简体中文) · [Paper source revision](https://github.com/Niche-Au/DPCE/tree/a6fd81dd8365b8925634b2d2a824d554c797b6a5) · [Data and analysis on Zenodo](https://doi.org/10.5281/zenodo.24972239)

DPCE compiles the coordinate-to-force calculation of a fitted Deep Potential ahead of time. The OpenMM force term keeps neighbor construction, tabulated descriptor evaluation, the fitting network, and reverse differentiation on the GPU. With prebuilt products, the standalone force term can run without loading TensorFlow into the MD process. Model export, compression, and workflows that load the original plugin have separate software dependencies.

## Results reported in the manuscript

All throughput figures below are for the complete MD step. **Origin** is the original OpenMM–DeePMD plugin.

| System and GPU | Comparison | Result |
| --- | --- | ---: |
| Cu, 6,912 atoms, V100S | Matched FP64 | 2.61× |
| Cu, 6,912 atoms, RTX 4090 | Matched FP64 | 1.85× |
| Liquid water, 2,592 atoms, A100 | Matched FP64 | 3.99× |
| Cu, RTX 4090, systems from 2,048 to 13,824 atoms | DPCE FP32 vs. Origin mixed precision | Up to 7.1× |
| Cu, 2,048 atoms, RTX 5090 | DPCE FP32, absolute throughput | 170 ns/day |

Across 500 Cu configurations, the maximum framewise relative RMS force discrepancies against the frozen FP64 graph are **2.24 × 10⁻¹⁴** in FP64 and **1.49 × 10⁻⁶** in FP32. The manuscript tests pressure-controlled Cu interface pinning at 0, 2, and 4 GPa and validates the force path on a six-element alloy. For liquid water, the matched-FP64 oxygen self-diffusion estimates agree within one combined standard error across three independent trajectories per implementation. A separate liquid-water and ice Ih comparison finds density differences of about 0.02% or less against the FP64 implementation and retains the characteristic O–O radial distribution of each phase.

## Build and run the water example

Use a Linux environment with an NVIDIA CUDA GPU, the CUDA toolkit, and an OpenMM/PyTorch environment with headers and libraries for the build. The full build also builds a compatibility adapter that links the original OpenMM–DeePMD plugin. Set `DPCE_ENV` and, if needed, `DPCE_TORCH_ROOT` to the local environment and libtorch installation before sourcing the environment script. The export step needs TensorFlow to read the frozen graph. Compressing an uncompressed input also requires `dp compress` from DeePMD-kit.

```bash
git clone https://github.com/Niche-Au/DPCE.git
cd DPCE
export DPCE_FP=float  # Use double for the FP64 engine
. scripts/env.sh
bash scripts/build_all.sh
python src/tools/export_products.py graph-compress --pdb input/mix.pdb
python examples/user_md.py models/graph-compress.pb input/mix.pdb 2000
```

The example uses the bundled compressed water model and runs 2,000 MD steps through the default standalone Python API. Look for `[dpce-ir] path=` in the engine output. For the compatibility workflow with settings in [md_config.py](md_config.py), use [scripts/run_production.sh](scripts/run_production.sh). That script imports the original plugin. See the [usage guide](docs/01_使用说明.md), [command reference](docs/02_命令速查.md), and [model notes](models/README.md). The original guides include development benchmarks with their own protocols.

The supported input is a compressed frozen DeePMD `.pb` graph with a tabulated `se_e2_a` descriptor. Export products for the target model, system size and precision before running. See [supported configurations](docs/05_支持范围与限制.md) for details.

## Data and reproducibility

The manuscript pins the engine source at [`a6fd81dd8365`](https://github.com/Niche-Au/DPCE/tree/a6fd81dd8365b8925634b2d2a824d554c797b6a5). The [public Zenodo record](https://doi.org/10.5281/zenodo.24972239) contains the two archives listed in the paper.

| Archive | Contents |
| --- | --- |
| `DPCE_submission_data_v3.zip` | Paired Cu full-step timings, stage-profiling inputs, figure inputs for force fidelity and water diffusion, derived water/ice observables, and analysis/figure scripts |
| `DPCE_water_ice_trajectories_v1.zip` | Eight trajectories for the liquid-water and ice Ih analysis (Figs. 7 and S5), with analysis scripts and simulation protocol |

The water/ice analysis uses the repository's [`graph-compress.pb`](models/graph-compress.pb). The two Zenodo archives contain analysis data and trajectories. Running the paper's Cu benchmarks from scratch requires separately obtaining the specific Cu potential identified by its fingerprint in the manuscript.

**License.** The engine source is released under [Apache-2.0](LICENSE).

## 简体中文

**DPCE（Deep Potential Compilation Engine）把压缩后的 Deep Potential 提前编译，让 OpenMM 在每一步直接在 GPU 上计算力。**

从坐标到力，邻居表构建、查表描述符、拟合网络和反向求导都在 GPU 上完成。模型产物预先生成后，独立 Force 的 MD 进程可以不加载 TensorFlow。模型导出、压缩，以及调用原版插件的流程有各自的软件依赖。

### 论文结果

下表比较的是**完整 MD 步**。Origin 指原版 OpenMM–DeePMD 插件。

| 体系和 GPU | 比较口径 | 结果 |
| --- | --- | ---: |
| 铜，6,912 原子，V100S | 同 FP64 精度 | 2.61× |
| 铜，6,912 原子，RTX 4090 | 同 FP64 精度 | 1.85× |
| 液态水，2,592 原子，A100 | 同 FP64 精度 | 3.99× |
| 铜，2,048–13,824 原子，RTX 4090 | DPCE FP32 对比 Origin 混合精度 | 最高 7.1× |
| 铜，2,048 原子，RTX 5090 | DPCE FP32 绝对吞吐量 | 170 ns/天 |

在 500 帧铜构型上，以冻结的 FP64 模型为参照，逐帧力的相对 RMS 误差最大值为 **2.24 × 10⁻¹⁴**（FP64）和 **1.49 × 10⁻⁶**（FP32）。论文用 DPCE 在 0、2 和 4 GPa 下做了铜的界面钉扎模拟，也用六元合金检验了力计算。液态水在同 FP64 精度下，两套实现各跑三条独立轨迹，所得氧自扩散系数相差不到一个合并标准误。另一组液态水和冰 Ih 对照中，DPCE FP32 相对 FP64 参照的密度差约为 0.02% 或更小，两相各自的 O–O 径向分布特征均得以保留。

### 编译和运行水体系示例

在 Linux 上准备 NVIDIA CUDA GPU、CUDA 工具链，以及带有编译所需头文件和库的 OpenMM/PyTorch 环境。完整编译还会构建链接原版 OpenMM–DeePMD 插件的兼容适配器。按需在加载环境脚本前设置 `DPCE_ENV` 和 `DPCE_TORCH_ROOT`。导出阶段用 TensorFlow 读取冻结模型，未压缩的输入还需要 DeePMD-kit 的 `dp compress`。

按上面的命令即可用随仓库提供的压缩水模型，通过默认的独立 Python 接口跑 2,000 步。引擎启动时会输出 `[dpce-ir] path=`。需要按 [md_config.py](md_config.py) 配置运行时，可用 [scripts/run_production.sh](scripts/run_production.sh)，该脚本会导入原版插件。更多用法见[使用说明](docs/01_使用说明.md)、[命令速查](docs/02_命令速查.md)和[模型说明](models/README.md)。原有手册里也保留了各自测试条件下的开发阶段基准。

目前支持使用查表 `se_e2_a` 描述符的压缩 DeePMD 冻结图（`.pb`）。运行前请按目标模型、体系原子数和精度导出产物。详见[支持范围](docs/05_支持范围与限制.md)。

### 数据与复现

论文对应的引擎源码固定在 [`a6fd81dd8365`](https://github.com/Niche-Au/DPCE/tree/a6fd81dd8365b8925634b2d2a824d554c797b6a5)。[Zenodo 公开记录](https://doi.org/10.5281/zenodo.24972239)提供论文声明的两个压缩包。

| 文件 | 内容 |
| --- | --- |
| `DPCE_submission_data_v3.zip` | 铜体系完整步的配对计时与分阶段剖析输入、力精度和水扩散图表数据、水/冰派生结果及分析和绘图脚本 |
| `DPCE_water_ice_trajectories_v1.zip` | Fig. 7 和 Fig. S5 使用的八条液态水和冰 Ih 轨迹，以及分析脚本和模拟协议 |

水/冰分析使用仓库中的 [`graph-compress.pb`](models/graph-compress.pb)。Zenodo 提供分析数据与轨迹。如果要从头重跑论文的铜体系基准，需要另外取得正文用指纹标识的铜势模型。

**许可。** 引擎源码采用 [Apache-2.0](LICENSE)。
