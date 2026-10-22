# models/

放要跑的 `.pb`。**文件名去掉 `.pb` 就是 tag**：

```
models/graph-compress.pb                 ->  tag  graph-compress
models/model_with_residual_compress.pb   ->  tag  model_with_residual_compress
```

每个模型要先导出一次，之后随便跑。**从包根目录**：

```bash
python src/tools/export_products.py graph-compress --pdb input/mix.pdb
bash scripts/run_production.sh graph-compress 200
```

> 这里以前写的是 `scripts/export_model.sh` + `scripts/run_md.sh`。`export_model.sh`
> 是**旧布局**的导出器（写 `results/plan`、`results/perf`），而且它没有 `--pdb`，
> 在包里自带两个结构的树里**开箱就失败**——`docs/01`、`docs/02` 都在说别用它。
> `run_md.sh` 本身没问题，它是**计时台**（ABAB 对比原版），要的是"导出过一次"，
> 跑生产用 `run_production.sh`。

## 包里带的两个权重

两个都是 `dp compress` 压过的原权重，逐字节等于收到时的原件（md5 见下），没有改过。

| 文件 | 大小 | md5 | 说明 |
|---|---|---|---|
| `graph-compress.pb` | 37 MB | `94de9d576e2c278eddf80748fbdf2d99` | 主模型，速度基准就是它 |
| `model_with_residual_compress.pb` | 57 MB | `047d948b62e562f533ed61d5626dda32` | 拟合网带残差头，慢一些（2.16× vs 2.59×） |

两个模型在 2592 原子、262.5 K、dt = 1 fs 的 NPT 下都能跑，结果见 `docs/06_结果.md`。

## 没带的两个

`graph.pb`（md5 `838612740b6040ef43f8a4b709aac0a9`）和
`model_with_residual.pb`（md5 `aba56ce3efbe138b47a28da823a8ec04`）是上面两个压缩前的原件，
**本包不支持，所以没有放进来**。

原因不是懒得做，是描述符那一段走的不是同一条路：压缩版把边嵌入换成了查表
（`TabulateFusion`），未压缩版要在边上跑一个小 MLP，这条路在本包里没通，会直接报
`mlp linear cublas 13`。真要跑这两条：

```bash
dp compress -i graph.pb -o graph-compress.pb
```

`dp compress` 是 DeePMD 自带的，压完丢进 `models/` 就能用。

## 对模型的要求

- `se_e2_a`，**压缩版**（`dp compress` 的产物）
- float64（被改写成混精度的图会在前端 lower 失败，因为描述符收缩链上被插了 `Cast`）

其余全部从图里读，不写死：元素数与 `type_map`、每种元素的 `sel`、`rcut`、
`axis_neuron` / `n_channels`，以及拟合网的层数、层宽、激活、有没有残差头。
