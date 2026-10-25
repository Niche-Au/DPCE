#!/bin/bash
# 这台部署机上特有的路径。
#
# **换机器只改这一个文件。** 不要去改 src/ 或 scripts/ 里的东西。
#
# 三条规矩：
#   1. **路径存在才生效** —— 换了机器、路径不在，这个文件就什么也不设，
#      交给 scripts/env.sh 自己探测（它会找 conda 环境、找 CUDA、找 dp、找显卡架构）。
#      所以它在别的机器上不会帮倒忙。
#   2. **不覆盖已经设好的值**（`${VAR:-...}`）—— 谁先 source 谁说了算，
#      机器上原有的配置永远赢。
#   3. 这个文件由 `scripts/env.sh` **自动 source**，所以用户不需要改自己的命令。
#
# 别的地方一律相对定位：整棵树可以随便挪。

# 有 openmm + 原版插件 + deepmd-kit 的 Python 环境
[ -d /root/miniforge3/envs/openmm_deepmd/bin ] && \
    export DPCE_ENV=${DPCE_ENV:-/root/miniforge3/envs/openmm_deepmd}

# torch 的 C++ 头文件和库：编译 torch_shim 要用，运行时加载 libtorch 也要用
[ -d /root/deepmd-kit/include ] && \
    export DPCE_TORCH_ROOT=${DPCE_TORCH_ROOT:-/root/deepmd-kit}

# torch / tensorflow 的 Python 包所在目录（会加进 PYTHONPATH）。
# 本机上它们不在上面那个 conda 环境里，是单独装的一批。
[ -d /root/jxuan/tjb/water/pylibs/torch ] && \
    export DPCE_PYLIBS=${DPCE_PYLIBS:-/root/jxuan/tjb/water/pylibs}

# 引擎的算术精度。消费卡（3090/4090）写 float，数据中心卡（V100/A100）不用改。
export DPCE_FP=${DPCE_FP:-float}
