# CPU 上的 FP8 GEMV 与专家同步

本目录独立复现[原文](https://www.usenix.org/system/files/osdi26-wang-wenxin.pdf) §3.4、§3.5.1 和 §4.6 的部分机制。服务器的 Xeon Platinum 8336C 有 AVX-512F/BW，缺少 AVX512_BF16。编译器生成了原生 `vdpbf16ps` 路径，这台机器只运行过以两条 FP32 FMA 处理一组 BF16 数对的兼容路径。实验没有使用 GPU。

## 复跑

在 4090 服务器上执行以下命令。默认使用插槽 0 的物理 CPU 核 8–23。需要 g++ 10 或更高版本、OpenMP、系统 libopenblas.so.0、Python、PyTorch、NumPy 以及读取模型时使用的 safetensors。

```bash
cd cpu
export PYTHON=python3
model="$MOE_MODEL"
for i in 1 2 3; do
  bash run.sh --model "$model" --output "rerun_$i.json"
done
```

只验证正确性可加 `--test-only`。省略 `--model` 会跳过真实权重校验。每轮结果保留所有计时样本，单位为 ns。随附三轮为 `cpu_results.json`、`cpu_results_2.json` 和 `cpu_results_3.json`。

## 推理接口

在仓库根目录用 `bash cpu/build.sh` 编译，再从 Python 调用 `cpu.routed(x, ids, weights, bank, threads)`。前三项依次为连续 CPU 张量 FP32 [N,2048]、INT64 [N,6]、FP32 [N,6]。权重库是 UINT8 [64,8652864]，每行先存连续的 E4M3FN gate、up、down，再存三个对应的 FP32 反量化乘数数组，三者均按 128×128 分块、行优先。输入和 SiLU(gate) × up 舍入 BF16，路由加权归约输出 FP32 [N,2048]。

推理接口按任务领取 gate/up 分片，单个专家的最后一个分片完成后允许执行该专家的 down 分片。下方消融测试为隔离同步开销，采用固定线程分组。推理接口的独立测试命令如下。

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
GOMP_SPINCOUNT=20000 taskset -c 8-23 python -m cpu.check_routed
```

`check_routed.json` 记录后台线程中的随机权重测试。N 取 1、2、3 和 20，输出与单线程逐位一致，相对 PyTorch 的最大相对 L2 误差为 6.44×10⁻⁵。单 token、16 线程、随机选 6 个专家，预热 8 次后 40 次调用中位数为 0.795 ms，仅含一层路由专家。

在命令末尾加 `--model "$MOE_MODEL"` 可复跑带真实权重校验的第二轮，结果见 `check_routed_real.json`。该轮随机计时中位数 0.842 ms。按推理接口布局打包的第一个 MoE 层实测相对 L2 误差为 1.49×10⁻⁵。

## 测量结果

每轮预热 16 次、测量 80 次。表中列出三轮各自的中位数和三个中位数的中位数，单位均为 µs。带宽按权重有效字节数除以汇总时延估算，不含缩放系数、激活和输出流量。机器共享，运行间存在抖动。

| 操作 | 第一轮 | 第二轮 | 第三轮 | 汇总 | GB/s |
|---|---:|---:|---:|---:|---:|
| FP8 预缩放并截断为 BF16 | 217.93 | 195.77 | 197.39 | 197.39 | 74.37 |
| FP8 每 32 个元素后缩放 | 213.43 | 191.21 | 188.36 | 191.21 | 76.77 |
| FP8 每 128 个元素后缩放 | 208.81 | 187.09 | 188.01 | 188.01 | 78.08 |
| OpenBLAS FP32 | 1289.00 | 821.92 | 854.58 | 854.58 | 68.71 |
| 8 专家，全局屏障 | 4717.38 | 4792.02 | 4649.05 | 4717.38 | 74.69 |
| 8 专家，按专家同步 | 4680.02 | 4807.90 | 4600.06 | 4680.02 | 75.28 |

GEMV 使用合成 2048×7168 权重和单个 BF16 输入。权重每 128×128 块共享一个 FP32 缩放系数，每次处理四行。八组权重轮换，三条 FP8 路径随机交错。OpenBLAS 读取预先反量化的 FP32 权重，数据量是 FP8 的四倍。为避免 OpenMP 和 OpenBLAS 线程池互相抢占，后者独立计时。计时包含 Python 至 C 的调用开销。

专家计时包括 8 个已激活专家的 gate、up、SiLU、BF16 转换、down 和路由加权求和，不含选路、注意力、共享专家及传输。每组线程对单个专家按行切分。两种同步方案共享相同的算子融合，区别仅为进入 down 之前等待所有线程还是本组线程。第二轮按专家同步略慢，现有结果不支持稳定加速的结论。没有执行 Q4_K_M、双插槽或完整 R1 模型实验。

## 校验

- C++ E4M3FN 解码对照 PyTorch 覆盖 256 个码值，包括负零、非规格化数和两种 NaN。按 128 个元素后缩放的 GEMV 相对反量化 FP32 参考的 L2 误差为 4.12×10⁻⁷。
- 合成和真实权重下的两种屏障输出都逐位相同。真实权重取自 DeepSeek-V2-Lite 第一个 MoE 层。用合成输入经该层路由器选出 6 位专家，再将 BF16 权重按块重新量化为 E4M3FN。相对同一批量化权重的 PyTorch 反量化参考，输出的相对 L2 误差为 1.49×10⁻⁵。相对原始 BF16 权重，误差为 4.83%。该误差包含重新量化造成的差异，无法表示整模型质量。
