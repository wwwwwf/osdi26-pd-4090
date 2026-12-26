# 在 RTX 4090 上复现 CPU–GPU 混合 MoE 推理

**本机测试中，双副本在 24 次与 P/D 分离的直接对照中赢了 23 次。** 使用两张 RTX 4090 和 DeepSeek-V2-Lite 全部 27 层，固定一条长请求和一两条短请求同时到达。长请求输入 24,576 个 token，输出 8 个。短请求各输入 10 个，输出 40 个。比较从整批到达到全部完成的时间，含 KV 交接。

| P/D 总耗时变化 | 对双副本，1 条短请求 | 对双副本，2 条短请求 | 对 TP=2，1 条短请求 | 对 TP=2，2 条短请求 |
|---|---:|---:|---:|---:|
| FP8 混合 | 多 7.0% | 多 4.3% | 少 53.8% | 少 69.3% |
| BF16 常驻 | 多 3.3% | 多 2.9% | 少 15.1% | 少 17.1% |

双副本也能按输入长度分卡，并将长请求的 KV 留在原卡。BF16 的 TP=2 采用 NCCL 和 4K 分块，FP8 混合 TP 使用主机中转。两种实现分别比较，不能由这批请求推断持续高负载下的表现。每项 6 轮，完整统计方法见[双卡部署对照](DEPLOY.md)。

![总耗时与解码停顿](results/deploy.png)

本项目按 [Wang 等人，OSDI 2026](https://www.usenix.org/system/files/osdi26-wang-wenxin.pdf) 第 3 节独立实现推理原型。实验使用较小的完整模型评估相对收益，未复现原论文旗舰模型的绝对性能。[优化趋势与消融](TRENDS.md)比较流式权重加载、双流与合批、单卡与双卡。[首轮实测报告](REPORT.md)包含首 token、并发、KV 交接、数值误差与未覆盖项。

## 无 GPU 核验

在仓库根目录运行。离线核验仅需 Python 3.10 或更新版本的标准库。原始日志已移除设备 UUID，模型路径替换为公开模型名。所有测量值和逐步预测保持不变。

```bash
python3 verify.py
python3 deploy_summary.py results/deploy_hybrid.jsonl results/deploy_resident.jsonl results/deploy_nccl.jsonl results/deploy_original.jsonl
```

## 复测双卡部署

使用 Linux、支持 AVX-512F/BW 的 CPU 和两张可分别容纳完整 BF16 模型及工作区的 GPU。实测为两张 48 GiB 级显卡和 251 GiB 系统内存。每份模型权重约 29.3 GiB。全显存组还需要 vLLM 0.12.0 的融合 MoE 算子。请按下方环境版本配置依赖，准备好 [DeepSeek-V2-Lite](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite) 的本地检查点。将示例中的路径、CPU 核和物理卡号换成本机可用值。

```bash
export MOE_MODEL=/path/to/DeepSeek-V2-Lite
export PYTHON=python3
export CORES=32-63
CARDS=2,3 bash reproduce_deploy.sh
```

仓库不含模型权重或参考 logits，复测时会生成所需参考文件。部署对照用物理卡 2、3，早期复现用物理卡 2、1，均未使用物理卡 0。启动脚本将物理编号转为完整 UUID，发现 0 号卡、卡重复、显存占用过高或卡忙会退出。程序内逻辑索引从 0 开始，对应首个授权 UUID。执行 `bash reproduce_trends.sh` 可复测其他调度策略。

## 跑一条真实请求

在仓库根目录执行以下命令，先编译两个 CPU 内核。输入将按基础模型的文本续写方式处理，不添加聊天模板。

```bash
bash decode_cpu/build.sh
bash cpu/build.sh
CARDS=2,1 bash run.sh generate.py --mode slp --prompt "The capital of France is" --tokens 8
```

- `--mode slp` 在第一张卡做预填充，随后把 27 层压缩 KV 移交第二张卡，解码的路由专家在 CPU 执行。只给 `CARDS=2` 时也可单卡执行。
- `--mode dslp` 用两卡做 zigzag 注意力与 SmallEP。若长度不能被 4 整除，末尾 1–3 个输入 token 在解码侧补算。`--mode standard` 将专家通信替换为传统 EP。
- `--mode hybrid` 让路由专家始终由 CPU 执行，按 256 个 token 分块。`--mode serial` 用单流串行搬运专家。`generate.py` 的默认 `auto` 是本机演示启发式，至多 16 个 token 用 hybrid，双卡且达到 16K 时用 DSLP，其余用 SLP。
- `--fp8` 在装载时将 BF16 路由专家重新量化，显式启用 Triton FP8 乘法和 CPU FP8 GEMV。默认保留检查点的 BF16 权重。可用 `--file prompt.txt` 代替 `--prompt`。

### 同机并发回放

```bash
CARDS=2,1 bash run.sh replay.py examples.jsonl --out results/requests.jsonl
```

每行包含 `prompt` 和 `max_tokens`。所有请求同一时刻到达，按文件顺序受理。少于 2,048 个 token 直接进入解码侧分块推理，长请求在解码空闲且过去 300 秒无解码时走双卡 DSLP，其他长请求走单卡 SLP。解码侧允许两条独立请求并发。回放输出包含调度路径、物理卡、首 token 到达时间、交接耗时和实际输出。每次回放指定新文件名。

## 复测与查数

```bash
bash reproduce.sh
```

脚本会编译内核，使用已有参考输出，缺少时调用本地检查点附带的 eager 代码生成参考。随后运行 BF16 扫描、专家 FP8 扫描、SmallEP 对照、两种精度的并发与交接测试、480 token 补测，最后输出带时间戳的 JSONL、CSV 和图。工作站已有的日志可单独汇总，无需 GPU。

```bash
python summarize.py results/trial.jsonl results/fp8.jsonl results/ablation.jsonl results/long.jsonl --plot
python overlap.py results/fp8.jsonl results/ablation.jsonl results/long.jsonl --plot
python verify.py
```

[CPU FP8 实验](cpu/README.md)、[BF16 解码内核](decode_cpu/README.md)、[R1 尺寸 GPU 单层实验](fp8_layer/README.md) 分别提供单独的复测命令。GPU 单层实验独占物理卡 1，需与端到端实验错开运行。

## 环境和实现

- 硬件为双路 Intel Xeon Platinum 8336C，251 GiB 系统内存。物理 2 和 1 分别为 48 GiB 和 24 GiB 级别，分别位于 NUMA 节点 1 和 0。PCIe 4.0 ×16。端到端进程绑定逻辑 CPU 32–63，CPU 专家默认 24 线程。操作系统为 Ubuntu 20.04，g++ 10.5，驱动 570.86.10。
- 实测软件版本为 Python 3.12.0、PyTorch 2.9.0+cu128、Triton 3.5.0、Transformers 4.57.3、tokenizers 0.22.1、safetensors 0.7.0、NumPy 2.2.6、Matplotlib 3.10.8。CPU 微基准另用系统 OpenBLAS。
- 默认读取 `models/DeepSeek-V2-Lite` 下的 4 个 safetensors 分片。可用 `MOE_MODEL` 指向相同检查点，`PYTHON` 和 `CORES` 可改解释器和绑核范围。仅支持该模型结构。参考程序会检查配置与本地模型代码的 SHA-256。
- [engine.py](engine.py) 负责权重打包、YaRN、压缩 KV、注意力、路由、标准 EP 和 SmallEP。[pipeline.py](pipeline.py) 管理三条流、专家环形缓冲区和双卡交换。[replay.py](replay.py) 负责调度。[bench.py](bench.py) 负责计时和数值校验。[oracle.py](oracle.py) 生成独立参考。
- [test_ep.py](test_ep.py) 可用 CPU 单独检查传统 EP、SmallEP、空分片、zigzag 因果掩码和 KV 顺序。
- 服务器共享，重复测试可能受 CPU 调度、内存带宽和 PCIe 争用影响。启动脚本仅在启动前检查占用，不会终止其他进程。用户主动切换卡号时仍禁止物理 0。
