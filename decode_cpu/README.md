# DeepSeek-V2-Lite 解码的路由专家

该内核按论文 §3.5.1 的方式把每个激活专家的 gate 和 up 按输出行分成 22 块，每块 64 行，在同一任务中计算 SiLU 和逐元素乘法。最后一个完成的块将该专家发布到队列。线程领取完第一阶段任务后，依完成顺序处理已就绪专家的 down 投影，每块 128 行。每个专家单独同步，最后按原始 top-6 权重求和。

Xeon 8336C 支持 AVX-512F/BW，缺少 AVX512_BF16。实现直接读取 BF16 权重，解包成 FP32 做 FMA，激活和累加保持 FP32。没有复制完整的权重库。与投影之间舍入到 BF16 的实现可能存在数值差异。内核仅计算路由专家，不含共享专家、注意力、路由和 PCIe 数据传输，未实现论文的 Q4_K_M 分支。

在项目根目录执行

```bash
export CUDA_VISIBLE_DEVICES=""
bash decode_cpu/build.sh
GOMP_SPINCOUNT=20000 taskset -c 32-47 python -m decode_cpu.check
```

Python 接口 `decode_cpu.routed(x, ids, weights, bank, threads)` 要求全部张量位于 CPU 且连续。输入为 FP32 的 `[N,2048]`，专家编号为 int64 的 `[N,6]`，路由权重为 FP32 的 `[N,6]`。权重库为 BF16 的 `[64,8650752]`，每行依次拼接行主序 gate、up、down，前两者形状为 `[1408,2048]`，最后为 `[2048,1408]`。函数返回 FP32 的 `[N,2048]`，仅供推理。

实测记录见 [check.json](check.json)。在后台线程使用固定随机种子生成输入和 BF16 权重，N 为 1、2、12 的四组测试相对 PyTorch FP32 参考的最大绝对误差为 1.02×10⁻⁶ 以内。在 4090 服务器的 CPU 32–47 上，单 token 每层重选 6 个专家，预热 8 次后计时 40 次，Python 调用延迟中位数为 1.857 ms。按每次逻辑读取 103,809,024 字节权重折算为 55.9 GB/s，未使用 DRAM 性能计数器。
