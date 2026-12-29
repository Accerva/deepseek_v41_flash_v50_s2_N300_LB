# DeepSeek V4.1 Flash v50 实验版

**尚未验收。** 起点为 L4 选择性双平面、EP32 合包直达 L1、单 CQ、11/12 bank。保留 TP8 路由断言、32 芯 L6 W13 发布和退出检查。代码与计时结果分开冻结。当前版本以仓库 results/opt_50ms_v1 下的窗口和报告为准。

## 原单平面归档说明

以下数字均为历史数据。原封板版的通过结论仅适用于当时的代码与实机窗口。运行示例已指向本实验包。

# DeepSeek V4.1 Flash on Wormhole

面向四台 LoudBox 的 B16C8 单批文本解码。每台运行一个 Open MPI 进程，控制 2×4 Wormhole，机内 TP8、跨机 EP32。每秩四条有效请求，每条八个验证节点。一个窗口固定运行 24 步，合计 384 个请求步。

原单平面版已封板。 目录内含独立启动器、权重加载器、设备程序、CPU 参考和验收器。完整 12 窗冷启动实机验收记录见 原版归档（全部 384 请求步逐窗 0 差异、L1 保留区哨兵 0 改写、32 芯 L6 W13 驻留校验全绿、前后引用计数均为 `[0, 0, 0, 0]`）。4K、512K、1M 表示池容量，均从同一份 4,096 token 前缀开始，不能据此推断完整百万 token 历史的质量或耗时。

## 快速启动

在仓库根目录执行。第一条命令只检查本地配置。第二条同步本目录并检查四机身份、进程引用和只读资产。预检通过后再启动窗口。

```bash
pkg=models/demos/deepseek_v41_flash_v50_s2
python3 -B "$pkg/demo/demo.py" --ctx 1m --dry-run
export DSV41_CLUSTER_ROOT=/home/eswin/lb4-v41
bash "$pkg/demo/run_cluster.sh" --ctx 1m --dry-run
bash "$pkg/demo/run_cluster.sh" --ctx 1m --mode dspark --draft ctrl
```

## 实机验收基准

下表为原封板包在四台 LoudBox 上的**独立冷启动实测**（括号内为同配置源基线对照）。耗时单位为毫秒；所有窗口 384 个请求步的回执、提案、后缀与输出 token 均与参考窗口 0 差异。Hybrid 使用受控后缀语料，吞吐含已接受的后缀。

| 容量 | 工作负载 | Draft | 整步（源基线） | 固定设备（168 探针） | 每请求步输出 | 集群 token/s |
|---|---|---|---:|---:|---:|---:|
| 4K | DSpark | ctrl | **75.357** (76.073) | — | 2.2630 | **479.44** |
| 512K | DSpark | ctrl | **72.883** (73.143) | — | 2.3958 | **524.02** |
| 1M | DSpark | ctrl | **73.357** / 冷启动 72.873–72.980 (73.425) | **66.127** | 2.3958 | 510.29 / 冷启动 **527.44–529.54** |
| 1M | RAG | ctrl | **74.569** (75.679) | — | 3.6354 | **785.05** |
| 1M | Code/doc | ctrl | **74.301** (75.902) | — | 3.5026 | **758.56** |
| 1M | DSpark | sweet | **72.372** (72.740) | — | 2.4271 | **534.20** |

5 次交替冷启动复测（1M DSpark / Code/doc）全部通过，0 挂起，单窗 Draft 超 10 ms 均不超过 2/24。1M 固定设备在独立账本窗下实测 9 次重放中位数为 66.127 ms（原始设备墙钟 66.563 ms，见 [TTNN 耗时账本](reference/ttnn.md)），384/384 CPU 贪心核验 0 错。

## 目录

| 路径 | 用途 |
|---|---|
| [config](config) | 超参、网络、六份评估语料、只读前缀和各层程序布局 |
| [tt](tt) | 模型、生成器、通信、缓存、Host I/O 和分模块设备核 |
| [demo](demo) | Python 入口、四机同步和单秩启动 |
| [reference](reference) | CPU PyTorch 黄金参考和 [TTNN 耗时账本](reference/ttnn.md) |
| [tests](tests) | 静态门禁、固定比较窗口、集群验收与结果 |
| [utils](utils) | 引用计数、端口巡检、协调复位、权重核验 |

详见 [使用手册](USER_MANUAL.md)、[优化说明](OPTIMIZATIONS.md) 和 [运维与限制](OPERATIONS_AND_CAVEATS.md)。
