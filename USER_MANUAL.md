# 使用手册

## 环境和输入

控制端使用 Python 3.10 以上、Bash、OpenSSH、tar、gzip 和 shasum。四机以 eswin 用户通过管理网访问，内网 MPI 使用 eno1。设备端要求同一 Wormhole TTNN 构建、兼容的 UMD、Open MPI、g++ 的 C++20 和 OpenMP 支持、PyTorch 和 NumPy。每机需足够的内存映射原始权重和预触 Engram 表。按 [运维说明](OPERATIONS_AND_CAVEATS.md) 检查节点与端口。

在控制端设置 `DSV41_CLUSTER_ROOT`，值是四台机器上相同的只读资产根目录。默认值为 `/home/eswin/lb4-v41`。启动器为每个包版本创建单独的运行目录。实际 Python 搜索路径只添加同步后的包根和资产根下的 site。无需在控制端安装 TTNN。

| 资产 | 检查项 |
|---|---|
| 文本权重 | 每秩逐片查找第 02–48 片 `model-{n:05d}-of-00048.safetensors`。优先读取 `/data/models/DeepSeek-V4.1-Flash-1214/`，仅在文件缺失时回退到 `$DSV41_CLUSTER_ROOT/full41/checkpoint/`。rank 0 的第 02–47 片在主目录，第 48 片在回退目录。rank 1–3 的第 02–48 片均在回退目录。预检核对文件头及完整字节数，忽略 `.incomplete` 文件。纯文本不使用第 01 片视觉权重 |
| 分词器 | rank 0 从主目录读取 `tokenizer.json` 并核对 SHA-256。四秩核对随包压缩词表的 SHA-256 |
| 专家打包数据 | 资产根下 full41 的 packed 子目录，每秩 40 层 W13、W2 及元数据。预检检查尺寸，服务前单独核对驻留 SHA |
| seed4k01.pt | 位置与四秩哈希见 [资产配置](config/model_config.json) 的 assets。rank 0 广播 32 份提示和初始锚点 |
| [prefix](config/prefix) | 四份随包冻结的解码前 Draft 环，逐秩为 3×4×128×512 个 BF16，共 6 MiB。源自同一提示的预填充状态，导出前核对了每秩八芯副本。更换提示必须同时重新生成这些环 |
| 运行库 | 资产根中的 site、tt-metal 头文件和 Open MPI。主机 C++ 扩展按进程在临时目录构建 |

## CLI

以下命令从仓库根执行。指定输出目录时使用新的空目录，路径必须为绝对路径且位于包外。未指定时自动建立临时目录并打印位置。

```bash
pkg=models/demos/deepseek_v41_flash_v50_s2
export DSV41_CLUSTER_ROOT=/home/eswin/lb4-v41
python3 -B "$pkg/tests/test_static.py"
python3 -B "$pkg/demo/demo.py" --ctx 512k --mode rag --dry-run
bash "$pkg/demo/run_cluster.sh" --ctx 1m --dry-run
bash "$pkg/demo/run_cluster.sh" --ctx 4k
bash "$pkg/demo/run_cluster.sh" --ctx 512k --mode dspark --draft ctrl
bash "$pkg/demo/run_cluster.sh" --ctx 1m --mode code --audit
bash "$pkg/demo/run_cluster.sh" --ctx 1m --draft sweet
bash "$pkg/demo/run_cluster.sh" --ctx 1m --ledger
```

| 参数 | 默认 | 生效范围 |
|---|---|---|
| --ctx | 4k | 4k 使用短池和末 10 层压缩，512k、1m 使用长池和末 30 层压缩 |
| --mode | dspark | 另可选 rag、code，按容量加载对应语料，启用后缀检索和补位恢复 |
| --draft | ctrl | sweet 改用融合提案路径。不同 Draft 的提案和轨迹应对各自的固定窗口核验 |
| --audit | 关闭 | 增加常驻权重检查、主机解包和贪心路径核验，额外开销不能作为服务速度 |
| --ledger | 关闭 | 独立 1m dspark ctrl 窗口，固定第 12 步输入，进行九次设备重放 |
| --dry-run | 关闭 | Python 入口只解析本地配置。四机脚本还同步本目录、核对四台的只读资产和 refcnt，不启动推理 |

## Python API

```python
from models.demos.deepseek_v41_flash_v50_s2.demo.demo import run
from models.demos.deepseek_v41_flash_v50_s2.tt.model_config import RuntimeConfig

report = run(RuntimeConfig(ctx="1m", mode="dspark", draft="ctrl", dry_run=True))
print(report["profile"]["tail_layers"])
```

真实运行由启动器在每个 MPI 进程中调用同一 API。使用 `run` 时自动打开和关闭本秩 MeshDevice，rank 0 返回汇总。低层 API 在设备生命周期内构造 `DeepSeekV41FlashModel(device, config)`，调用一次 `run()`，并在 finally 中 `close()`。模型实例不可复用于第二个冷启动。

## 产物与验收

* `preflight_0.json` 至 `preflight_3.json` 列出缺失分片、打包权重层数和其他错误。`health.json` 记录包哈希、运行 ID、退出码和前后引用。`before.json`、`after.json` 为原始读数。
* `resident_input.json`、`resident_ready.json`、`resident_exit.json` 包含每芯磁盘与设备摘要和差异。复验失败时保留 `resident_failure.json`。检查文件内的 ok 和退出状态，不能仅凭文件名判定通过。
* `run.json` 的 by_rank 保存每步 paths、tokens、cache、suffix、proposed、refilled、ack_word 和分段秒数。generated 含初始锚点，吞吐分子不计锚点。各步取最慢秩完整时间后求中位数，独立窗口的吞吐按最慢秩墙钟计算。
* `sentinel.json` 记录按核、按秩扫描的 L1 区间与改写字数。`ledger.json` 保存时钟校准、时间戳、标记、输入树和九次回放的输出摘要。
* [golden.json](tests/golden.json) 仅由测试加载。六个比较窗口分别核对 24×16 个请求步。整步上限为 76.5、73.5、73.8 ms，1M 固定设备上限 66.5 ms（168 探针节区口径）。冷启动交替运行 1M 默认与 Code/doc，每窗 Draft 大于 10 ms 不超过两步。任何一次失败均保留。

```bash
pkg=models/demos/deepseek_v41_flash_v50_s2
campaign=$(mktemp -d)/campaign
python3 -B "$pkg/tests/test_cluster_parity.py" "$campaign" --launch --soak 10 > "$campaign.json"
python3 -B "$pkg/tests/test_cluster_parity.py" "$campaign" --soak 10
DSV41_EVIDENCE="$campaign" python3 -B -m pytest -p no:cacheprovider -q "$pkg/tests"
```

验收器还接受 3、4、5 次短复测。用 pytest 复核短复测时设置对应的 DSV41_SOAK。未提供实机证据目录时，pytest 跳过集群测试。单独检查文件可在包根运行 `shasum -a 256 -c manifest.sha256`。清单不包含自身。

## CPU 与故障定位

在 rank 0 上可运行 `python3 -B -m models.demos.deepseek_v41_flash_v50_s2.reference.reference_model --fallback-dir "$DSV41_CLUSTER_ROOT/full41/checkpoint" 1 2 3` 计算给定 token 序列的末位 top-1。该计算读取完整文本模型，成本较高。对同一冻结输入调用 `frozen_quality(reference, candidate)`，双方均为四份 32×129280 logits。要求最低 PCC 至少 0.995，128 行中至少 122 个 top-1 相同，每秩至少 30 个，平均 KL 小于 0.02。该门与完整轨迹逐项一致是两项独立检查。

| 症状 | 核验与处理 |
|---|---|
| 预检失败 | 逐秩检查 missing_shards 和 errors。只在白名单路径补全正确资产，禁止把残缺分片当作完整分片 |
| 引用非零或端口不互通 | 保存运行 ID 和四秩日志，按运维文档检查设备持有者、交换网络及复位条件 |
| W13 复核异常 | 比较磁盘、CPU 重排、设备三个摘要。先隔离异常芯片，不对失败窗口自动重试 |
| L1 哨兵变化 | 检查容量选择、CB 偏移、短池 gate_scratch、W2 分波和跨芯缓冲，禁止继续计时 |
| token 或提案分叉 | 核对 seed SHA、初始环、工作负载和 Draft 档位，比较首个错误请求步的父子关系和缓存 |
| 速度未通过 | 分别查看服务、设备账本及四秩最大 Draft 耗时，排除把审计、主机等待混入设备时间的情况 |
