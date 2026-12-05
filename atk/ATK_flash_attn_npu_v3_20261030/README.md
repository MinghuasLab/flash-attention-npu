# FlashAttention NPU v3 ATK 测试工程

使用 ATK 对当前仓库的 `flash_attn_npu_3` 做精度测试。流程为 YAML / 约束生成器 → `atk case` 生成 JSON → `atk task` 执行 NPU 和 CPU 双参考比较 → 输出报告。`run.sh` 是 ATK 的批次运行入口。

当前冻结清单共 **2334 个 case**，种子为 `20261029`：

| 场景 | API | 总数 | FP16 | BF16 |
|---|---|---:|---:|---:|
| fixed | `flash_attn_func` | 668 | 334 | 334 |
| varlen | `flash_attn_varlen_func` | 666 | 333 | 333 |
| kvcache | `flash_attn_with_kvcache` | 1000 | 500 | 500 |

另有 **1 个冻结清单之外的补充守卫 case**（kvcache id=1000，seed `20261030`）：TND + paged + causal + append-KV + `num_splits=4`（flash-decode 分裂），覆盖冻结清单中不存在的 `append && num_splits>1` 写回组合；全量运行按 `--api all` 时会一并执行（kvcache 实际 1001 个，总计 2335）。

Dense、varlen 包含前向和适用配置的反向比较；物理 KV 轴为空的配置只做前向，约束器禁止其启用反向；KV cache 比较输出和缓存内容。Varlen 覆盖 `seqused_q/k`，KV cache 覆盖连续 / 分页缓存、追加 KV 和 scheduler metadata。当前清单不代表 v3 全部接口和参数组合均已覆盖；KV cache 的 Dense/Paged 均包含 BSND 和 TND；TND 当前使用等长 packed Q。

## 环境准备

以下命令从本测试仓库根目录执行。先激活已安装 PyTorch、torch_npu 和 ATK 的 conda 环境，并加载与算子构建匹配的 CANN 环境；替换示例中的占位路径：

```bash
cd /path/to/ATK-FOR-FA910v3
export FA_REPO=/path/to/flash-attention-npu
conda activate <your-conda-env>
source /path/to/cann/set_env.sh
export ATK_PYTHON="$(command -v python)"
export ATK_EXECUTABLE="$(command -v atk)"
export PATH="$(dirname "$ATK_EXECUTABLE"):$PATH"
```

`run.sh` 默认使用当前 `python`，ATK 入口默认从 PATH 查找，也可用上述变量显式指定。`ASCEND_ENV_FILE` 可覆盖默认 CANN 环境脚本。`--device` 是物理 NPU 编号。

`--repo` 必须指向含 `flash_attn_npu_3` 及匹配当前 Python 接口的扩展 `.so` 的源码仓库。如果更新了接口 / C++ 源码，先构建对应扩展：

```bash
(cd "$FA_REPO" && FLASH_ATTN_BUILD_VERSION=v3 FLASH_ATTN_BUILD_NPU=910 \
  "$ATK_PYTHON" setup.py build_ext --inplace)
```

其他机器可用 `PYTHON=/path/to/python bash ATK_flash_attn_npu_v3_20261030/setup.sh` 安装随包 ATK wheel；该脚本创建 `.venv`，之后需显式将 `ATK_PYTHON` 和 `ATK_EXECUTABLE` 指向该虚拟环境的入口。

## 生成 2334 个 case

已包含生成后的 YAML、manifest 和 ATK JSON。需要重新生成时执行：

```bash
"$ATK_PYTHON" ATK_flash_attn_npu_v3_20261030/host_only_audit_20261029/generate.py \
  --cores 20 --replace-manifests
```

生成器内部调用 `atk case`。`--replace-manifests` 会覆盖冻结清单，应在新运行前使用；恢复历史运行时必须保持原清单。当前参数按 20 个 AI Core 生成，换设备时需核对分页 split 等限制。

## ATK smoke：三个场景各一个 case

```bash
atk_smoke_root="$PWD/ATK_flash_attn_npu_v3_20261030/runs/smoke_$(date +%Y%m%d_%H%M%S)"
for api in fixed varlen kvcache; do
  bash ATK_flash_attn_npu_v3_20261030/run.sh \
    --repo "$FA_REPO" --device 0 --api "$api" --case-id 0 \
    --run-dir "$atk_smoke_root/$api"
done
```

三个 case 已在 `runs/rebuilt_smoke/` 通过 ATK 验证，其中 fixed / varlen 包含反向。`--case-id 0` 只验证该 case；`--smoke` 则按运行器定义的功能标签选取多个 case，不等价于每场景一个。

## ATK 全量运行

```bash
atk_full_root="$PWD/ATK_flash_attn_npu_v3_20261030/runs/full_$(date +%Y%m%d_%H%M%S)"
bash ATK_flash_attn_npu_v3_20261030/run.sh \
  --repo "$FA_REPO" --device 0 --api all --run-dir "$atk_full_root"
```

全量串行执行 2334 个 case。仅运行一个场景时将 `--api all` 改为 `fixed`、`varlen` 或 `kvcache`。运行器返回 0 表示所选 case 全部通过；ATK 的 `task success` 仅表示任务流程完成，精度结论应查看汇总。

中断后使用原运行目录和相同参数恢复：

```bash
bash ATK_flash_attn_npu_v3_20261030/run.sh \
  --repo "$FA_REPO" --device 0 --api all --run-dir "$atk_full_root" --resume
```

## 单例复现与报告

```bash
bash ATK_flash_attn_npu_v3_20261030/reproduce.sh varlen 0 \
  --repo "$FA_REPO" --device 0 \
  --run-dir "$PWD/ATK_flash_attn_npu_v3_20261030/runs/reproduce_varlen0_$(date +%Y%m%d_%H%M%S)"

"$ATK_PYTHON" ATK_flash_attn_npu_v3_20261030/host_only_audit_20261029/report.py "$atk_full_root"
```

运行目录保存逐例 `results/*.json`、`cases/<场景>/<ID>/`、批次日志及 ATK 原生报告。报告脚本生成 `REPORT.md`、`report.xlsx`、`results.csv` 和 `results.json`。失败、执行错误、未执行分别统计。通过 case 默认清理大张量文件；设置 `FLASH_V3_KEEP_PASS_DATA=1` 可保留。

## 目录说明与支持限制

- `host_only_audit_20261029/`：当前 v3 生成器、执行器、CPU 参考和报告工具；目录名沿用原包。
- 其下 `configs/`、`manifests/`、`result/`：YAML、冻结参数及 ATK 生成文件。
- `upstream/`、`wheels/`：随原包附带的 ATK 源码和 wheel；可使用已安装 ATK 或自行准备的 ATK 源码仓库。
- `environment/`、`operator_patch/`、`CHECKSUMS.sha256`：原 v2 包的历史记录，不是当前 v3 构建身份或文件校验。每次运行的实际源码 / 扩展摘要记录在运行目录的 `environment.json`。
- `smoke_v3.py`：早期直接接口诊断脚本；ATK 验证使用上面的 `run.sh`。

当前 910 后端明确拒绝 rotary、descale、leftpad、非零 `attention_chunk` 和 `pack_gqa=True`，这些不属于本精度清单中的合法配置。`pack_gqa=None/False` 已纳入生成配置。精度以当前设备实际运行结果为准，三个 smoke 通过不代表全量已通过。

比较器保留 FP64 高精度 CPU 参考和低精度参考；`dq/dk/dv` 的最小绝对容差为 `5e-5`，前向输出和 LSE 的最小绝对容差为 `1e-5`。窗口归一化按 910 后端的声明 KV 长度上界处理。

## 自动选择空闲卡并全量运行

完成前面的环境配置后，推荐使用自动入口：

```bash
atk_auto_root="$PWD/ATK_flash_attn_npu_v3_20261030/runs/auto_$(date +%Y%m%d_%H%M%S)"
bash ATK_flash_attn_npu_v3_20261030/run_auto.sh \
  --repo "$FA_REPO" --api all --run-dir "$atk_auto_root"
```

默认选择所有健康、AICore 利用率为 0 且无运行进程的物理卡，并排除被本工程文件锁占用的卡。两次设备观测均空闲才纳入候选。自动入口把 2334 个 case 按 `case_id % 实际卡数` 分片；仅发现一张空闲卡时自动使用这一张运行全部 case。没有空闲卡会退出并提示稍后重试。设备状态可能被其他程序改变，文件锁仅协调使用同一锁协议的本工程任务。

每个 worker 都通过 ATK 执行，终端由主进程每 5 秒统一打印全局完成量 / 总数、百分比、通过 / 失败 / 错误 / remaining，以及每张卡的进度。失败详情额外打印一次，带物理卡号。worker 的详细输出保存到 `device_<卡号>/worker.log`，避免多进程逐例输出交错。各卡日志、原生 ATK 报告和结果位于 `device_<物理卡号>/`。结束后根目录生成 `summary.json`、`REPORT.md`、`report.xlsx`、`results.csv` 和 `results.json`，复现命令使用各 case 的实际卡号。`auto_plan.json` 保存设备和分片计划。

可用 `--max-devices N` 设置任意正整数上限；默认不限制卡数，即使用所有检测到的空闲卡。例如限制为最多四张：

```bash
bash ATK_flash_attn_npu_v3_20261030/run_auto.sh \
  --repo "$FA_REPO" --api all --max-devices 4 \
  --run-dir "$PWD/ATK_flash_attn_npu_v3_20261030/runs/auto4_$(date +%Y%m%d_%H%M%S)"
```

空闲卡不足 N 张时使用实际可用数量，按 `case_id % 实际卡数` 分片。只使用一张时设置 `--max-devices 1`。恢复运行使用原目录：

```bash
bash ATK_flash_attn_npu_v3_20261030/run_auto.sh \
  --repo "$FA_REPO" --api all --run-dir "$atk_auto_root" --resume
```

恢复会保留原设备和分片，需要原设备均空闲。已有单卡 `run.sh` 运行目录应继续使用原入口恢复。


### 查看已经启动的自动运行进度

旧版本已启动的进程不会自动切换新的输出方式，可以另开终端查看统一进度：

```bash
"$ATK_PYTHON" ATK_flash_attn_npu_v3_20261030/host_only_audit_20261029/progress.py \
  /path/to/runs/auto_YYYYMMDD_HHMMSS
```

默认每 5 秒刷新；`--once` 只打印一次，`--interval 10` 改为每 10 秒。快照保存为运行目录的 `progress.json`。`remaining` / `not_executed` 表示尚无最终结果的 case（运行时包括排队或正在执行的 case）；若任务进程提前退出，这些 case 会继续计为未完成，不会被算作通过。旧输出中的每卡 `not_executed` 是该卡整个分片的剩余量，并非仅当前 batch 的剩余量。
