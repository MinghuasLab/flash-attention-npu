# ATK-FOR-FA910v3

本目录是测试工程在本仓库中的副本（来源 `gitcode.com/QieShi09/ATK-FOR-FA910v3` 的 `4a604aa`）。CI 直接运行 `bash atk/ci.sh`，不再 clone 该仓库。镜像里已有 `atk` 时直接使用；没有时 `atk_ci.sh` 才安装 `wheels/` 中的包。

使用 ATK 验证 Ascend 910 上的 FlashAttention NPU v3，包含 YAML、参数范围、约束生成器、CPU 双参考、ATK 执行插件及生成后的 **2334 个 case**。

| 场景 | Case 数 |
|---|---:|
| Dense BSND/BNSD | 668 |
| 普通 TND（varlen） | 666 |
| KV cache Dense BSND | 250 |
| KV cache Dense TND | 250 |
| KV cache Paged BSND | 250 |
| KV cache Paged TND | 250 |

用例定义和 ATK JSON/CSV 纳入版本管理；smoke / 全量运行结果、日志、张量数据、缓存、虚拟环境及编译产物由 `.gitignore` 排除。

## 环境准备

算子源码和匹配的 `flash_attn_npu_3` 扩展需要单独准备。本测试仓库不包含算子二进制。

```bash
cd atk
conda activate <your-conda-env>
source /path/to/cann/set_env.sh
export ATK_PYTHON="$(command -v python)"
export ATK_EXECUTABLE="$(command -v atk)"
export PATH="$(dirname "$ATK_EXECUTABLE"):$PATH"
export FA_REPO=/path/to/flash-attention-npu
```

### 自动选择所有空闲卡执行全部 case

```bash
atk_run_root="$PWD/ATK_flash_attn_npu_v3_20261030/runs/auto_$(date +%Y%m%d_%H%M%S)"
bash ATK_flash_attn_npu_v3_20261030/run_auto.sh \
  --repo "$FA_REPO" --api all --run-dir "$atk_run_root"
```

默认选择所有检测到的空闲卡，将 2334 个 case 按 `case_id % 实际卡数` 分成互不重复的分片；只有一张空闲卡时会执行全部 case，无空闲卡时退出提示。每张卡都通过 ATK 独立运行，结束后自动生成合并报告。恢复原运行时添加 `--resume`，保留原设备与分片。

可用 `--max-devices N` 设置任意正整数上限；默认不限制，即使用所有空闲卡。例如限制最多四张：

```bash
bash ATK_flash_attn_npu_v3_20261030/run_auto.sh \
  --repo "$FA_REPO" --api all --max-devices 4 \
  --run-dir "$PWD/ATK_flash_attn_npu_v3_20261030/runs/auto4_$(date +%Y%m%d_%H%M%S)"
```

空闲卡不足 N 张时使用实际可用卡数；按 `case_id % 实际卡数` 分片，case 不重复、不遗漏。`--max-devices 1` 强制只选一张。恢复时沿用原设备和分片，卡数不会因新参数改变。

### 单卡全量

```bash
bash ATK_flash_attn_npu_v3_20261030/run.sh \
  --repo "$FA_REPO" --device 0 --api all \
  --run-dir "$PWD/ATK_flash_attn_npu_v3_20261030/runs/full_$(date +%Y%m%d_%H%M%S)"
```

### 重新生成 case

```bash
conda activate <your-conda-env>
source /path/to/cann/set_env.sh
"$ATK_PYTHON" ATK_flash_attn_npu_v3_20261030/host_only_audit_20261029/generate.py \
  --cores 20 --replace-manifests
```

参数范围见 [`sampling.json`](ATK_flash_attn_npu_v3_20261030/host_only_audit_20261029/sampling.json)，跨参数约束见 [`specs.py`](ATK_flash_attn_npu_v3_20261030/host_only_audit_20261029/specs.py)。生成后的 case 位于 `host_only_audit_20261029/result/<场景>/json/all_<场景>.json`；各场景 manifest 位于 `manifests/`。

更多 smoke、复现、报告和环境说明见 [工程使用文档](ATK_flash_attn_npu_v3_20261030/README.md)。所有命令从测试仓库根目录执行，`--repo` 指定独立的 `$FA_REPO`。普通三场景 case 0 及新增 KV cache Dense/Paged TND 的基础 smoke 已通过 ATK；不代表全量配置均已通过。


## 全局进度

自动入口每 5 秒统一输出一次全局进度，包含完成数 / 2334、百分比、通过、失败、错误、剩余数以及每张卡的状态。失败记录带卡号并单独打印一次。逐例 worker 日志保存在 `device_<卡号>/worker.log`。

对于已经启动的旧运行，可以另外查看统一进度：

```bash
"$ATK_PYTHON" ATK_flash_attn_npu_v3_20261030/host_only_audit_20261029/progress.py \
  /path/to/runs/auto_YYYYMMDD_HHMMSS
```

`--once` 只输出一次，`--interval 10` 设置刷新间隔。`remaining`（旧输出中的 `not_executed`）表示尚无最终结果的 case，包括排队或执行中的 case。运行结束仍有剩余时，应检查 worker 是否提前退出。
