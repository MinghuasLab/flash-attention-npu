# ATK 随机种子精度巡航 — CI 对接文档

## 1. 这是什么

每周凌晨自动跑一轮**随机种子**的 ATK 精度全量：随机生成 N 个 case（默认 2000）对指定分支构建执行，
任何非 passed 即置红。种子随机但全程留痕，任意一次运行都可以一条命令复现。

## 2. 交付物（就两样）

| 物件 | 说明 |
|---|---|
| **docker 镜像** | 直接用现有 `fa-npu-ci:910b-cann9.1-torch2.9`，runner 上已有，**无需传输/改动**。ATK 缺失时脚本自动从 harness 仓库 `wheels/` 离线安装 |
| **`ci.sh`**（稳定入口） | 仓库根 `ci.sh`：主仓 workflow 只调它；flavor 表分发到具体目录。新增 910v4/新流程 = 本仓库加一行 case + 一个目录，**主仓 workflow 永不改** |
| **`atk_ci.sh`**（具体实现） | `ATK_flash_attn_npu_v3_20261030/atk_ci.sh`（flavor `910v3`），自足脚本：拉取算子仓库 → 构建 v3/910 → 随机种子生成 case → 执行 → 失败聚类 → 归档 |

## 3. 容器内一条命令（已在本机该镜像中端到端 smoke 通过）

```bash
docker run --rm --network host \
  --device /dev/davinci<N> --device /dev/davinci_manager \
  --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v <本仓库路径>:/ws/harness \
  -v <输出目录>:/ws/out \
  fa-npu-ci:910b-cann9.1-torch2.9 \
  bash -c 'source /usr/local/Ascend/ascend-toolkit/set_env.sh;
           bash /ws/harness/ci.sh'
```

注意：外层 `ci.sh` 默认选择 `910v3`，内层脚本默认使用 `main`、2000 个 case，并在 harness 的 `runs/` 下生成输出目录，因此主仓调用时无需传任何参数。容器内没有 npu-smi（驱动工具），自动选卡可能不可用；runner 应通过 Docker 的 `--device` 固定透传专用 NPU。

## 4. workflow 草稿（放入算子仓库 `.github/workflows/`，标 TODO 处按 runner 约定改）

```yaml
name: NPU ATK Random Sweep

# 每周北京时间周日 02:00 随机种子精度巡航；也可手动触发指定 seed/count/ref。
# 被测对象跟随宿主仓库（${GITHUB_REPOSITORY}，与原有 CI 同惯例；workflow 放主仓即测主仓 origin/main）；
# 临时测其他分支用手动触发传 ref，脚本裸跑时默认上游 MinghuasLab。
# 产物 artifact 保留 90 天，含 seed、随机清单、逐例结果、失败聚类与复现命令。

on:
  schedule:
    - cron: '0 18 * * 6' # UTC Sat 18:00 == Beijing Sun 02:00
  workflow_dispatch:
    inputs:
      seed:
        description: 'master seed (blank = random)'
        required: false
        default: ''
      count:
        description: 'total cases (evened out)'
        required: false
        default: '2000'
      ref:
        description: 'operator ref to test'
        required: false
        default: 'main'

permissions:
  contents: read

env:
  ATK_CI_REF: ${{ github.event.inputs.ref || 'main' }}
  ATK_CI_COUNT: ${{ github.event.inputs.count || '2000' }}
  ATK_CI_SEED: ${{ github.event.inputs.seed }}
  CI_DOCKER_IMAGE: fa-npu-ci:910b-cann9.1-torch2.9
  # TODO(CI 集成人): runner 上的工作区与 harness 克隆路径按现有 npu_benchmark.yml 约定调整
  CI_WORKSPACE: /data/ci/atk-random

jobs:
  atk-random:
    name: ATK random sweep (910B)
    runs-on: '["self-hosted", "linux", "arm64", "npu", "flash-attention-npu"]'
    timeout-minutes: 240
    steps:
      - name: Prepare workspace
        run: |
          mkdir -p "$CI_WORKSPACE/atk_out"

      - name: Run sweep in container
        run: |
          cd "$CI_WORKSPACE"
          # TODO(CI 集成人): NPU 卡号与透传写法沿用 ci/run_ci_container.sh 的既有约定
          docker run --rm --network host \
            --device /dev/davinci6 --device /dev/davinci_manager \
            --device /dev/devmm_svm --device /dev/hisi_hdc \
            -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
            -v "$GITHUB_WORKSPACE/atk:/ws/harness" \
            -v "$CI_WORKSPACE/atk_out:/ws/out" \
            "$CI_DOCKER_IMAGE" \
            bash -c 'source /usr/local/Ascend/ascend-toolkit/set_env.sh;
                     bash /ws/harness/ci.sh'

      - name: Upload artifacts
        if: always()
        uses: actions/upload-artifact@v4
        with:
          name: atk-random-${{ github.run_id }}
          path: ${{ env.CI_WORKSPACE }}/atk_out/
          retention-days: 90
          if-no-files-found: error
```

## 5. 产物布局（artifact 内容）

```
atk_out/
├── seed                 # 本次主种子（裸数字，机器可读）
├── seed.log             # 单行摘要：seed PASS/FAIL total passed ref so count
├── build_info.json      # 算子 git ref/sha、.so sha256、harness 版本、设备
├── manifests/           # 本次随机生成的清单（复现必需）
├── manifests_frozen/    # 冻结清单快照（脚本结束会自动还原，此为留档）
├── clone.log / build.log / generate.log / run.log
├── run/                 # ATK 运行目录（summary.json、逐例 results、失败 case 张量证据）
├── classify.json        # 失败聚类（按 api + 失败输出 + 阶段）
├── report.txt           # 人读报告，含每个失败 case 的单例复现命令
└── summary.json
```

## 6. 复现一次运行

```bash
# 1) 用 artifact 中的 seed + manifests 在任意环境重放
python host_only_audit_20261029/generate.py --cores 20 --replace-manifests --seed <SEED> --count <COUNT>
# 2) 全量或单例
bash run.sh --repo <repo> --device <dev> --api all
bash run.sh --repo <repo> --device <dev> --api <api> --case-id <id>   # report.txt 里已列好
```

## 7. atk_ci.sh 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--out DIR` | harness runs/ 下时间戳目录 | 输出目录 |
| `--seed N` | 随机 | 主种子，写入 seed / seed.log / build_info.json |
| `--count N` | 2000 | 总 case 数（按 API 偶数分摊） |
| `--ref REF` | main | 被测分支，默认主仓 origin/main |
| `--repo PATH` | 无（clone） | 本地算子仓库，跳过拉取（调试用） |
| `--repo-url URL` | MinghuasLab/flash-attention-npu（主仓） | 克隆源；测 fork 分支时传 fork 地址 |
| `--harness PATH` | 脚本所在目录 | 本地 harness |
| `--device N` | 自动选卡 | 物理卡号；容器内必须指定 |
| `--no-build` | 构建 | 跳过构建（本地已有 .so 时） |
| `--seed-log FILE` | harness runs/seed_history.log | 跨周种子账本（每次追加一行） |

## 8. 其他说明

- 脚本结束时**自动还原冻结清单**（668/666/1001 例），本地与 CI 共用一份 harness 也不会互相污染。
- 随机种子每轮探索新参数组合，历史全绿基线不适用；判定标准即"本轮是否全过"，失败聚类见 classify.json。
- 退出码：全部通过为 0，存在 failed/error 为非 0，CI 直接按退出码置红。
