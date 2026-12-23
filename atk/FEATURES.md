# FA2、FA3、FA4 精度测试

三个版本共用 `fa3/reference/reference.py`，FA2 和 FA4 的入口负责接口映射。每条用例固定输入和随机种子。`runner/execution.py` 调用本版本的公开算子，`report/standard_accuracy.py` 在同一份输入上计算并比较两路参考结果。

- Golden 用 FP64 计算，在输出转换发生溢出的位置保留目标类型的有符号 Inf，其余位置保留 FP64 数值。
- Benchmark 模拟 FP32 累加、分块在线 Softmax、PV 输入舍入、Dropout 缩放和最终写回。它不读取被测算子的输出作为数值参考。FA2 Dropout 使用本次调用的 RNG 状态，并在有返回概率时核对有效位置的符号位。
- ATK 在 910 已初始化的 NPU 进程中为 FP16 Dropout 调用独立的向量 Exp、Log、Div，保存两份参考供后续阶段复用。单独调用参考函数默认用 CPU。可用 `FA_ATK_VECTOR_DEVICE=npu:0` 指定当前进程可见的逻辑卡，用空字符串强制 CPU。CPU 和设备向量运算在 FP16 溢出边界可能给出不同结果。
- LSE 哨兵和 NaN 需三路一致。普通输出出现 Inf 时，NPU 与 Benchmark 必须匹配。Golden 可因输出舍入位于边界另一侧。只在三路共同有限的位置计算误差比例。全部为空或只有特殊值时检查原始形状与特殊值，给数值比较器传入等值占位符。KV 缓存逐元素检查。调度信息通过实际消费和输出检查验证，未逐字节比较内部计划。

## 生成用例

默认采样保留原有分布。扩展采样可通过 `--features 910` 或 `--features 950` 选择。FA2 仅提供 910 后端。以下命令覆盖本地生成的清单。

```bash
for v in 2 3 4; do
  python atk/fa${v}/cases/generate.py --cores 24 --seed 20261223 --count 300 \
    --features 910 --replace-manifests
done
```

仅生成规格时增加 `--freeze-only`。单独运行默认采样时去掉 `--features 910`。已安装 ATK 的 `cv_fused_double_benchmark` 扩展和对应算子时，可以直接运行完整流程。

```bash
FLASH_ATTN_BUILD_NPU=910 bash atk/ci.sh fa3 --features 910 --repo "$PWD" \
  --no-build --seed 20261223 --count 300 --device 0 --out /tmp/fa3-910
```

## 可配置的功能

| 范围 | 参考计算和执行入口 |
|---|---|
| 公共 | FP16、BF16，MHA/MQA/GQA，定长、变长、因果和局部窗口，Softcap，自定义 scale，LSE，前向及受支持的反向，非连续输入和 BNSD |
| FA2 | QKV/KV Packed 及对应变长接口，ALiBi，两类 Dropout 布局，Paged Varlen，KV Cache、Append 和调度信息 |
| FA3 | `seqused_q/k`，密集和位打包自定义掩码，TND 和 BSND 查询的 KV Cache，分页、追加和调度信息，Split-KV，Combine。910 支持通过固定长度 `qkvpacked` 选项检查接口模块中的 Packed 实现 |
| FA4 | 分页变长、调度信息，910 上的 Sink，Combine 的可选 LSE、预分配输出、虚拟批索引和长度参数 |
| FA3/4 的 MLA | 910 的 `qv` 吸收式解码，独立的 Q/K 和 V 头维度。梯度范围由后端决定 |
| 950 扩展 | FA3/4 的 FP8 E4M3FN 与每批、每 KV 头的反量化系数。FA4 的 MXFP8 分组系数、Flex 分数和掩码回调、辅助张量与标量、块稀疏、混合 BSND/TND 和 Flex 的 LSE 上游梯度 |

`feature_cases.py` 提供可复现的代表性组合。接口接受某个参数不保证任意组合都能运行，限制以对应后端为准。FA3 的分页变长查询通过 `flash_attn_with_kvcache` 进入。FA4 Combine 的 `cu_seqlens` 和 `seqused` 仅参与参数检查，当前内核仍处理全部行。

Flex 扩展样例在 `fa4/runner/flex_features.py` 定义设备回调。自定义算子逻辑需要提供等价的 PyTorch `score_mod_ref` 或 `mask_mod_ref` 交给参考函数。参考实现不会自动翻译任意 TLA 程序。FP8 Benchmark 用于模拟舍入和缩放，仍需在 950 上核验硬件细节。

FA2 的四个 KV/QKV Packed 接口和 FA3 的 `qkvpacked` 用例只测试公开入口收到连续张量的场景。生成和复用清单时拒绝显式跨步输入。算子内部拆分连续 Packed 张量后产生的视图仍属于正常 Packed 测试范围。独立 Q/K/V 接口保留跨步用例。

## BNSD 用例范围

ATK 的 `layout="BNSD"` 指 Q、K、V 按 `[B,N,S,D]` 存储，以 `[B,S,N,D]` 转置视图传入公开接口。只有实际能按 BNSD 读取的组合才计入覆盖。下表适用于 FA2 的 910 后端，以及 FA3、FA4 的 910 和 950 原生后端。

| ATK 调用路径 | FA2 | FA3 | FA4 |
|---|---|---|---|
| `fixed` 定长独立 Q/K/V 前向 | 支持 | 支持 | 支持 |
| `fixed` 经公开接口触发 autograd 反向 | 拦截 | 拦截 | 拦截 |
| `kvcache` 四维 Q、非分页、无追加 | 支持 | 支持 | 无此入口 |
| `scheduler` 生成元数据后的实际计算 | 仅非分页缓存前向 | 随 `kvcache` 校验 | 拦截，走变长接口 |
| 变长、QKV/KV Packed、Combine、分页 KV、Append-KV | 均不生成 BNSD | 均不生成 BNSD | 均不生成 BNSD |

- `get_scheduler_metadata` 本身只接收尺寸和调度参数。分页缓存的 `page_layout="BNBD"` 独立于稠密 Q/K/V 布局。950 的 FA4 Flex 和 MXFP8 公开路径会整理成连续 BSND 或 TND，不计入 BNSD 覆盖。
- FA2 的反向明确拒绝 BNSD。FA3/4 底层直接反向可以接收具有 BNSD 存储的 BSND 视图，但当前公开前向保存了换轴后的 Q/K/V，不能直接用于这条 autograd 路径。
- 空存储、FA2 的单头或单 token 输入无法触发预期的布局检测。扩展采样还会将任意跨步输入和 BNSD 分开测试。
- 910 上 FA2 带调度信息的缓存和 FA3 不带调度信息的缓存存在已知窗口问题。主机侧按 KV 头数判断左窗口是否覆盖全序列，当 `kv_heads - 1 <= window[0] < capacity - 1` 时会把有限窗口当作无限。ATK 对这两个组合单独报错，其他路径仍覆盖局部窗口。算子修复后应复核此限制。

生成器在写入清单前校验。复用旧清单或直接运行 `atk case` 时也会检查布局。非法组合会报告版本、接口、ID 和原因，使用 `--replace-manifests` 可重新生成清单。

## CPU 单元测试

```bash
python -m pytest -q atk/test_reference_features.py atk/test_case_layout.py
```
