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

## CPU 单元测试

```bash
python -m pytest -q atk/test_reference_features.py
```
