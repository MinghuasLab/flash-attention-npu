# CATLASS DSL FlexAttention BF16/FP16 Decode Stream-K 与极速派发优化说明

| 项 | 内容 |
|---|---|
| 范围 | `flash_attn_npu_4/catlass_dsl` BF16 / FP16 **Decode 前向推理（`1 <= Sq <= 16`）** |
| 目标硬件 | Ascend 950（`DAV_3510`，28 Cube / 56 Vector，满频 `1650 MHz`） |
| 涉及文件 | `kernels/flash_decode_arch35.py`、`runtime.py`、`interface.py`、`tests/catlass_dsl/test_flash_decode.py` |
| 兼容保证 | 不修改 `interface.py` 公开函数签名，保留原有 `flash_decode_kernel` + `flash_decode_combine_kernel` 作为小任务与非对齐尾部回退路径 |

---

## 1. 优化背景与瓶颈定位

在此前的第一轮 Split-KV 优化（`flash_decode_kernel` + `flash_decode_combine_kernel`）之后，BF16/FP16 Decode 相比旧 Prefill 通用路径已提速 `1.5×–10.3×`，但在主流大模型 32K Decode（`1.04×–1.15×`）与短 KV 2K Decode（`2.24×`）上仍微幅落后 `ops-transform`。通过 `msprof op`（1650 MHz）与 Host `cProfile` 联合定位，核心瓶颈分为设备侧与宿主侧两类：

1. **设备侧三大瓶颈**：
   - **Split-KV 核间波次偏斜 + 二次启动开销**：在 28 核上采用 `Split-KV` 时，当 `gcd(28, num_splits) > 1`（如 `num_splits=7`）会导致高负载分片集中到部分核心，实测产生核间偏斜；同时需要 `torch.empty` 分配中间 `o_part`/`lse_part` 并二次启动 `flash_decode_combine_kernel`。
   - **行主序 Softmax 水平归约拖累 MTE2 饱和度**：`flash_decode_kernel` 在 UB 中按 `S[BM, BN]` 行主序做水平 `reduce`，`Dec 128 32K` 下 `aiv_vec_time` 达 `952.4 us`（占核时 `66.1%`），把 Cube 搬运占比 `aic_mte2_ratio` 拖低至 `93.06%`（存在约 `100 us` 气泡）。
   - **`D=256` 场景 MTE2 搬运粒度减半**：旧路径按 `128` 维分块搬运，使 `256/256` 场景的 `aic_mte2_instructions` 翻倍至 `9,346` 条（单条 `16 KB`）。
2. **宿主侧固定派发开销（`140–151 us`）**：
   - 每次调用经过 `_flash_attn_fixed` → `_flash`（含 `autograd_func.apply`）→ `_prepare_config` → `_validate` → `_launch`，以及 7 路张量各构造 13 字段动态 `memref` 描述符（`_TensorBinding.build_memref_launch_fields()`）和 6 个标量逐一封包，导致仅 Host 侧就消耗 `140–151 us`（`MiniMax-M3 Sk=2048` 全程 `ops-transform` 仅 `~80 us`）。

---

## 2. 到底怎么实现的：核心方案设计

### 2.1 设备侧：单次启动 Stream-K 转置内核（`flash_decode_streamk_kernel`）

在 `flash_attn_npu_4/catlass_dsl/kernels/flash_decode_arch35.py` 中新增 `flash_decode_streamk_kernel` 及配套子函数（`_sk_stage_q_to_l1_t`、`_sk_load_kv_zn`、`_sk_kq_mmad_t`、`_sk_vp_mmad_chunk_t`、`_sk_softmax_cast_t`），固定采用 `BM = 32`、全 28 个复合核满载执行：

1. **28 核连续 Stream-K KV 块切分 + 核内边界归约（单次启动）**：
   - 触发条件（位于 `runtime.py`）：`Sk >= 2 * bn`、`Sk % bn == 0` 且 `B * Hkv * ceil(G * Sq / 32) >= 28`（其中 `bn = 256` 用于 `max(Dqk, Dv) <= 128`，`bn = 128` 用于 `256`）。
   - 将总工作量 `total_work = base_tasks * (Sk // bn)` 按连续区间 `[g_begin, g_end)` 均分给 28 个核，任意两核工作块差 `<= 1`，彻底消除 Split-KV 波次尾效应。
   - **零额外 Kernel 启动**：落在单核内部的完整序列（`orig_kb_begin == 0 and orig_kb_end == total_kv_blocks`）直接由该核完成归一化与类型转换后写回 BF16/FP16 `out` 与 FP32 `lse`；跨核拆分的边界序列（全芯片最多 `27` 个）先将 FP32 中间结果写入常驻 L2 的 `~1.8 MiB` 复用缓冲 `o_part`/`lse_part`，随后全部 56 个 AIV 通过硬件全核屏障
     ```python
     tla.cross_core_set_flag(bar_all, tla.pipes.MTE3)
     tla.cross_core_wait_flag(bar_all, tla.pipes.MTE2)
     ```
     确保全芯片 MTE3 写回可见，由 `core_id < core_num - 1` 的核在**同一次 Kernel 内**完成两路在线归并并写回最终 BF16/FP16 `out` 与 `lse`，彻底取消第二次 `flash_decode_combine_kernel` 启动。
2. **转置计算流与全垂直 SIMD Softmax（`S^T = K @ Q^T`、`O^T = V^T @ P^T`）**：
   - Cube 端通过 `_sk_kq_mmad_t` 直接计算 `S^T = K @ Q^T`（形状 `[BN, 32]`）和 `_sk_vp_mmad_chunk_t` 计算 `O^T = V^T @ P^T`（形状 `[Dv_chunk, 32]`）。
   - AIV `sub_block_idx == 0` 只需沿 `BN` 维做**全垂直 64-lane SIMD** 在线 Softmax（`_sk_softmax_cast_t`），消除全部行主序水平归约和 `DIST_BRC_B32` 标量广播；Epilogue 阶段使用 `tla.gather` 按 64-lane 向量化收集转置回 `[valid_m, Dv]` 并以 `DIST_PACK_B32` 连续写回 `out`。
3. **64 KB 单指令 `L1 zN` 整行块搬运（`_sk_load_kv_zn`）**：
   - 对 `D ∈ {64, 128, 256}` 在 `bn = 256`（`D <= 128`）或 `bn = 128`（`D = 256`）下均采用单条 `tla.copy(L1_zN(bn, dim), GM_RowMajor)`，将 `D = 256` 的单条 MTE2 搬运粒度从 `16 KB` 翻倍至 `32 KB`，MTE2 指令数直接减半。
4. **Prologue `K[kb_begin]` 预取与 `Q` 搬运重叠**：
   - 在每个序列开始时，AIC 先发出 `q_req` 触发 AIV `_sk_stage_q_to_l1_t`，同时 AIC **不等待 `q_done`** 立即发起 `K[kb_begin]` 的 GM→L1 MTE2 预取，之后再等 `q_done` 进入首轮 QK `mmad`，掩盖 `Q` 搬运延迟。
5. **64 位单标量位域打包**：
   - 将 `(B, Hq, Hkv, Sq, Sk // bn)` 位域打包进单个 `packed_dims: tla.Int64` 参数（分别占 `16 / 12 / 12 / 5 / 18` bit），内核启动运行期标量由 6 个缩减至 **2 个**（`packed_dims` + `scale`）。

### 2.2 宿主侧：指针直传 ABI 与推理极速路径

1. **指针直传 ABI 编译与 `_PtrBinding`（`runtime.py`）**：
   - `flash_decode_streamk_kernel` 全部采用 `.ptr` 指针偏移寻址，不依赖动态 `memref` 步长元数据。因此在 `_compile_kernel(..., pointer_tensors=True)` 中将 7 个张量参数编译为纯 `8B` 指针槽位（`_sample(..., logical=True)`），热路径使用极简 `__slots__ = ("source", "ptrs")` 的 `_PtrBinding`，彻底省去每次启动 7 路 × 13 字段（728 B）`build_memref_launch_fields()` 构造与打包开销。
2. **复用工作区与全局标量/Eraser 缓存（`runtime.py`）**：
   - `_decode_streamk_workspace` 按 `(device, cube_cores)` 缓存 `~1.8 MiB` 边界工作区及其 `_PtrBinding`（图捕获模式 `capturing=True` 下保留独立分配）；
   - `_decode_scratch_lse` 在 `return_lse=False` 时按 `(device, stream_id)` 复用临时 `lse` 缓冲，省去每次 `torch.empty`；
   - `_native_erase_stream` 用 `@lru_cache(maxsize=1)` 缓存，并把 `current_stream` 与 `is_current_stream_capturing` 查询合并到 `launch_decode_fast` 单次调用内。
3. **非训练推理跳过 Autograd 包装与 Decode 直通入口（`interface.py`）**：
   - `_flash` 对所有 `not training` 路径直接走 `_forward`，不再按 `head_dim != 128` 区分是否进入 `autograd_func.apply`；
   - `_flash_attn_fixed` 对标准 `BSND`、`float16/bfloat16`、无 `score_mod/mask_mod/softcap/window/sparse`、16B 对齐且不需要梯度的 `1 <= Sq <= 16` 调用，直通 `launch_decode_fast`（若不满足 Stream-K 对齐或核数条件则无缝回退原有校验与 `flash_decode_kernel`）。

---

## 3. 优化了什么：实测效果与硬件证据

### 3.1 Host 调度开销对比

- `time.perf_counter()` 连续异步派发实测：`catlass_dsl` Decode 单次 Host 调度耗时从 **`140–151 us` 压降至 `34–35 us`**（逼近 C++ 封装 `ops-transform` 的 `22–27 us`）。

### 3.2 `msprof op`（1650 MHz 满频）硬件流水线指标对照

| 场景（BF16，`B=32, Sq=1`） | 优化阶段 | Kernel 时长 | `aic_mte2_ratio` | `aic_mte2_instructions` | `aiv_vec_time` (`ratio`) | 28 核实测读带宽 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Dec 128 32K` (`64/4`) | 优化前（Split-KV） | 1,441.3 us | 93.06% | 4,682 | 952.4 us (66.1%) | 1,460 GB/s |
| **`Dec 128 32K` (`64/4`)** | **本轮 Stream-K** | **1,364.8 us** | **99.4%** | **2,342** | **144.2 us (10.6%)** | **1,536 GB/s** |
| **`Dec 128 32K` (`16/4`)** | **本轮 Stream-K** | **1,354.8 us** | **99.6%** | **2,342** | **141.7 us (10.5%)** | **1,548 GB/s** |
| **`Dec 256 32K` (`64/4`)** | **本轮 Stream-K** | **2,681.8 us** | **99.4%** | **4,682**（原 9,346） | **269.4 us (10.1%)** | **1,564 GB/s** |
| **`Dec 128 2K` (`64/4`)** | **本轮 Stream-K** | **103.5 us** | **94.1%** | **146** | **12.6 us (12.3%)** | 1,189 GB/s（冷态） |

### 3.3 端到端 16 组 Decode 性能对比（`B=32, Sq=1, BSND`，单位：ms）

| 场景类别 | 组数 | 优化前（Split-KV）vs `ops` | **本轮 Stream-K vs `ops`** | 关键代表（DSL vs `ops`） |
| :--- | :---: | :---: | :---: | :--- |
| **Decode 128/128（32K）** | 8 | `1.04× – 1.15×` | **`0.99× – 1.02×`** | `GLM-4.5 (96/8)` BF16: `2.706 vs 2.728` (**0.99×**)<br>`Qwen3-235B (64/4)` BF16: `1.385 vs 1.385` (**1.00×**) |
| **Decode 256/256（32K）** | 7 | `1.06× – 1.12×` | **`0.98× – 1.01×`** | `Qwen3.5-35B (16/2)` BF16/FP16: `1.380 vs 1.405` (**0.98×**)<br>`Qwen3.8-2.4T (64/4)` BF16: `3.028 → 2.717 vs 2.699` (**1.01×**) |
| **Decode 128/128（2K）** | 1 | `2.16× – 2.24×`（0.190 ms） | **`1.45× – 1.60×`（0.118–0.121 ms）** | `MiniMax-M3 (64/4)`: BF16 `0.121 ms` / FP16 `0.118 ms`（再提速 **1.6×**） |

### 3.4 回归测试与零退化验证

- **Prefill（20 组 32K causal）**：`128/128` BF16/FP16 保持 `0.73× – 0.91×`（8/8 全面反超 `ops`），`256/256` BF16/FP16 保持 `0.83× – 1.01×`，零退化。
- **`tests/catlass_dsl/` 回归套件**：
  - `test_flash_decode.py` **26 passed**（包含新增的 9 项 `B=32` Stream-K 精度测试，覆盖 BF16/FP16、`64/128/256`、`192/128`、`Sq=1/4`、`causal`/`window_size`、`BSND`/`BNSD`、`return_lse=True/False`）；
  - 9 个测试文件共 **465 passed**（8 个核心套件 100% 全绿，唯一 1 项为容器环境既有的 `torch.compile(backend="inductor")` 问题，非本次代码引入）。
