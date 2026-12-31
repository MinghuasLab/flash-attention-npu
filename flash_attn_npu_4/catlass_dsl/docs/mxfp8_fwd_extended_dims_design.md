# CATLASS DSL FlexAttention 前向多维度扩展设计报告

| 项 | 内容 |
|---|---|
| 范围 | `flash_attn_npu_4/catlass_dsl` MXFP8 **前向（推理）** |
| 目标硬件 | Ascend 950（架构代号 `3510`） |
| 分支 | `feat/mxfp8-flexattention-dims` |
| 基线提交 | `ed9fd3f feat: support extended MXFP8 FlexAttention dimensions` |
| 本文状态 | 描述**已落地实现**（工作区未提交改动），非提案 |
| 不在范围 | MXFP8 反向、FP16/BF16 多维度、稀疏块尺寸变更 |

---

## 1. 摘要

原先 MXFP8 只有 `Dqk = Dv = 128` 一条原生内核路径，其余维度组合落到 PyTorch FP32 兜底实现（`_mxfp8_fallback_attention`），该兜底路径：

- 无法求值 `@tla.jit` 的 `score_mod` / `mask_mod`（设备侧回调），自定义回调一律 `NotImplementedError`；
- 在 HBM 中物化 `[Hq, Sq, Sk]` 的 FP32 分数/概率矩阵，`S >= 8K` 即 OOM；
- TND 路径 `cu_seqlens.detach().cpu().tolist()` 强制 D2H 同步，破坏异步流水与 `torch.compile`；
- PV 用未量化的 FP32 `probs`，与硬件 MXFP8 语义不符。

本次修改**删除兜底路径**，将原生 CATLASS MXFP8 内核扩展为支持：

```
Dqk ∈ {64, 128, 192, 256}
Dv  ∈ {64, 128, 192, 256}      → 16 种组合，含 Dqk ≠ Dv
layout: BSND / BNSD / TND，且 Q 与 KV 可独立选择 BSND/TND（混合布局）
```

且**保留全部 FlexAttention 能力**：自定义 `score_mod` / `mask_mod`（SIMT & SIMD）、`softcap`、`aux_tensors` / `aux_scalars`、`block_sparse_tensors`（128×128）、GQA/MQA、`torch.compile` 全图。

核心手法是**不动序列块 `(BM, BN) = (128, 128)`**，只在 L0/UB 沿 `Dqk`（QK 的 K 维）和 `Dv`（PV 的 N 维）做 `<= 128` 的正交切分，并用编译期声明式内存规划器 `_MxMemPlan` 取代原有魔法偏移。

`128/128` 走保留的独立快速路径（原硬编码 arena + `paired_heads` + `quad_scores`），**逐字节不变**，因此不存在性能回退风险。

---

## 2. 问题定义：为什么原内核不能直接放大维度

`dim = 128` 的假设穿透了五个层级。逐条对应到代码：

### 2.1 GM 寻址复用

`Out` 直接复用 Q 的 `q_stride`/`pqbase`，`V` 直接复用 K 的 `k_stride`/`pkbase`。`Dqk ≠ Dv` 时 stride 与基址都不同：

```
q_stride = Hq  * Dqk      out_stride = Hq  * Dv
k_stride = Hkv * Dqk      v_stride   = Hkv * Dv
```

### 2.2 Scale 组数写死

- `qs_stride`/`ks_stride` 硬编码 `4`（= 128/32）
- `vs_stride` 硬编码 `256`（= 128×2）
- Q/K scale 形状硬编码 `(2, 2)`（4 个 E8M0 凑成 2×2）

而实际组数是 `Dqk/32`：64 → 2、128 → 4、192 → 6、256 → 8。V 的 scale 列数是 `Dv`。

### 2.3 片上内存魔法偏移

用数十个硬编码字节偏移切分 Arena。将 `Dv` 放大到 256 时：

| 资源 | 现有布局 | 结果 |
|---|---|---|
| L0C | `s0` 双槽 128 KiB + `o0` 双槽 `2 × 256×128×4B` = 256 KiB | **384 KiB > 256 KiB** 溢出 |
| UB | `sp 64 + pp 16 + states 10 + 2×op 128 + ap 64 + out 34 + mask 8` | **324 KiB > 248 KiB** 溢出 |

### 2.4 Cube 单步假设

QK 与 PV 都假设一次 `mmad_mx` 覆盖整个头维，缺少沿 `Dqk` 的 K-Loop 累加与沿 `Dv` 的输出分片。

### 2.5 特化路径耦合

`paired_heads`（双头合并 256B 加载）、`quad_scores`（4 块共享一次 Softmax 更新）直接嵌在主状态机里，且强绑 `128/128`。

---

## 3. 设计约束与决策

> **核心哲学**：守住 `(BM, BN) = (128, 128)`；L1 全维驻留；L0/UB 双轴正交切分（`<= 128`）；用 `_MxMemPlan` 替代魔法偏移。

### 决策 1：为什么坚持 `BM = BN = 128`

**（a）lane 满载。** Ascend 950 为 `1 AIC : 2 AIV`，单矢量寄存器 `VL = 256B`，按 `fp32` 解释即 64 个元素。`SPLIT_N` 把 128 个 query 均分给两个 AIV，每个 **64 个 fp32 = 恰好一个满寄存器**。若 `BM = 64`，每 AIV 仅 32 个 fp32，掩码屏蔽一半 lane —— 指令宽度仍是 256B，**吞吐直接减半**。

**（b）结构正交、零改动复用 Flex 核心。** 所有中间矩阵的形状与头维无关：

```
Sᵀ = K·Qᵀ      [BN, BM] = [128, 128]   每 AIV [128, 64]
Pᵀ              [128, 128]
dSᵀ / dPᵀ      [128, 128]
```

在线 Softmax、SIMT/SIMD 回调适配器、仿射掩码推导、`aux_tensors` 分块预取、group32 E8M0 提取与 RNE 打包 —— 全部只作用于 `[128, 64]`，**一行不改即可服务全部 16 种组合**。

**（c）块稀疏契约。** 公开 API `compute_block_sparsity(tile_m, tile_n, ...)` 与 `BlockSparseTensorsTorch` 均以逻辑 128×128 块索引，docstring 明确 `both must be 128`。

> **注**：`BM`/`BN` 是**序列**块尺寸（M = query 方向，N = key 方向），与 `Dqk`/`Dv`（GEMM 的 K 维 / 输出宽度）正交。头维变化只改变 GEMM 走几步、片上怎么切，不改变分数块形状。

### 决策 2：L1 全维驻留，只在 L1→L0 切分

L1 高达 512 KiB。最严苛的 `256/256` 全维驻留也只需 **297 KiB（58%）**。若在 GM→L1 就拆成两次 DMA，会把突发长度砍半（192B → 128B + 64B），并让 MTE2 指令数翻倍。**整行一次搬完、L1→L0 用 `tla.get_tile` 零开销切片**是带宽与容量的最优解。

### 决策 3：PV 沿 `Dv` 分片，而非缩小 `BM`

FixPipe 在 `SPLIT_N`/`SPLIT_M` 模式下**禁止** `f32 → bf16/f16` 的 on-the-fly 转换（只允许 `f32 → f32`），且在线 Softmax 必须跨 KV 块维护 FP32 未归一化累加器。因此不能靠"落 UB 时顺手转 BF16"来省空间，只能把单次 PV 输出限制在 `max_v_chunk <= 128`。

收益：
- L0C 单 `o0` 槽恒为 `<= 128×128×4B = 64 KiB`，双槽 128 KiB + `s0` 双槽 128 KiB = **恰好 256 KiB**；
- UB 的 `op` 单槽恒为 `<= 32 KiB`，`out_ub` 恒为 `<= 64×144×2B = 18 KiB`，仅 `ap` 需保存完整 `[Dv, 64]` FP32；
- **L0B 的 `Pᵀ` 零重复搬运**：`Oᵀ[Dv,128] = Vᵀ[Dv,128] @ Pᵀ[128,128]` 中，`Pᵀ`（16 KiB）及其 scale 只加载 L0B 一次，`Dv` 的多个分片依次切 `Vᵀ` 到 L0A 复用同一个 `p0`。

### 决策 4：双路径分流，保住 128/128 零回归

```mermaid
flowchart LR
    F["flash_attn_func / varlen"] --> V["_validate + _resolve_mxfp8_scales"]
    V --> P["_make_mxfp8_plan"]
    P --> K{"Dqk == 128 且 Dv == 128 ?"}
    K -- "是" --> D["既有快速路径<br/>硬编码 arena + paired_heads + quad_scores"]
    K -- "否" --> G["通用路径<br/>_MxMemPlan + Split-K/Split-Dv"]
```

实现上只引入一个编译期常量 `is_default_128`，全内核**只有 10 处**引用它：

| 行 | 作用 |
|---|---|
| `2032` | 定义 `is_default_128 = qk_dim == 128 and v_dim == 128` |
| `2037` | `paired_heads` 门控 |
| `2052` | `quad_scores` 门控 |
| `2073` | 选择硬编码 arena 布局 |
| `2355` / `2916` / `3057` / `3502` | 新增 `sfree0/1` 同步 |
| `3432` / `3436` | finish 路径选择 |

其余约 3,000 行 Vector/Cube 主循环在两条路径间**完全共享**。

---

## 4. 维度分片谱

```python
def _mx_dim_chunks(dim):
    if dim == 64:  return (64,)
    if dim == 128: return (128,)
    if dim == 192: return (128, 64)
    if dim == 256: return (128, 128)
```

| 维度 | `chunks` | `chunk_offs` | MX scale 组数 `dim/32` | 分片内组数 |
|---|---|---|---|---|
| 64 | `(64,)` | `(0,)` | 2 | `(2,)` |
| 128 | `(128,)` | `(0,)` | 4 | `(4,)` |
| 192 | `(128, 64)` | `(0, 128)` | 6 | `(4, 2)` |
| 256 | `(128, 128)` | `(0, 128)` | 8 | `(4, 4)` |

**分片粒度必须为 64 的倍数**：CATLASS 的 MX scale 分形布局 `nNMxScale`（B 侧）/`zZMxScale`（A 侧）要求内层 C0 对齐粒度为 `_MX_SCALE_ELE_NUM_PER_C0 = 2` 个 E8M0（对应 `2 × 32 = 64` 个 FP8 通道），`vs1` 的 `zZMxScale` 行方向另要求 16 对齐。取 64/128 保证任意 `tla.get_tile` 偏移与形状都落在硬件分形边界。

---

## 5. `_MxMemPlan`：声明式片上内存规划

### 5.1 设计

```python
class _MxMemPlan(NamedTuple):   # 全部为编译期整数字段
    qk_chunks, qk_chunk_offs, v_chunks, v_chunk_offs, max_qk_chunk, max_v_chunk: ...
    q_resident_l0b: bool
    q1_off, k1_off, v1_off, qs1_off, ks1_off, vs1_off, ps1_off, p1_off, l1_bytes
    k0_off, v0_off, v0_slot_bytes, l0a_bytes
    q0_off, p0_off, l0b_bytes
    s0_off, o0_off, o0_slot_elems, l0c_bytes
    sp_off, pp_off, psp_off, mp_off, lp_off, np_off, badp_off, ep_off
    exact_inv_off, exact_safe_off, exact_gmax_off, ap_off, out_ub_off
    mask_ub_off, aux_ub_off, label_cache_off
    op_off, op_slot_elems, op_slots, ub_bytes
```

`_mx_build_mem_plan(qk_dim, v_dim, ring, generic, aux_cache_meta, indexed)` 在编译期顺序分配并硬校验：

```python
assert l1_bytes  <= 512 * 1024
assert l0a_bytes <=  64 * 1024
assert l0b_bytes <=  64 * 1024
assert l0c_bytes <= 256 * 1024
assert ub_bytes  <= ub_limit
```

其中 `ub_limit = 219136 if (generic and indexed) else 252928`——仅 `generic and indexed` 会发射 SIMT 回调并由硬件额外保留 32 KiB SIMT Data Cache（实机确认值）；`specialize` 路径（`generic=False`，纯 SIMD 内核）与纯 `@simd` 回调（`generic=True, indexed=False`）均保有完整的 `252,928 B` UB 预算。

对齐约束：L1/UB `512B`，L0A/L0B/L0C `1024B`。

### 5.2 关键尺寸公式

```
L1   q1 = Dqk×128              k1 = 2×128×Dqk          v1 = 2×Dv×128
     qs1 = (Dqk/32)×128        ks1 = 2×128×(Dqk/32)    vs1 = 2×Dv×4
     ps1 = ring×128×4          p1  = ring×128×128

L0A  k0  = 128 × max_qk_chunk
     v0  = 2 × max_v_chunk × 128            （双槽）

L0B  q0  = (Dqk if Dqk<=192 else max_qk_chunk) × 128
     p0  = 2 × 128 × 128                    （双槽，固定 32 KiB）

L0C  s0  = 131072（双槽 [128,128] fp32）
     o0  = 2 × max_v_chunk × 128 × 4B

UB   sp  = 2 × 128×64×4B  = 64 KiB     （FP32 分数，2 槽）
     pp  = 2 × 128×64      = 16 KiB     （FP8 Pᵀ）
     psp = 2 × 4×64        = 512 B      （P 的 E8M0）
     m/l/n/bad = ring × 64 × 4B × 4
     ep  = 512 B            （64 LSE + 64 cached inv）
     ap  = Dv × 64 × 4B     （全维 FP32 累加器）
     out_ub = 64 × (max_v_chunk+16) × 2B
     op  = op_slots × max_v_chunk × 64 × 4B
```

### 5.3 实测预算（`ring = 8`，即默认 `group_size = 6`，无 aux cache）

单位 KiB。括号内为上限占比。`ring = group_size + 2`；默认无 aux 时 `group_size = 6` → `ring = 8`，带 aux 的 specialize 路径 `group_size = 4` → `ring = 6`（L1 少 33 KiB、UB 少 2 KiB）。

| `Dqk/Dv` | L1 (512) | L0A (64) | L0B (64) | L0C (256) | UB (247) | `op_slots` | Q 常驻 L0B |
|---|---|---|---|---|---|---|---|
| 64 / 64 | 173 (34%) | 24 | 40 | 192 | 150 | 2 | ✓ |
| 64 / 128 | 190 | 40 | 40 | 256 | 206 | 2 | ✓ |
| 64 / 256 | 223 | 40 | 40 | 256 | **238 (96%)** | 2 | ✓ |
| 128 / 128 | 214 | 48 | 48 | 256 | 206 | 2 | ✓ |
| 192 / 128 (MLA) | 239 | 48 | 56 | 256 | 206 | 2 | ✓ |
| 128 / 256 | 247 | 48 | 48 | 256 | **238** | 2 | ✓ |
| 256 / 128 | 264 | 48 | 48 | 256 | 206 | 2 | ✗（流式） |
| 256 / 192 | 280 | 48 | 48 | 256 | **222** | 2 | ✗ |
| **256 / 256** | **297 (58%)** | 48 | 48 | **256 (100%)** | **238** | 2 | ✗ |

`generic=True, indexed=True`（含 SIMT 回调）时上限降为 `219136 B`（214 KiB），规划器自动把 `Dv ∈ {192,256}` 的 `op_slots` 降为 1：

| `Dqk/Dv` | UB（SIMT `generic & indexed`） | `op_slots` |
|---|---|---|
| 64 / 192 | 194 | 1 |
| 128 / 256 | 210 | 1 |
| 192 / 256 | 210 | 1 |
| 256 / 256 | 210 | 1 |

**自适应降级规则**：

1. `Dv == 256` 非 SIMT 且 `aux_bytes <= 4 KiB` → `op_slots = 2`（238 KiB ≤ 247 KiB），Chunk 0 的 Vector 累加与 Chunk 1 的 Cube FIX 完全并行重叠；
2. `Dv == 256` 且携带满载 `aux_cache`（`runtime.py` 上限 4 个 `int64` 张量 = 最大 `12 KiB`，`ring = 6`）→ 自动降为 `op_slots = 1`，总 UB 仅 **`221,696 B`（216.5 KiB）≤ `252,928 B`**，仍有 **31.2 KiB 余量**，不会触发回退到 `generic=True`；
3. 纯 `@simd` 回调（`generic=True, indexed=False`）不占用 SIMT Data Cache，同样按 `252,928 B` 规划并已在 `192/256` 实机通过。

---

## 6. QK 阶段：分级 L0B 驻留与 K-Loop

L0B 共 64 KiB，除去 `p0` 双槽 32 KiB 后剩 32 KiB：

| `Dqk` | 策略 | L0B `q0` | Cube 发射 |
|---|---|---|---|
| 64 | 全常驻 | 8 KiB | 1 次 `mmad_mx(init_c=True, unit_flag=3)` |
| 128 | 全常驻 | 16 KiB | 1 次（与现有一致） |
| **192** | **全常驻（双张量）** | 24 KiB | **2 步 K-Loop** |
| **256** | **L1 驻留 + 流式切片** | 16 KiB | **2 步 K-Loop** |

`192` 的处理是 MLA 的关键优化：`q0` 拆成相邻静态张量 `q0_0`（`128×128 = 16 KiB`，偏移 0）与 `q0_1`（`64×128 = 8 KiB`，偏移 16384），`p0` 双槽置于 24576..57344（共 56 KiB）。`qtile == 0` 时一次搬入两段并释放 `q1free`；每个 KV tile 只有 `k0`（16 KiB 槽）做两步：

```
Step 0 (0..128):   k1[:, 0:128]   → k0, mmad_mx(s0, k0, q0_0, init_c=True)
Step 1 (128..192): k1[:, 128:192] → k0, mmad_mx(s0, k0, q0_1, init_c=False, unit_flag=3)
```

`256` 若把 `256×128` 的 `q0`（32 KiB）全放 L0B，加上 `2×p0` 恰好 64 KiB 无余量。故 `q1` 整个 Q-tile 期间驻留 L1（`q1free` 推迟到 `qtile == qcount-1` 才释放），L0B 只分配 16 KiB，两个 chunk 都从 L1 切片，第 0 步 `init_c=True`，第 1 步 `init_c=False, unit_flag=3`。因源数据已在片上 L1，MTE1 搬运仅数十拍且被流水掩盖。

代码结构：

```python
for kc_idx in tla.range_constexpr(len(qk_chunks)):
    kc_off, kc_w = qk_chunk_offs[kc_idx], qk_chunks[kc_idx]
    is_first_k, is_last_k = kc_idx == 0, kc_idx == len(qk_chunks) - 1
    tla.copy(current_k0, tla.get_tile(read_k1, (0, khead*qk_dim + kc_off), (bn, kc_w)),
             scale=tla.get_tile(read_ks1, (0, khead*qk_groups + kc_off//32), (bn, kc_w//32)))
    if not q_resident_l0b:                      # 仅 Dqk == 256
        tla.copy(current_q0, tla.get_tile(q1, (qhead*qk_dim + kc_off, 0), (kc_w, bm)), ...)
    if is_last_k: tla.mmad_mx(current_s0, current_k0, current_q0, init_c=is_first_k, unit_flag=3)
    else:         tla.mmad_mx(current_s0, current_k0, current_q0, init_c=is_first_k)
```

**关键点**：`unit_flag=3` 只挂在**最后一片**（`is_last_k`），保证 FIFO 令牌与 FixPipe 一一配对；首片用 `init_c=True` 起累加。

---

## 7. PV 阶段：Split-Dv 与两条同步铁律

> **红线**：`mmad_mx(..., unit_flag=3)` 与 `CopyL0C2DstParams(unit_flag=3)` 通过硬件内部 FIFO **按发射顺序**一一配对消费令牌。`Dv ∈ {192,256}` 产生 2 个 `v_chunks` 时，**严禁打乱 Cube 发射与 FixPipe 搬出的顺序**。

### 铁律 1：`p0` 与 `v0` 同步信号解耦

原 `128/128` 用单一 `(vfree, vfree_second)` 同时保护 `v0[pi%2]` 与 `p0[pi%2]`。Split-Dv 下 `p0` 必须存活到**所有** `v_chunks` 的 `mmad_mx` 完成，而 `v0` 的两个槽在同一拍内被 `vc_idx = 0,1` 分别占用。故拆开：

- `p0free0 / p0free1`（`CUBE → MTE1`）：保护 `p0[pi%2]`，在 `copy(pv_p0, read_p1)` 前 `wait`，在**最后一个** `v_chunk` 的 `mmad_mx` 发射后 `set`；
- `vfree / vfree_second`（`CUBE → MTE1`）：分别保护 `v0` 的两个槽，`v1free[vslot]` 在最后一个 `v_chunk` 从 L1 拷入 L0A 后释放。

### 铁律 2：Cube 发射 与 FixPipe 搬出 严格 FIFO 对齐

同一主循环步内：

1. **Cube 发射**：先 QK K-Loop（末片带 `unit_flag=3` → Token #1 `s0[step%2]`），再按 `vc_idx = 0..len(v_chunks)-1` 发射 PV `mmad_mx`（非 `pbegin` 时每片带 `unit_flag=3` → Token #2 `o0[slot0]`，`Dv > 128` 时再 +Token #3 `o0[slot1]`）；
2. **FixPipe 消费**：按**完全相同的顺序**，先 QK `s0 → sp`（消费 Token #1），再逐 `vc_idx` `wait(pvfree)` → `o0 → pv_ub`（消费 Token #2/#3）→ `set(ofree_slot)` → `set(pvready)`。

### 新增 `sfree0/sfree1`（`FIX → CUBE`）

`128/128` 单 chunk 时仅靠 `unit_flag=3` 就保护了 L0C 的 `s0`。**多 chunk 时首片 `init_c=True, unit_flag=0`**，若缺少 `FIX → CUBE` 栅栏，长序列下 Cube 会提前覆写正被 FixPipe 读取的 `s0[step%2]`，触发 L0C 读写冲突（实机 `errcode 171`）。

修法：QK K-Loop 前 `wait(sfree[step%2])`，QK FIX 的 `tla.copy` 后释放，核尾排空。实现位置：`2355`（flag 定义）、`2916`（wait）、`3057`（release）、`3502`（drain）。

---

## 8. Vector 侧：分片累加与 VF 模板化

### 8.1 `_mx_exact_accumulate(acc, pv, alpha, first, chunk_dv)`

循环上界参数化为 `chunk_dv ∈ {64,128}`，目标地址 `ap + vc_off * 64`。同一 KV 块的所有 `v_chunks` 共享同一个 `alpha` 与同一个 `first` 判定：

```python
acc[d, 0:64] = acc[d, 0:64] * alpha[0:64] + pv[d, 0:64]     # 纯 64-lane 向量乘加
```

这正是 `Oᵀ` 转置数据流的收益：每行连续 64 个 FP32 恰好对应本 AIV 负责的 64 个 query，**无需用 `DIST_BRC_B32` 逐行广播 64 次 `alpha`**。

### 8.2 `mx_exact_finish_vf<FIRST, DIM, WRITE_LSE, SAVE_INV>` 模板化

原 VF 以 `d += 16` 步长用 3 层 `Interleave` 把 `[DIM, 64]` FP32 寄存器转置成 `[64, DIM]` BF16，并以 `DATA_BLOCK_COPY` 写入带 `+16` padding 的 UB（stride `DIM+16`，消除 Bank Conflict）。因 64 与 128 都是 16 的倍数（分别 4 次 / 8 次迭代），**无需任何尾块分支**即可实例化两个模板。

`_mx_exact_finish` 用 5 种 `finish_mode` 分派：

| mode | `write_lse` | `multi_chunk` | `chunk_dv` |
|---|---|---|---|
| 0 | ✓ | ✗ | 128 |
| 1 | ✓ | ✗ | 64 |
| 2 | ✓ | ✓ | 128 |
| 3 | ✗ | — | 128 |
| 4 | ✗ | — | 64 |

**避免重复超越函数**：`Dv ∈ {192,256}` 分两片收尾时

- 第 0 片（`WRITE_LSE=true, SAVE_INV=true`）：做一次 `Div` 求 `inv = 1/safe_den`、一次 `Ln` 求 `lse = m + ln(safe_den)`，`lse[64]` 写 `ep`，**归一化乘子 `inv[64]`（已含全掩码行置 0、NaN 传播）存入 `ep + 64`**，然后转置写出第 0 片并写 LSE；
- 第 1 片（`WRITE_LSE=false`）：直接 `LoadAlign(inv, ep + 64)` 复用，**省掉 `Div`、`Ln` 与状态比较**，只做转置与写出。

UB 里 `ep` 定为 512 B = 64 float（LSE）+ 64 float（cached inv），与 `exact_inv_off = ep_off + 512` 对应。

### 8.3 `flex_mx_stream_output` 参数化

```c
blockLen = chunk_dv * sizeof(bfloat16_t);
srcStride = 1;                                  // 恒 16 个 BF16 = 32B = 1 block
dstStride = (pitch - chunk_dv) * sizeof(bfloat16_t);
```

---

## 9. 寻址：四组正交几何参数解耦

彻底废除「V 借用 K 偏移、Out 借用 Q 偏移」，拆成四组独立 stride/base：

| 张量 | Sequence-Major（BSND/TND） | Head-Major（BNSD） | 基址 |
|---|---|---|---|
| **Q** | `q_stride = Hq*Dqk` | `Dqk` | `b*Sq*Hq*Dqk + h*(Dqk or Sq*Dqk) + qstart*q_stride` |
| **K** | `k_stride = Hkv*Dqk` | `Dqk` | `b*Sk*Hkv*Dqk + kh*(...)` |
| **V** | `v_stride = Hkv*Dv` | `Dv` | `b*Sk*Hkv*Dv + kh*(...)` |
| **Out** | `out_stride = Hq*Dv` | `Dv` | `b*Sq*Hq*Dv + h*(...) + qstart*out_stride` |
| **Qs** | `Hq*(Dqk//32)` | `Dqk//32` | `qbase//32` |
| **Ks** | `Hkv*(Dqk//32)` | `Dqk//32` | `kbase//32` |
| **Vs** | `Hkv*Dv*2` | `Dv*2` | `b*((Sk+63)//64)*Hkv*Dv*2 + kh*(...)` |

TND 路径由 `_mx_advance_task` 在 AIC/AIV 标量单元随单调 `linear` 任务号推进 `seq/query_prefix/vprefix`，每跨一段 `vprefix += ceil((cu_k[s+1]-cu_k[s])/64)`，**全程零 D2H 同步**。

Ragged 尾块清零字节数全部参数化：

```
L1 清零:      bm*(load_kdim//32)  /  2*bn*(qk_dim//32)  /  vring*load_vdim*4
稀疏空块:     load_vdim*4         ，填单位指数 0x7F7F
```

**int32 溢出契约扩展**（`interface.py:192`）：

```python
out_numel = (q.numel() // q.shape[-1]) * v.shape[-1]
if max(q.numel(), k.numel(), v.numel(), out_numel, B*H*((Sq+127)//128)) >= 2**31:
    raise ValueError(...)
```

原先只看 `q/k/v.numel()`，`Dv > Dqk`（如 128→256）时 `Out` 指针算术可能溢出。

---

## 10. Scale 契约

| 张量 | 形状 | 组粒度 |
|---|---|---|
| Q | `q.shape[:-1] + (Dqk//64, 2)` | 沿 `Dqk` 每 32 一组，2 个 E8M0 打包 |
| K | `k.shape[:-1] + (Dqk//64, 2)` | 同上 |
| V (BSND) | `(B, ceil(Sk/64), Hkv, Dv, 2)` | 沿 **Sk** 每 32 一组 × `Dv` 列 |
| V (BNSD) | `(B, Hkv, ceil(Sk/64), Dv, 2)` | 同上 |
| V (TND) | `(capacity, Hkv, Dv, 2)` | 每段重启分组；允许多余 capacity（哨兵 `255` 不得被读） |

L1 分形布局：`qs1` → `nNMxScale (Dqk/32, 128)`、`ks1` → `zZMxScale (128, Dqk/32)`、`vs1` → `zZMxScale (Dv, 4)`、`ps1` → `nNMxScale (4, 128)`。

字节语义保持：`e` 表示 `2**(e-127)`，**只做 `recast_ptr` 重新解释、绝不做数值转换**，`_mx_fill_scales` 用 `0x7F` 填"scale = 1"。

---

## 11. 运行时与编译缓存

| 变更 | 位置 | 说明 |
|---|---|---|
| `_MXFP8Features` 新增 `qk_dim: int = 128`、`v_dim: int = 128` | `runtime.py:695` | 进入编译期特化键 |
| `_make_mxfp8_plan` 传入 `q.shape[-1]` / `v.shape[-1]` | `runtime.py:917` | — |
| 新增 `_MXFP8_HEAD_DIMS = (64,128,192,256)` | `interface.py:30` | 校验白名单 |
| 删除 `_mxfp8_fallback_attention` 及 6 个反量化辅助 | `interface.py` −238 行 | 无法求值设备侧回调 |
| `_validate` mxfp8 分支改为：`q.shape[-1] != k.shape[-1]` → error；`k.shape[:-1] != v.shape[:-1]` → error | `interface.py:72-77` | 允许 `Dqk ≠ Dv` |
| `_forward` 输出形状 `q.shape[:-1] + (v.shape[-1],)` | `interface.py:233` | 非对称输出 |
| L2 tile bytes 公式 `132*(Dqk+Dv)` | 内核 `2393` | 替代固定 `33792` |

**编译缓存影响**：`qk_dim`/`v_dim` 成为编译常量 → 每种 `(Dqk,Dv)` 一份编译产物，最坏 16 条缓存。可接受（一次冷编译，长期复用）。

**暂未做**：剥离 `(H, KH)` 编译常量、修正 `Sq>=1024 and Sk>=1024` 的 `specialize` 阈值。这两项属于性能优化，不影响正确性。

---

## 12. 代码改动清单

```
flash_attn_npu_4/catlass_dsl/interface.py                      |  238 +---
flash_attn_npu_4/catlass_dsl/runtime.py                        |   10 +-
flash_attn_npu_4/catlass_dsl/kernels/flash_fwd_mxfp8_arch35.py | 1137 ++++++++----
flash_attn_npu_4/catlass_dsl/kernels/flash_bwd_arch35.py       |  152 ++-
flash_attn_npu_4/catlass_dsl/README.md                         |   15 +-
tests/catlass_dsl/mxfp8_reference.py                           |   40 +-
tests/catlass_dsl/test_mxfp8.py                                |  289 ++++
```

内核新增单元：

| 符号 | 行 | 作用 |
|---|---|---|
| `_mx_dim_chunks` | `1557` | 维度 → 分片谱 |
| `_mx_chunk_offsets` | `1569` | 分片前缀和 |
| `_MxMemPlan` | `1578` | 声明式内存计划（50 字段） |
| `_mx_build_mem_plan` | `1628` | 规划器 + 硬校验 |

---

## 13. 正确性论证（核心不变量）

| 不变量 | 论证 |
|---|---|
| **序列块恒定** | `bm = bn = 128` 为模块常量，任何维度下 `S/P/dP/dS` 恒为 `[128,128]`，`sp` 恒为 `2×128×64×4B` |
| **Softmax 语义不变** | 在线状态 `m,l,alpha` 与 KV 分块顺序无关；`v_chunks` 只切输出宽度，不切 KV 块 |
| **PV 累加等价** | `Σ_vc (Vᵀ_vc @ Pᵀ) = Vᵀ @ Pᵀ`，按行分块顺序累加，FP32 L0C 保证结合律误差可控 |
| **归一化只做一次** | `inv`/`lse` 只在 `vc_idx == 0` 计算并缓存，后续分片复用，与单次全宽计算数值一致 |
| **`unit_flag=3` FIFO 保序** | 发射与消费顺序逐条对应；多 chunk 时由 `sfree[step%2]` 补上 `FIX→CUBE` 栅栏 |
| **L1 全维无损** | 整行 DMA，`get_tile` 切片不引入重排；最坏 297 KiB / 512 KiB |
| **128/128 零回归** | 走独立 arena 分支，`paired_heads`/`quad_scores` 逻辑与偏移逐字节保持原值 |

---

## 14. 验证方案

### 14.1 已实现并完成实机验证（Ascend 950PR_9579）

| 测试 | 覆盖 | 状态 |
|---|---|---|
| `test_mxfp8_mem_plan_all_dims_and_ub_limits` | 16 组合 × `ring{6,8}` × `(generic, indexed, aux_meta)` 全部预算断言，验证非 aux `specialize` 保持 `op_slots == 2`、满载 `4×int64 aux` 不越界、`q_resident_l0b == (Dqk<=192)` | CPU 通过（66/66） |
| `test_mxfp8_plan_propagates_unequal_dims` | `(64,64) (192,128) (128,256) (256,192)` 的 `qk_dim`/`v_dim` 正确进入编译键，且仅编译一次 | CPU 通过 |
| `test_extended_mxfp8_dimensions_and_unequal_value_dim` | 4 组维度的 scale 形状校验（CPU） | CPU 通过 |
| `test_mxfp8_extended_and_unequal_dims_layouts` | 7 组 × (BSND/BNSD/TND/混合)，含 `256/256 + softcap=10`、`192/128 + softcap=15`、`256/64` | NPU 通过 |
| `test_mxfp8_extended_dims_simt_sparse` | `(64,64) (192,128) (256,256)` × 自定义 SIMT `score_mod`/`mask_mod` + `aux_scalars` + 块稀疏 | NPU 通过 |
| `test_mxfp8_extended_dims_long_seq_sync` | `Sq=Sk=1024`，`(192,128)` causal/dense、`(256,256)` dense —— 专测 `sfree` 栅栏 | NPU 通过 |
| `test_mxfp8_extended_dims_tnd_bsa` | `(192,128) (128,256)` packed TND + 块稀疏 | NPU 通过 |
| `test_mxfp8_extended_dims_specialize_aux_no_fallback` | `(192,256)` + `4×int64 aux_tensors`（12 KiB）+ `Sq=Sk=1024` —— 强断言 `generic == False` 不静默回退 | NPU 通过 |
| `test_mxfp8_extended_dims_empty_and_all_masked` | `(192,256)` 下 `empty_q`、`empty_kv`、`empty_batch` 与 `all_masked`（零输出 + `-inf` LSE） | NPU 通过 |
| 全 16 维实机扫描 + 纯 `@simd` + `stream_output/pack_kv` + 反向 workspace 回归 | `{64,128,192,256}²` causal ragged 全部 `max_o_err <= 0.00173`；纯 `@simd` `192/256`、`stream_output+pack_kv` `192/256`、`torch.compile(aot_eager, fullgraph=True)` `192/256`、BF16 反向独立 `dk/dv` workspace 回归均通过 | NPU 通过 |

### 14.2 金标

`mxfp8_reference.py` 把硬编码 `128` 参数化为 `(qk_dim, v_dim)`：

- `quantize_qk` → `scale.reshape(*shape[:-1], dim//64, 2)`
- `quantize_v` 支持 `[S,H,Dv]`
- `random_values(..., dim)` 的幂次扰动 `(…, dim//32)`，用于暴露"每头错位缩放"
- 参考输出 `(*q.shape[:-1], v_dim)`，`scale = qk_dim**-0.5`
- **独立 CPU `float64` 实现，绝不复用内核代码**

### 14.3 剩余覆盖可选项

| 项 | 说明 |
|---|---|
| 16 组合 × 4 布局完整笛卡尔矩阵 | 现为代表性抽样 + 全 16 维 BSND 扫描，避免 CI 耗时过长 |
| `torch.compile(backend="inductor")` | 当前 `hyh` 环境存在 `torch_npu._inductor` 与 `triton_key` 版本不兼容，已用 `aot_eager fullgraph=True` 验证全图无断裂 |

---

## 15. Ascend 950PR 实机性能与回归数据

### 15.1 Dense / Causal 对比（`bench_flex_mxfp8_dims.py`，`B=1, Hq=4, Hkv=2`，`median_ms`）

| Seq | `Dqk / Dv` | Mask | 优化前（FP32 Fallback / 128 快路径） | 优化后（原生 CATLASS） | 加速比 |
|---:|:---:|:---|---:|---:|---:|
| 512 | `64 / 64` | dense / causal | 0.5728 / 0.6827 ms | **0.2612 / 0.2447 ms** | **2.19× / 2.79×** |
| 512 | `128 / 128` | dense / causal | 0.2335 / 0.3044 ms | **0.2357 / 0.2414 ms** | **0.99× / 1.26×（零回退）** |
| 512 | `192 / 128` | dense / causal | 0.4739 / 0.5273 ms | **0.2478 / 0.2406 ms** | **1.91× / 2.19×** |
| 512 | `256 / 192` | dense / causal | 0.4698 / 0.5237 ms | **0.2371 / 0.2417 ms** | **1.98× / 2.17×** |
| 512 | `128 / 256` | dense / causal | 0.4420 / 0.5030 ms | **0.2376 / 0.2407 ms** | **1.86× / 2.09×** |
| 1024 | `64 / 64` | dense / causal | 0.4611 / 0.5426 ms | **0.2479 / 0.2616 ms** | **1.86× / 2.07×** |
| 1024 | `128 / 128` | dense / causal | 0.2391 / 0.3138 ms | **0.2444 / 0.2739 ms** | **0.98× / 1.15×（零回退）** |
| 1024 | `192 / 128` | dense / causal | 0.5830 / 0.6638 ms | **0.2468 / 0.2725 ms** | **2.36× / 2.44×** |
| 1024 | `256 / 192` | dense / causal | 0.6235 / 0.7174 ms | **0.2397 / 0.2667 ms** | **2.60× / 2.69×** |
| 1024 | `128 / 256` | dense / causal | 0.5998 / 0.6887 ms | **0.2358 / 0.2607 ms** | **2.54× / 2.64×** |

### 15.2 长序列 BSA 稀疏场景实测（`B=4, Hq=16, Hkv=4, S=8192, k_sel=16/64 = 25%`）

| `Dqk / Dv` | MXFP8 Flex BSA | MXFP8 Flex Dense | 稀疏加速比 | `ops_transform` BF16 BSA |
|:---|---:|---:|---:|---:|
| `64 / 64` | 1.9639 ms | 6.9713 ms | 3.55× | 1.6718 ms |
| `128 / 128` | **2.0637 ms** | 7.7147 ms | **3.74×** | 2.4251 ms（MXFP8 快 17.5%） |
| `192 / 128`（MLA） | **2.1080 ms** | 7.9562 ms | **3.77×** | 不支持（仅限 64/128 对称） |
| `256 / 192` | 2.5444 ms | 9.6867 ms | 3.81× | 不支持 |
| `128 / 256` | 2.4133 ms | 11.5420 ms | 4.78× | 不支持 |
| `256 / 256` | 2.7417 ms | 11.5322 ms | 4.21× | 不支持 |

- `192/128`（MLA）因 Q 常驻 L0B，满载耗时仅比 `128/128` 多 **2.1%**（`2.108 vs 2.064 ms`）。
- **已知代价**：非 128/128 暂不启用 `paired_heads`（多头合并预取）与 `quad_scores`（4 块共享 softmax）。`Dqk=64` 场景后续可通过把 `paired_heads` 解耦为独立的 `qk_head_pack` / `v_head_pack` 进一步提速。

---

## 16. 风险与已知限制

| # | 风险 | 状态 |
|---|---|---|
| 1 | `Dv=256` 在 `specialize` 模式下带 `4×int64 aux`（12 KiB）曾因 `generic or indexed` 误缩 UB 上限而回退 | **已修复并实机验证**（改为 `generic and indexed`，最坏 `221,696 B <= 252,928 B` 余量 31.2 KiB，有 `specialize_aux_no_fallback` 专测） |
| 2 | 多 chunk QK 缺 `sfree` 会触发 L0C `errcode 171` 冲突 | **已修复并实机验证**（`sfree0/sfree1`，有 `Sq=Sk=1024` 专测） |
| 3 | 仅 SIMT 核（`generic and indexed`）下 `Dv>128` 因 32 KiB SIMT Data Cache 硬约束降为 `op_slots=1` | 硬件约束下的性能折中，非正确性问题；纯 SIMD `specialize` 已恢复 `op_slots=2` |
| 4 | `qk_dim`/`v_dim` 进编译键 → 最多 16 条缓存 | 接受 |
| 5 | `specialize` 阈值 `Sq>=1024 and Sk>=1024` 未调整，小 batch 可能出现 7–8s 冷编译而无收益 | 未处理（Phase 2） |
| 6 | **MXFP8 反向仍 `NotImplementedError`** | 不在本设计范围 |
| 7 | **FP16/BF16 仍限 128/128**（`k.shape != v.shape` 或任一头维非 128 即拒绝） | 不在本设计范围 |
| 8 | 块稀疏仍只支持 `block_size=(128,128)` | 契约不变，扩维度不影响 |

---

## 17. 后续路线

```
Phase 2  微架构性能
  ├─ MLA(192/128): Q 常驻 L0B 已落地，补 K-Loop 深度调优
  ├─ dim=64: qk_head_pack / v_head_pack 多头合并预取（解耦 paired_heads）
  ├─ compile key 剥离 (H,KH) → 改 TP 并行度不再重编译
  └─ specialize 阈值改为按任务块总量判定

Phase 3  FP16/BF16 前反向对齐
  ├─ flash_fwd_arch35: Split-K / Split-Dv + stage_rows(cols=64/128/192/256)
  ├─ flash_bwd_arch35: 5-GEMM 非对称扩展
  └─ 反向 workspace 非对称清零与转铸（已前置修复完成）

Phase 4  MXFP8 反向
  └─ 需先定契约：dQ/dK/dV 输出 BF16（推荐）还是 FP8 + 新 scale
```

> **反向 workspace 隐患（已前置修复）**：`runtime.py:642-646` 已将 `workspace_size` 升级为二元组 `(tla.Int32(dk.numel()), tla.Int32(dv.numel()))`，`flash_bwd_arch35.py:411-465`（初始化清零）与 `1442-1565`（末尾 FP32→BF16/FP16 转铸）均已拆分为 `dk_acc` 与 `dv_acc` 独立循环，并通过 Ascend 950PR BF16 反向实机回归验证，彻底消除了 Phase 3/4 放开 `Dqk != Dv` 反向时的越界与未初始化隐患。

---

## 附录 A：关键代码位置索引

| 内容 | 位置 |
|---|---|
| 维度先验校验 | `interface.py:72-77` |
| Q/K/V scale 形状 | `interface.py:33-36`, `86-107` |
| 输出形状（非对称） | `interface.py:233` |
| `_MXFP8Features.qk_dim/v_dim` | `runtime.py:697-698` |
| 反向非对称 `workspace_size` 二元组 | `runtime.py:425-430`, `642-646`；`flash_bwd_arch35.py:411-465`, `1442-1565` |
| `is_default_128` 分流 | `flash_fwd_mxfp8_arch35.py:2033`, `2074` |
| 分片谱 / 规划器 / `ub_limit` | `flash_fwd_mxfp8_arch35.py:1557`, `1578`, `1628-1632` |
| QK K-Loop | `flash_fwd_mxfp8_arch35.py:2919-2971` |
| PV Split-Dv 发射 | `flash_fwd_mxfp8_arch35.py:2995-3049` |
| PV FixPipe 消费 | `flash_fwd_mxfp8_arch35.py:3063-3081` |
| `_mx_exact_accumulate` | `flash_fwd_mxfp8_arch35.py:5470` |
| `mx_exact_finish_vf` 模板 | `flash_fwd_mxfp8_arch35.py:5502`, `5635` |
| `_mx_exact_finish` 分派 | `flash_fwd_mxfp8_arch35.py:5694-5722` |
| L2 tile bytes `132*(Dqk+Dv)` | `flash_fwd_mxfp8_arch35.py:2394` |