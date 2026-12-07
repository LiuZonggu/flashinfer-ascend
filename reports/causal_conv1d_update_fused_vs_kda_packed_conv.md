# CausalConv1dUpdateFused vs vllm KDA Packed Conv：精度与性能报告

- 日期：2026-12-05
- 分支：`feat/causal-conv1d-update-fused`
- 设备：Ascend950DT ×8（容器内设备为共享状态，测量期间其他进程占用 6–8 GB HBM；本报告为交错采样中位数，不是独占基线）
- 软件：CANN 9.2.0、torch 2.10.0+cpu、torch_npu 2.10.0.post7
- 被测算子：`causal_conv1d_update_fused`（`ascendc/attention/causal_conv1d_update_fused/native/Ascend950`）
- 参考实现：`vllm-ascend-kimi-k31: csrc/attention/kda_packed_conv`

## 1. 形状映射

模型 `hidden_size=7168`，conv 宽度 4，`head_k_dim=head_v_dim=128`：

| 配置 | qk_headnum | v_headnum | conv dim | packed 布局 |
|---|---:|---:|---:|---|
| 小 | 6 | 6 | 2304 | `[1, tokens, 3*768+6]` |
| 大 | 12 | 12 | 4608 | `[1, tokens, 3*1536+12]` |

`qk_headnum != v_headnum` 的混合配置无法用当前 packed ABI 表示（要求 3 个等宽 panel），不在本报告内。

- `T ≤ 64`：单序列，`capacity=tokens=T`，`state_slots=T+2`，`num_accepted_tokens=T`（全接受），`null_block_id` 关闭。
- `T = 128 / 256 / 512`：分别 2 / 4 / 8 条序列，每条 chunk 64。原因是参考 kernel 的 UB 布局按 `2+len` 行分配，单序列超过约 71 个 token 会越界（实测 T=128 单序列 `vector core exception`）；当前算子单序列在 `T≈208` 以上也会被 UB admission 拒绝。

## 2. 方法

- 性能：`msprof op`（msopprof），每个 case 采集 5 次，取 `Task Duration(us)` 中位数；采样前 5 次预热。参考与 ours 在同一设备、同一数据布局上分别采集。
- 精度：同一输入分别跑 ours 与参考，比较 `y`、`conv_state`（以及 ours 的 `beta`）的最大绝对差；BF16 输出直接逐位比较。
- 参考实现用 `bisheng -O3 -D__ASC_FTZ__` 本地编译；adapter 的 `rank_heads` 检查从 `[12,16]` 放宽到 `[2,16]` 以覆盖 6 头配置，kernel 源码未改。

## 3. 精度

`T = 1,2,4,8,16,32,64`（单序列）与 `T = 128,256,512`（多序列 ×64）：

| 输出 | 结果 |
|---|---|
| `y` | ours vs 参考：**全部逐位相同（max diff = 0）** |
| `conv_state` | ours vs 参考：**全部逐位相同（max diff = 0）** |
| `beta` | ours vs 输入：全部逐位相同；参考在 `dim=2304/4608`、`T=1/2`（部分 `T=4`）时因 sub-32B 行写导致 beta 错位 |

CPU FP64 golden 对照：`y` 的 max diff 约 0.02–0.06（BF16 量化误差），`beta`/state 精确。

## 4. 性能

单位 µs，`msprof op` 中位数（括号内为相对参考）：

| dim | T | 序列数 | ours | 参考 | 差异 |
|---:|---:|---:|---:|---:|---|
| 2304 | 1 | 1 | 3.13 | 3.11 | +0.6% |
| 2304 | 2 | 1 | 3.33 | 3.20 | +4.3% |
| 2304 | 4 | 1 | 3.55 | 3.51 | +1.0% |
| 2304 | 8 | 1 | 4.01 | 3.88 | +3.6% |
| 2304 | 16 | 1 | 4.99 | 4.78 | +4.4% |
| 2304 | 32 | 1 | 6.77 | 6.76 | +0.1% |
| 2304 | 64 | 1 | **6.95** | 10.56 | **−34.2%** |
| 2304 | 128 | 2 | **7.17** | 10.89 | **−34.2%** |
| 2304 | 256 | 4 | **7.40** | 10.92 | **−32.3%** |
| 2304 | 512 | 8 | **7.88** | 11.48 | **−31.3%** |
| 4608 | 1 | 1 | 3.33 | 3.06 | +8.8% |
| 4608 | 2 | 1 | 3.49 | 3.30 | +6.0% |
| 4608 | 4 | 1 | 3.47 | 3.45 | +0.6% |
| 4608 | 8 | 1 | 3.82 | 3.85 | −0.8% |
| 4608 | 16 | 1 | 5.03 | 5.16 | −2.5% |
| 4608 | 32 | 1 | 6.81 | 6.83 | −0.3% |
| 4608 | 64 | 1 | **8.00** | 10.53 | **−24.0%** |
| 4608 | 128 | 2 | **8.17** | 10.85 | **−24.7%** |
| 4608 | 256 | 4 | **8.69** | 11.29 | **−23.1%** |
| 4608 | 512 | 8 | **10.84** | 11.80 | **−8.2%** |

结论：`T ≥ 8`（dim 4608）与 `T ≥ 32`（dim 2304）已达到或超过参考；`T ≥ 64` 两种配置领先 8–34%。剩余落后点是 `dim=4608, T=1/2`（+8.8%/+6.0%）与 `dim=2304, T=2..16`（+1..4.4%）。

## 5. msopprof 流水与掩盖情况

每 launch 取各核最大值，再对 5 次取中位（µs）：

| case | aiv | scalar | vec | mte2 | mte3 |
|---|---:|---:|---:|---:|---:|
| ours T=1 d2304（优化前 64 核） | 4.10 | 3.14 | 0.21 | 1.84 | 0.51 |
| ours T=1 d2304（blockDim=3） | 2.56 | 1.64 | 0.21 | 1.29 | 0.52 |
| ref T=1 d2304 | 2.47 | 1.83 | 0.21 | 1.06 | 0.40 |
| ours T=8 d2304（优化后） | 3.40 | 1.90 | 0.51 | 1.75 | 0.47 |
| ref T=8 d2304 | 3.25 | 2.40 | 0.52 | 1.41 | 0.48 |
| ours T=64 d2304 | 6.27 | 4.42 | 2.65 | 2.57 | 0.86 |
| ref T=64 d2304 | 9.95 | 6.58 | 5.25 | 2.74 | 1.99 |
| ours T=512 d2304 | 7.55 | 5.48 | 2.65 | 2.89 | 0.90 |
| ref T=512 d2304 | 10.82 | 7.31 | 5.25 | 3.07 | 2.22 |

- `T ≤ 8`：scalar 是临界路径，MTE2/MTE3 被 scalar 掩盖；加深 MTE2 预取没有收益。
- `T ≥ 32`：vec 占比上升；ours 因 UB 行数更大而选择 `sub_tile=384`，参考固定 768，ours 的核数约 2×，单核 vec 时间减半，因此 `T ≥ 64` 反超。MTE2 仍不是临界路径。
- 参考在 `T=64` 的 `mte3=1.99` 明显高于 ours（0.86），与其更大的单核输出块一致。

## 6. 248 KB UB 空间分析

- 硬件 UB：253,952 B（248 KB）；当前 TBuf：224 KB−128 B = 229,248 B；**空闲约 24.1 KB**。
- 单 slot 大小 = `(7 + 2L) × align(sub_tile,128) × 2 B`。

| L | sub_tile | 单 slot | 再加 1 slot | 24.1 KB 是否够 | 该 L 的临界 pipe |
|---:|---:|---:|---:|---|---|
| 1 | 768 | 13.8 KB | 13.8 KB | 够 | scalar |
| 4 | 768 | 23.0 KB | 23.0 KB | 刚好 | scalar |
| 8 | 768 | 35.3 KB | 35.3 KB | 不够 | scalar/mte2 |
| 32 | 384 | 51.8 KB | 51.8 KB | 不够 | scalar+vec |
| 64 | 384 | 103.7 KB | 103.7 KB | 不够 | vec |

结论：24.1 KB 只够在 `L ≤ 4` 增加第三 slot，而这正是 scalar 瓶颈区，第三 slot 不改变临界路径；`L ≥ 8` 放不下。其它用途（权重常驻、更大 sub_tile、额外输出缓冲）也因无复用或核数下降而不成立。**建议保留为安全余量**；若要利用，需要重排 UB 行以缩小 `rowsPerSlot`，并同时解决 state 回写源与 out 区重叠的问题，不是小改动。

## 7. 本轮优化与标量瓶颈

| 优化 | 位置 | 效果 |
|---|---|---|
| `-O3` + `__ASC_FTZ__` | `flashinfer/ascendc/attention/causal_conv1d_update_fused/implementation.py:52-53` | 对齐参考编译选项 |
| tiling 一次 96 B MTE2 拷贝到 UB，替代 19 次串行 GM 标量读 | `csrc/kernels/attention/causal_conv1d_update_fused/op_kernel/arch35/causal_conv1d_update_fused.h:191-215` | 固定开销下降 |
| 热循环 tiling 字段本地化、去掉每 chunk 的运行期除法 | 同文件 `:248, :264-270` | 减少标量指令 |
| spec state 分支条件去掉 `stateTokenOffset +` | 同文件 `:324` | conv_state 与参考逐位一致 |
| 通用 tiling key 3 注册（`max_chunk_len > 8`） | `op_kernel/causal_conv1d_update_fused.cpp:35`、`op_host/causal_conv1d_update_fused.cpp:184` | 修复 `T > 8` 启动失败 |
| **blockDim = min(AIV 核数, subtile 数)** | `op_host/causal_conv1d_update_fused.cpp:182-186` | **小 T 的 scalar 瓶颈主因消除**：T=1 4.74→3.13 µs，T=8 4.85→4.01 µs |

标量瓶颈的根因：之前固定发射 64 核，而 T=1 只有 3 个 subtile。61 个空核虽然 `gCount<=0` 提前返回，但仍要在入口读 tiling（64 核并发读同一行）并执行 entry 开销，抬高了临界核的 scalar 时间。按任务数收敛 blockDim 后，T=1 的 scalar 从 3.14 降到 1.64 µs，已低于参考的 1.83 µs。

## 8. 限制与未验证

- 设备为共享状态，msprof 使用 kernel replay；表中数字用于同口径相对比较，不是独占性能承诺。
- `T > 64` 采用多序列（每条 64）比较；单序列大 T 不在两边共同支持范围内（参考约 >71 越界，ours 约 >208 admission 拒绝）。
- 未运行全量回归（1978/80）与 `real_compile`；仓库自带 golden 仍按旧的 `accepted-1` state 偏移语义，`_launch` 缺省参数问题仍在（本报告使用测试 harness 补丁）。
- 混合 `qk_headnum != v_headnum` 未覆盖；FP16 未覆盖。
- 精度对照的 CPU golden 只做了抽样，主对照是 vllm 参考的逐位比较。

## 9. 复现

```bash
# 构建（仓库根目录）
FLASHINFER_CATLASS_ROOT=/tmp/catlass-ref \
python -B -m flashinfer.operators build \
  --kernel-id ascendc/attention/causal_conv1d_update_fused/native/Ascend950 \
  --cache-dir build/cc1d-cache --output-dir build/cc1d-aot-gdn5

# 性能（每 case 5 次，中位）
KIND=ours DIM=2304 T=64 N=5 \
msprof op --application=run_one.sh --output=msp_case --launch-count 5
```

测试脚本位于本地工作目录（`bench4.py`、`run_one.py`、`run_one.sh`），不在仓库内。
