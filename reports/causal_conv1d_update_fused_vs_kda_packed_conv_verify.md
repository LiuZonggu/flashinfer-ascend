# causal_conv1d_update_fused vs vllm KDA packed conv：复测（2026-12-05）

- 被测算子：当前工作区 `causal_conv1d_update_fused`（AOT spec `1e2470…`，即本次改动后的构建）
- 参考实现：`vllm-ascend-kimi-k31: csrc/attention/kda_packed_conv`，commit `eefd7029`，仓库 `git status` 干净、未修改源码
- 设备：Ascend950DT ×8，设备自检 `torch.npu.is_available()=True, device_count=8`
- 环境：CANN 9.2.0、torch 2.10.0+cpu、torch_npu 2.10.0.post7、bisheng（`--npu-arch=dav-3510`）
- 说明：设备为多租户共享，测量期间各卡已有约 8.5 GB HBM 被其他进程占用；以下数字是同一口径下的实测中位数，不是独占基线和性能承诺

## 1. 方法

### 1.1 参考实现构建（未改源码）

与参考仓 `kernels.cmake` 相同：

```bash
bisheng -x asc --npu-arch=dav-3510 -O3 -fPIC -D__ASC_FTZ__ \
  -Wno-deprecated-declarations -I<kda_packed_conv> \
  -c packed_conv1d.asc -o packed_conv1d.o
bisheng -shared -fPIC packed_conv1d.o -o libref_cc1d.so \
  -L/usr/local/Ascend/cann-9.2.0/aarch64-linux/lib64 \
  -lascendc_runtime -lruntime -lprofapi
```

Python 通过 ctypes 调用 `launch_causal_conv1d_update_packed_qkv_beta`，传
`torch.npu.current_stream().npu_stream`，与当前实现使用同一设备、同一 stream、同一组输入张量。
参考 adapter 的 `rank_heads in [12,16]` 限制未使用（绕过 adapter 直接调 launch），但参数字形限制在
kernel 实际支持的 `rank_heads=12/16`。

### 1.2 精度

- 同一份输入分别跑当前实现与参考实现；参考实现直接写 `y`/`beta`/`conv_state`。
- 逐位比较（BF16 `!=` 计数 + float 最大绝对差）。
- CPU FP64 golden 来自本仓 `flashinfer/operators/attention/causal_conv1d_update_fused/cases.py`
  （`y`/`beta`/`conv_state`）。`accepted` 用例两边内核都按 slot 偏移 0 回写、与本仓 golden 的
  `accepted-1` 偏移语义不同，因此这类用例只做“当前 vs 参考”逐位比较，不做 golden 对照；
  `null_block_id` 用例同理只做内核间比较。

### 1.3 性能

- `msprof op`（msopprof），`--replay-mode=kernel`，应用内先跑 5 次预热，再采集 20 次
  `Task Duration(us)`，取中位数；解析时按 kernel 名过滤掉同进程的 `ZerosLike` 辅助 launch。
- 只比较设备 kernel 时间。host 侧路径不同（当前实现：公开 Python API → ACLNN adapter；
  参考：ctypes → 直接 launch），未做端到端 host 延迟对比。
- 两种实现各自使用自己的 tiling：当前实现按 UB admission 选 `sub_tile`（长序列时为 384），
  参考固定取 `rank_width` 可整除的 768/512/自身；表内列出实际 `Block Dim`。

## 2. 精度结果（16 个形状）

`o-r` 为当前实现 vs 参考的逐位差异（不匹配元素数, float 最大绝对差）；
`y|g` 为 vs FP64 golden 的 `y` 最大绝对差；`b|g`/`s|g` 为 vs golden 的逐位差异。

| case | T | dim | 序列 | o-r y | o-r beta | o-r state | y\|g (ours/ref) | beta\|g (ours/ref) | state\|g (ours/ref) |
|---|---:|---:|---:|---|---|---|---|---|---|
| d768_t1 | 1 | 768 | 1 | 0 | 0 | 0 | 0.0310 / 0.0310 | 0 / 0 | 0 / 0 |
| d768_t4 | 4 | 768 | 1 | 0 | 0 | 0 | 0.0308 / 0.0308 | 0 / 0 | 0 / 0 |
| d768_multi | 5 | 768 | 3 | 0 | 0 | 0 | 0.0226 / 0.0226 | 0 / 0 | 0 / 0 |
| d768_null | 6 | 768 | 3 (含 null) | 0 | 0 | 0 | 仅内核间比较 | 仅内核间比较 | 仅内核间比较 |
| d2304_t1 | 1 | 2304 | 1 | 0 | **12 / 1.492** | 0 | 0.0294 / 0.0294 | **0 / 12** | 0 / 0 |
| d2304_t8 | 8 | 2304 | 1 | 0 | 0 | 0 | 0.0307 / 0.0307 | 0 / 0 | 0 / 0 |
| d2304_t32 | 32 | 2304 | 1 | 0 | 0 | 0 | 0.0312 / 0.0312 | 0 / 0 | 0 / 0 |
| d2304_t64 | 64 | 2304 | 1 | 0 | 0 | 0 | 0.0312 / 0.0312 | 0 / 0 | 0 / 0 |
| d2304_multi64 | 128 | 2304 | 2 | 0 | 0 | 0 | 0.0312 / 0.0312 | 0 / 0 | 0 / 0 |
| d4608_t8 | 8 | 4608 | 1 | 0 | 0 | 0 | 0.0311 / 0.0311 | 0 / 0 | 0 / 0 |
| d4608_t64 | 64 | 4608 | 1 | 0 | 0 | 0 | 0.0312 / 0.0312 | 0 / 0 | 0 / 0 |
| accepted | 7 | 2304 | 2 | 0 | **4 / 2.0** | 0 | 仅内核间比较 | 仅内核间比较 | 仅内核间比较 |
| accepted_fallback | 7 | 2304 | 2 | 0 | **4 / 0.742** | 0 | 仅内核间比较 | 仅内核间比较 | 仅内核间比较 |
| d2304_8x64 | 512 | 2304 | 8 | 0 | 0 | 0 | 0.0313 / 0.0313 | 0 / 0 | 0 / 0 |
| d4608_8x64 | 512 | 4608 | 8 | 0 | 0 | 0 | 0.0617 / 0.0617 | 0 / 0 | 0 / 0 |
| cap_gt_tokens | 5 | 768 | 2 | 0 | 0 | 0 | 0.0303 / 0.0303 | 0 / 0 | 0 / 0 |

结论：

- `y` 与 `conv_state`：**16/16 用例当前实现 vs 参考逐位相同**（max diff = 0）。
- `beta`：13/16 逐位相同；3 个小 `T` 形状参考实现少写/截断（`DataCopy` 的 32B 块粒度），
  当前实现与 FP64 golden 逐位一致，参考实现与该 golden 不一致（最大 2.0）。
- 两边 `y` 与 FP64 golden 的差异为 BF16 量化误差（0.0226–0.0617），且两边数值完全相同。
- `null_block_id` 序列：两边内核都会写 beta（均与本仓 golden 的“整条跳过”不同），内核间逐位一致。

## 3. 性能结果（kernel Task Duration，20 次中位数）

`Block Dim` 为两种实现实际发射宽度；`Δ` = (ours − ref) / ref。

| case | T | dim | ours (us) | Block Dim | ref (us) | Block Dim | Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| d768_t1 | 1 | 768 | 2.692 | 6 | 2.390 | 6 | +12.6% |
| d768_multi | 5 | 768 | 3.546 | 18 | 3.239 | 18 | +9.5% |
| d2304_t1 | 1 | 2304 | 2.726 | 3 | 2.567 | 3 | +6.2% |
| d2304_t8 | 8 | 2304 | 3.437 | 3 | 3.145 | 3 | +9.3% |
| d4608_t8 | 8 | 4608 | 3.677 | 6 | 3.275 | 6 | +12.3% |
| d2304_t64 | 64 | 2304 | 6.577 | 6 | 10.038 | 3 | −34.5% |
| d2304_multi64 | 128 | 2304 | 7.004 | 12 | 10.445 | 6 | −32.9% |
| d4608_t64 | 64 | 4608 | 6.549 | 12 | 9.753 | 6 | −32.9% |
| d2304_8x64 | 512 | 2304 | 7.961 | 48 | 11.025 | 24 | −27.8% |
| d4608_8x64 | 512 | 4608 | 10.480 | 64 | 11.361 | 48 | −7.8% |

- 小 `T`（≤8，Block Dim 相同）：当前实现慢 +6%…+13%。
- `T ≥ 64`：当前实现快 8%…35%，主要因为 UB admission 选了 `sub_tile=384`（参考 768），
  发射核数约 2×，单核工作量减半；这是 tiling 差异，不是同 tiling 下的 kernel 效率比较。
- 以上仅为该测量口径（kernel replay、共享设备、20 次中位数）下的实测值，不构成一般性能结论。

## 4. 与既有报告的关系

`reports/causal_conv1d_update_fused_vs_kda_packed_conv.md` 的方向性结论本次复现：
参考 beta 在窄行写入时错位、`T ≥ 64` 当前实现更快；但绝对数字有差异（该报告
`d2304 T=1` 为 +0.6%，本次 +6.2%；`d2304 T=64` 为 −34.2%，本次 −34.5%），
以本次复测为准。该报告的 `T=64/128/256/512` 参考数据与本次 `Block Dim` 一致（OURS 2×），
但本次未复现其 `d4608` 全部数字（本次 `T=64` 参考 9.753 us、当前 6.549 us）。

## 5. 未验证 / 限制

- 未比较 host 端到端调用延迟（ACLNN/torch dispatch vs ctypes 直接 launch 不可比）。
- 未覆盖 FP16、`qk_headnum != v_headnum` 混合布局、`rank_heads > 16`（参考 kernel 的
  beta staging 固定 16 元素行）。
- 参考 kernel 在 `batch * subTilesPerSeq > 64` 且 `len` 大时会使用双 slot，按源码静态估算
  可能超过 224 KiB UB；本次矩阵未触发，未实测。
- 当前实现的 4 个仓库 `real_compile` 失败（case3/4/5/11）原因已定位为与本仓 golden 的语义差异
  （state 回写偏移、null block 的 beta、case11 golden 越界），本次复测显示这些行为与参考实现逐位一致。
- 未做图捕获/replay、未跑全量回归。

## 6. 复现命令（本次实际执行）

```bash
# 1) 参考 kernel（/tmp/cc1d_ref）
bisheng -x asc --npu-arch=dav-3510 -O3 -fPIC -D__ASC_FTZ__ \
  -Wno-deprecated-declarations -I<kda_packed_conv> \
  -c packed_conv1d.asc -o packed_conv1d.o
bisheng -shared -fPIC packed_conv1d.o -o libref_cc1d.so \
  -L/usr/local/Ascend/cann-9.2.0/aarch64-linux/lib64 \
  -lascendc_runtime -lruntime -lprofapi

# 2) 精度（/tmp/cc1d_cmp/compare.py，每 case 一个子进程）
PYTHONPATH=<repo> ASCEND_CUSTOM_OPP_PATH=<release>/packages/vendors/flashinfer_causal_conv1d_update_fused \
FLASHINFER_AOT_PATHS=/tmp/fi_release FLASHINFER_ACLNN_ADAPTER_PATH=/tmp/fi_adapter \
FLASHINFER_NPU_JIT_DISABLE=1 FLASHINFER_NPU_TUNING_DB= \
python -B compare.py <case-index>

# 3) 性能（/tmp/cc1d_cmp/perf_driver.py）
msprof op --application=/tmp/cc1d_cmp/bench_app.sh --output=<dir> \
  --launch-count=20 --launch-skip-before-match=5 --warm-up=0
```

脚本在 `/tmp/cc1d_cmp/`（compare.py、bench_one.py、bench_app.sh、perf_driver.py），未提交到仓库。

## 7. 追加：tiling 读取方式 A/B（GET_TILING_DATA vs 96B MTE2 暂存）

- 对照构建：仅把 device 端 tiling 读取块替换为仓库其他算子使用的
  `GET_TILING_DATA(t, tilingAddr)`；host 侧两边都是 `context->GetTilingData<T>()`，无差异。
  两个 AOT spec：现状 `1e2470…`，`GET_TILING_DATA` 变体 `1b6b7a8f…`。
- 方法：`msprof op` kernel replay，5 次预热 + 20/40 次采集，中位数；
  同一 case 交替切换两个构建并各自重新 freeze，避免时间段偏差。

| case | 现状 (us) | GET_TILING_DATA (us) | Δ 范围（多次交替） |
|---|---:|---:|---:|
| d768 T=1 | 2.521 | 2.619 | −1.4% / +3.9% |
| d2304 T=1 | 2.840 | 2.808 | +2.4% / −1.1% |
| d2304 T=4 | 3.168–3.208 | 3.225–3.251 | +0.5% … +3.6% |
| d2304 T=8 | 3.500–3.561 | 3.530–3.623 | −0.9% … +3.6% |
| d2304 T=32 | 6.447 | 6.441 | −0.1% |
| d2304 T=64 | 6.672 | 6.754 | +0.5% / +1.2% |
| d2304 8×64 (512) | 7.963 | 7.969 | +0.1% / +1.2% |

- 结论：差异在运行噪声内（约 ±0.1 us，符号在重复测量中不稳定），没有可测到的一致变化；
  大 T 基本为 0。此前“96B MTE2 暂存降低固定开销”的说法本次未能单独测出收益。
- 数值回归：`GET_TILING_DATA` 变体的真机 `real_compile` 结果为 8 passed / 4 failed，
  失败 case 与现状完全相同（case3/4/5/11，均为已知的 golden 语义差异），未见新差异。
- 源码与冻结元数据已恢复现状（header sha256 `b7e42fb7…`，spec `1e2470…`）；变体只存在于 /tmp。
