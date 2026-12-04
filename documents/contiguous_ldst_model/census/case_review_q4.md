# Q4TritonKernel 逐 kernel 复核（交叉核对用，第二种口径）

> 来源：2026-11-26 的一次独立的只读复核，逐个读 kernel 源码得出，
> 与 `ast_q4.md`（AST 启发式普查）是两种独立方法。
> **注意：`ast_q4.md` 的 mask 判定在线上语料上不可信**（抽查
> `_layer_norm_fwd_1pass_kernel_npu_simd`：mask 是 `cols < N`，`N` 为运行时参数，
> AST 普查标成 static）。Q4 的 mask 与 dtype 分布以本文为准。
> 没有修改任何文件，没有运行任何设备代码；统计用的临时数据集已删除。
> 下文保留复核报告原文（英文），未做翻译，以免转写出错。

The collection is found as **Q4TritonKernel**; `Q4Kernel`, `q4_kernel`, `binned_copy_gather`
and `binned_copy_wgrad` do not occur in it. It has 95 distinct kernel-variant rows covering
793 load and 273 store sites, and 80 of the 95 are contiguous-dominated.

## 1. Where the collection lives

| Location | Form | Version |
|---|---|---|
| `D:/work_wj/Q4TritonKernel算子分析/Q4TritonKernel/` | git clone of `https://gitcode.com/TritonAscendTest/Q4TritonKernel.git`, branch `main`, clean tree | HEAD `8f50beb2`, 2026-11-13 |
| `D:/work_wj/Q4TritonKernel算子分析/triton-ascend-costmodel-tests/cases/operator_repos/Q4TritonKernel/` | pinned bundle | `b82f7e49`, 2026-10-31 |
| `D:/work_wj/triton-ascend-costmodel-tests/cases/operator_repos/Q4TritonKernel/` | same bundle, identical upstream sources | `b82f7e49` |
| `D:/work_wj/cc-harness/triton-ascend-costmodel-tests/cases/operator_repos/Q4TritonKernel/` | same bundle, identical upstream sources | `b82f7e49` |
| `D:/work_wj/costmodel-tests/cases/operator_repos/Q4TritonKernel/` | same bundle, identical upstream sources | `b82f7e49` |

- **Kernel source form:** every kernel body is defined inline in pytest files; there is no separate kernel module.
  - The clone has 45 `.py` in the root (41 test files, `test_common.py`, plus 3 helper scripts) and 67 in `customer_shape_autotune/` (66 test files plus `test_large_shape.py`, which defines no kernel).
  - `test__cache_update_kernel.py` in the root defines no Triton kernel.
  - `kernels.txt` lists 65 lines (64 unique names; `_swiglu_quant_kernel` appears twice).
- **Manifests:** each bundle has `manifest.json` and `manifest.full.json` (106 test-file entries each), `manifest.original.json` (40), `manifest.autotune.json` (66), `source.json` (commit and SHA256), `inventory.json`, and 368 files under `manifests/hourly/`.
- **Tuned configs:** the bundles' `autotune_cache/` holds 383 JSON files recording real NPU autotune winners for 60 autotune-directory kernels (620 entries).
- **Docs:** 8 `.md` analysis notes and one `.xlsx` in `D:/work_wj/Q4TritonKernel算子分析/`, plus the bundle's `README.md` and `AUTOTUNE_EVALUATION.md`.
- **Prior census already present:** `D:/work_wj/contiguous-final/_scratch/ldst_census/ast_q4.md` (and `.json`), with an identical copy at `D:/work_wj/contiguous-recalib/documents/contiguous_ldst_model/census/ast_q4.md`. It is an AST-heuristic pass (120 launched kernels, dtype "unknown" for 683 of 683 typed contiguous sites).
- **Version skew:** between `b82f7e49` and `8f50beb2`, 11 functions changed, all in `customer_shape_autotune/`:
  - the 4 dsv4 kernels and their helper;
  - `_sparse_mla_fused_kernel` and `_sparse_mla_fwd_split_dim_kernel`;
  - `fused_rope_qk_mqa_kernel_opt` (comments only).
- **Searched but empty:** `contiguous-recalib/`, `contiguous-final/` and `63-workspace/` contain no Q4 kernel sources. `binned_copy` appears only in megablocks tests and scalar-load notes elsewhere under `D:/work_wj/`.
- **Quantization kernels:** the only ones in the collection are `_swiglu_quant_kernel` (two variants) and the int8 branch of `add_rmsnorm_bias_kernel`.

## 2. Scope, legend and verification

- **Rows:** 95 in total, 44 in root-directory files and 51 only in `customer_shape_autotune/`.
  - Root and autotune copies with the same body share one row.
  - Where the two differ (dsv4, sparse-MLA, paged-decode reduce), each version gets its own row tagged `[old]`/`[new]` or `[R]`/`[C]`.
- **Coverage:** these rows cover all 129 launched kernel functions with memory access in the clone. 123 are matched exactly; the other 6 are byte-identical duplicates in other files.
- **Verification:** my annotated load/store counts were checked by script against the `tl.load(` / `tl.store(` counts in 124 kernel bodies, with 0 mismatches.
- **Path prefixes:** `R:` is `D:/work_wj/Q4TritonKernel算子分析/Q4TritonKernel/`, `C:` is that plus `customer_shape_autotune/`. `≡C a-b` marks the identical autotune-directory body.

Site notation is `count kind dtype mask`:

| Field | Codes |
|---|---|
| kind | `sc` scalar direct; `si` scalar whose address comes from a loaded value; `xs`/`x1` scatter store to a data-dependent index; `c1` 1-D contiguous; `c2` 2-D tile, unit-stride innermost (includes `make_block_ptr` tiles); `c2T` same but unit stride along the row axis (Kᵀ); `r1` 1-D constant non-unit stride; `R2` 2-D with non-unit or replicated inner stride; `g1` 1-D gather; `g2`/`g2T` 2-D tile whose row base comes from a loaded index, unit-stride inner |
| dtype | `elt` = pointer element type, i.e. not statically known |
| mask | `–` none; `st` static (derivable from constexpr only); `dyn` dynamic (runtime scalar, loaded data, or `boundary_check`) |
| prefix `h` | site lives in an inlined `@triton.jit` helper |

Other columns:
- **Loop:** `none`; `lcd` loop-carried dependency; `ind` independent iterations; `gs` grid-stride. Trip count is `s` static or `d` dynamic.
- **Mode:** `def` = no `compile_mode` stated; `simd`; `simt` = `simt_only`; `mix`. `nw?` = num_warps unstated.
- **Dense (item 8):** `Y` fully dense; `Y*` dense per row/page once the base is resolved; `P` partial; `N` no.

## 3. Per-kernel census

### 3a. Root-directory test files (44 rows; none states a compile mode)

| # | kernel · R file:lines | L/S | loads | stores | loop/trip | compute | mode · nw · grid | elems/program (main sites) | dense |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `_chunk_gla_fwd_kernel_o` · `test__chunk_gla_fwd_kernel_o.py`:24-133 | 10/1 | 2 sc i32 –; 2 si i64 –; 6 c2 elt dyn | 1 c2 elt dyn | lcd·s(1) | dot | def · nw? · (⌈V/64⌉,NT,B·H) | 64×64 tiles ×6; out 64×64 | Y |
| 2 | `_decode_bnsd_score_attn_chunk_kernel` · `test__decode_bnsd_score_attn_chunk_kernel.py`:41-295 (≡C 268-522) | 6/6 | 1 sc i32 –; 1 sc i64 –; 2 c2 elt dyn; 2 g2 elt dyn | 1 c2 elt dyn; 1 c1 f32 dyn; 2 c2 f32 dyn; 2 c2 i32 dyn | lcd·d | dot+topk | R def nw4; C def nw{2,4,8} · (B·C,KVH) | q/sink/o BSH×BSD; k BSD×BN; v BN×BSD | Y* |
| 3 | `_decode_bnsd_score_topk_chunk_kernel` · `test__decode_bnsd_score_topk_chunk_kernel.py`:44-311 (≡C 291-572) | 6/10 | 2 sc i64 –; 1 c1 i32 dyn; 1 c2 elt dyn; 1 si i64 –; 1 g2T elt dyn | 3 c2 f32 dyn; 3 c2 i32 dyn; 2 r1 f32 dyn; 2 r1 i32 dyn | lcd·d | dot+topk | R def nw4; C def nw{2,4,8} · (B·C,KVH) | q BSH×BSD; k BSD×BN; cand BSH×BST | Y* |
| 4 | `_fia_prep_kernel` · `test__fia_prep_kernel.py`:16-87 (≡C 107-178) | 5/4 | 2 sc i32 –; 1 c1 i32 –; 1 g1 i32 dyn; 1 si i32 – | 1 c1 i32 –; 1 x1 i32 dyn; 1 xs i32 –; 1 sc i32 – | none | scan | R def nw1; C simt nw{1,2}·sb{1,4,8} · (T) | 8-wide int32 vectors | N |
| 5 | `_fused_gather_attn_dsv4_kernel` [old] · `test__fused_gather_attn_dsv4_kernel.py`:324-601 (+h 158-305) | 27/9 | 8 c2 bf16 dyn; 1 sc i32 –; 1 c1 i32 dyn; 1 c1 f32 dyn; h7 r1 u8 dyn; h7 g2 u8 dyn; h2 R2 u8 dyn | 8 c2 bf16 dyn; 1 c1 f32 dyn | lcd·d | dot+dequant | def · nw4 or 8 · (⌈h_q/BH⌉,T) | q BH×512; per iter 7×(BN×64) B nope, 2×(BN×64) B rope, 7×BN B scale | P |
| 6 | `…dsv4_dual_scope_kernel` [old] · `test__fused_gather_attn_dsv4_dual_scope_kernel.py`:361-749 (+h 177-326) | 29/9 | as row 5 with 2 sc i32 and 2 c1 i32 | as row 5 | lcd·d | dot+dequant | def · nw4 or 8 · (⌈h_q/BH⌉,T) | as row 5, two loops | P |
| 7 | `…dsv4_splitk_kernel` [old] · `test__fused_gather_attn_dsv4_splitk_kernel.py`:360-612 (+h 194-343) | 26/9 | as row 5 without the sink load | 8 c2 f32 dyn; 1 c1 f32 dyn | lcd·d | dot+dequant | def · nw4 or 8 · (⌈h_q/BH⌉,T,S) | as row 5; fp32 partials | P |
| 8 | `…dsv4_dual_scope_splitk_kernel` [old] · `test__fused_gather_attn_dsv4_dual_scope_splitk_kernel.py`:424-787 (+h 261-410) | 28/9 | as row 7 with 2 sc i32 and 2 c1 i32 | as row 7 | lcd·d | dot+dequant | def · nw4 or 8 · (⌈h_q/BH⌉,T,S) | as row 7 | P |
| 9 | `_combine_splitk_kernel_8_optimized` · `test__fused_gather_attn_dsv4_splitk_kernel.py`:813-995; `…dual_scope_splitk_kernel.py`:988-1172 | 17/2 | 9 c1 f32 dyn; 8 c2 f32 dyn | 1 c2 bf16 dyn; 1 c1 f32 dyn | ind·s(1) | red | def · nw{4,8} · (T,⌈h_q/BH⌉) | 8×(BH×512) fp32 in; BH×512 bf16 out | Y |
| 10 | `_combine_splitk_kernel` · same files 614-800 and 789-977 | 9/2 | 5 c1 f32 dyn; 4 c2 f32 dyn | 1 c2 bf16 dyn; 1 c1 f32 dyn | ind·s(4) | red | def · nw4 · (T,⌈h_q/BH⌉) | 4×(BH×BLOCK_D) fp32 | Y |
| 11 | `_combine_splitk_kernel_2` · same files 999-1133 and 1174-1309 | 5/2 | 3 c1 f32 dyn; 2 c2 f32 dyn | 1 c2 bf16 dyn; 1 c1 f32 dyn | ind·s(4) | red | def · nw4 · (T,⌈h_q/BH⌉) | 2×(BH×BLOCK_D) fp32 | Y |
| 12 | `_gqa_share_sparse_decode_bnsd_kernel` · `test__gqa_share_sparse_decode_bnsd_kernel.py`:60-303 (≡C 149-515) | 19/2 | 1 sc i32 –; 3 sc i64 –; 2 c2 elt dyn; 2 c1 i32 dyn; 4 g1 i64 dyn; 1 si i32 dyn; 2 si i64 dyn; 4 g2 elt dyn | 1 c2 elt dyn; 1 c1 f32 dyn | lcd·s or d | dot | R def nw4; C def nw{2,4,8} · (B·C,KVH) | q/o BSH×BSD; k BSD×BSN; v BSN×BSD | Y* |
| 13 | `_layer_norm_fwd_1pass_kernel_npu_simd` · `test__layer_norm_fwd_1pass_kernel_npu_simd.py`:34-96 | 5/3 | 5 c1 elt dyn | 2 sc f32 –; 1 c1 elt dyn | gs·d | red | def (simd only in the name) · nw? · (⌈vec/ng⌉,ng) | BLOCK_N-wide rows | Y |
| 14 | `_merge_topk_attn_out_bnsd_kernel` · `test__merge_topk_attn_out_bnsd_kernel.py`:16-88 (≡C 124-196) | 2/1 | 1 sc f32 –; 1 c1 elt dyn | 1 c1 elt dyn | lcd·s | red | R def nw?; C simt nw{1,2}·sb{4,8} · (B,QH) | BLOCK_SIZE_D per chunk | Y |
| 15 | `_paged_decode_fused_kernel` [7 loads] · `test__paged_decode_fused_kernel.py`:17-124 (≡C 135-262) | 7/1 | 2 sc i32 –; 1 c2 elt st; 1 c1 i32 dyn; 1 g2 elt dyn; 1 R2 f32 dyn; 1 c1 f32 st | 1 c2 elt st | lcd·d | dot | R def nw4; C def nw{4,8} · (T,⌈H/BH⌉) | q/o BH×BD; kv BK×BD | Y* |
| 16 | `_paged_decode_fused_kernel` [6 loads] · `test__paged_decode_split_kernel.py`:155-247 | 6/1 | as row 15 without the sink load | 1 c2 elt st | lcd·d | dot | def · nw4 · (T,⌈H/BH⌉) | as row 15 | Y* |
| 17 | `_paged_decode_split_kernel` · `test__paged_decode_split_kernel.py`:25-153 (≡C 139-275) | 6/3 | as row 16 | 2 c1 f32 st; 1 c2 f32 st | lcd·d | dot | R def nw4; C def nw{4,8} · (T,⌈H/BH⌉,S) | plus m/l BH, acc BH×BD | Y* |
| 18 | `_paged_decode_reduce_kernel` [R] · `test__paged_decode_split_kernel.py`:249-320 | 6/1 | 2 sc i32 –; 3 sc f32 –; 1 c1 f32 st | 1 c1 elt st | lcd·s | red | def · nw4 · (T,H,⌈D/dc⌉) | D_CHUNK per split | Y |
| 19 | `_paged_decode_reduce_kernel` [C] · C `test__paged_decode_split_kernel.py`:299-401 | 6/2 | 2 sc i32 –; 1 sc f32 –; 2 r1 f32 dyn; 1 c2 f32 dyn | 2 c1 elt st | none | red | def · nw{1,2,4,8} · (T,H,⌈D/32⌉) | S×D_CHUNK acc; D_CHUNK out | Y |
| 20 | `_paged_mla_fwd_kernel` · `test__paged_mla_fwd_kernel.py`:11-125 (≡C 103-262) | 6/1 | 2 c2 elt st; 2 sc i32 –; 2 g2 elt dyn | 1 c2 elt st | lcd·d | dot | R def nw?; C def nw{4,8} · (B,⌈H/16⌉) | q 16×D_nope, 16×D_rope; k BN×D_nope, BN×D_rope | Y* |
| 21 | `_pool_kernel` · `test__pool_kernel.py`:185-304; `test_pool_kernel.py`:157-278 (≡C 224-345) (+h `_pooled_blocked`) | 19/2 | 6 sc i32 –; 1 c1 f32 –; 2 c2 f32 –; 2 c2 f32 st; h4 c2 f32 dyn; h4 g2 f32 dyn | 2 c1 bf16 – | gs·d | red | R def; C simt nw{1,2,4,8}·sb{1,2,4,8} · (P) | HEAD_DIM-wide rows; tiles ≤8×HEAD_DIM | Y* |
| 22 | `_pooled_blocked_kernel` · `test__pooled_blocked.py`:124-139 (+h 12-119) | 8/1 | h4 c2 f32 dyn; h4 g2 f32 dyn | 1 c1 f32 – | lcd·s | red | def · nw? · (1) | tiles ≤8×HEAD_DIM | Y* |
| 23 | `_prefill_bnsd_score_attn_kernel` · `test__prefill_bnsd_score_attn_kernel.py`:64-219 (≡C 136-295) | 8/2 | 4 sc i32 –; 1 c2 elt dyn; 1 sc i64 –; 2 g2 elt dyn | 1 r1 f32 dyn; 1 c2 elt dyn | lcd·d | dot | R def nw4; C def nw{4,8,16} · (Q_blk,KVH) | q BSQ·BSH×BSD; k BSD×BSN; v BSN×BSD | Y* |
| 24 | `_prefill_bnsd_score_kernel` · `test__prefill_bnsd_score_kernel.py`:69-260 (≡C 149-348) | 9/2 | 4 sc i32 –; 1 c2 elt dyn; 2 sc i64 –; 2 g2T elt dyn | 2 r1 f32 dyn | ind·d | dot | R def nw4; C def nw{2,4,8} · (Q_blk·C,KVH) | q BSQ·BSH×BSD; k BSD×BSN | Y* |
| 25 | `_recompute_w_u_fwd_kernel` · `test__recompute_w_u_fwd_kernel.py`:24-141 | 10/3 | 2 sc i32 –; 2 si i32 –; 1 r1 elt dyn; 4 c2 elt dyn; 1 c1 elt st | 3 c2 elt dyn | ind·s | dot | def · nw? · (NT,B·H) | BT×BT, BT×64 tiles | Y |
| 26 | `_sparse_attn_v4_paged_prefill_kernel` · `test__sparse_attn_v4_paged_prefill_kernel.py`:10-154 (≡C 139-283) | 10/1 | 1 c2 elt st; 4 sc i32 –; 2 c1 i32 dyn; 2 g2 elt dyn; 1 c1 elt st | 1 c2 elt st | lcd·d | dot | R def nw8; C simd nw{4,8,16} · (T,⌈H/16⌉) | q 16×BD; kv BK×BD | Y* |
| 27 | `_sparse_gqa_chunk_prefill` · `test__sparse_gqa_chunk_prefill.py`:10-109 (≡C 175-276) | 8/1 | 4 sc i32 –; 1 c2 elt st; 1 c1 i32 dyn; 2 g2 elt dyn | 1 c2 elt st | lcd·d | dot | R def nw4; C def nw{1,2,4,8} · (max_q,nb·KVH) | q BM×HD; k HD×BN; v BN×HD | Y* |
| 28 | `_sparse_gqa_prefill` · `test__sparse_gqa_prefill.py`:10-104 (≡C 169-263) | 6/1 | 2 sc i64 –; 1 c2 elt st; 1 c1 i32 dyn; 2 g2 elt dyn | 1 c2 elt st | lcd·d | dot | R def nw4; C def nw{1,2,4,8} · (max_s,nb·KVH) | as row 27 | Y* |
| 29 | `_sparse_mla_decode_fused_kernel` · `test__sparse_mla_decode_fused_kernel.py`:11-201 (≡C 146-341) | 11/4 | 5 c2 bf16 st; 1 c1 i32 st; 5 g2 bf16 dyn | 4 c2 bf16 st | lcd·s | dot | R def nw4; C def nw{2,4,8} · (bs,⌈H/16⌉) | q 16×128 ×5; kv BK×128 ×5 | Y* |
| 30 | `_sparse_mla_decode_split_kernel` · `test__sparse_mla_decode_split_kernel.py`:13-210 (≡C 187-395) | 11/5 | as row 29 | 1 c1 f32 st; 4 c2 bf16 st | lcd·s | dot | R def nw4; C simd nw{2,4,8} · (bs,⌈H/16⌉,S) | as row 29 | Y* |
| 31 | `_sparse_mla_fused_kernel` [old] · `test__sparse_mla_fused_kernel.py`:67-258 (pinned C 198-389) | 12/4 | 5 c2 bf16 st; 1 sc i32 –; 1 c1 i32 st; 5 g2 bf16 dyn | 4 c2 bf16 st | lcd·s | dot | def · nw4 · (seq,⌈H/16⌉) | as row 29 | Y* |
| 32 | `_sparse_mla_fwd_split_dim_kernel` [old] · `test__sparse_mla_fwd_split_dim_kernel.py`:98-242 (pinned C 174-319) | 11/4 | 5 c2 bf16 –; 1 c1 i32 dyn; 5 g2 bf16 dyn | 4 c2 elt – | lcd·d | dot | def · nw{1,2,4} · (seq) | q H×128 ×5; kv BN×128 ×5 | Y* |
| 33 | `_sparse_mla_split_k_kernel` · `test__sparse_mla_split_k_kernel.py`:27-171 (≡C 181-375) | 11/5 | as row 29 | 1 c1 f32 st; 4 c2 bf16 st | lcd·s | dot | R def nw4; C def nw{2,4,8} · (seq,⌈H/16⌉,S) | as row 29 | Y* |
| 34 | `_store_kv_cache_prefix_valid_npu_kernel` · `test__store_kv_cache_prefix_valid_npu_kernel.py`:10-61 (≡C 128-179) | 4/2 | 1 sc i32 –; 1 sc i64 dyn; 2 c1 elt dyn | 2 c1 elt dyn | none | copy | R def nw?; C simt nw{1..32}·sb{1..32} · (rows,⌈dim/128⌉,2) | 128-wide rows | Y* |
| 35 | `_tiled_sparse_decode_kernel` · `test__tiled_sparse_decode_kernel.py`:28-192 (≡C 137-289) | 7/3 | 1 c1 bf16 dyn; 1 c1 bf16 –; 1 sc i32 –; 1 c1 i32 dyn; 1 g2 fp8 dyn; 1 R2 u8 dyn; 1 g2 bf16 dyn | 1 c1 bf16 dyn; 1 c1 bf16 –; 1 sc f32 – | lcd·d | red (no tl.dot) | def · nw{4,8} · (B,H) | q 512+64; kv BT×512 B; scale BT×512 lanes; rope BT×64 | P |
| 36 | `chunk_fwd_kernel_o_npu_kernel` · `test_chunk_fwd_kernel_o_npu_kernel.py`:36-125 (≡C 164-263) | 8/1 | 3 sc i32 –; 4 c2 elt dyn; 1 c1 elt dyn | 1 c2 elt dyn | lcd·d | dot | R def nw4; C def nw{1,2,4,8} · (⌈V/64⌉,N·H) | BT×64 tiles | Y |
| 37 | `chunk_gated_delta_rule_fwd_kernel_h_blockdim64_npu_kernel` · `test_…_h_blockdim64_npu_kernel.py`:49-225 (≡C 176-357) | 11/6 | 3 sc i32 –; 2 c2 elt st; 3 c2 elt dyn; 1 c2T elt dyn; 1 sc elt –; 1 c1 elt dyn | 4 c2 f32 dyn; 2 c2 elt dyn | lcd·d | dot | R def nw4; C def nw{2,4,8} · (1,N·H) | state 128×64; w BT×128; k 128×BT | Y |
| 38 | `chunk_gated_delta_rule_fwd_kernel_h_npu` · `test_chunk_gated_delta_rule_fwd_kernel_h_npu.py`:30-227 | 15/5 | 3 sc i32 –; 1 sc i64 –; 2 c2 f32 dyn; 3 c2 elt dyn; 1 sc elt –; 1 r1 elt dyn; 2 c1 elt st; 2 c2T elt dyn | 4 c2 f32 dyn; 1 c2 elt dyn | lcd·d | dot | def · nw4 · (⌈V/32⌉,N·H) | state 64×BV; BT×64 tiles | Y |
| 39 | `chunk_scaled_dot_kkt_fwd_trans_kernel` · `test_chunk_scaled_dot_kkt_fwd_trans_kernel.py`:36-107 | 7/1 | 4 sc i32 –; 2 c1 elt dyn; 1 c2 elt dyn | 1 c2 f32 dyn | lcd·d | dot | def · nw4 · (NT,1) | BT×BK | Y |
| 40 | `l2norm_fwd_kernel_opt` · `test_l2norm_fwd_kernel_opt.py`:11-34 | 1/1 | 1 c2 elt dyn | 1 c2 elt dyn | ind·d | red | def · nw8 or 4 · (cores) | BT×BD rows | Y |
| 41 | `merge_16x16_to_32x32_inverse_kernel` · `test_merge_16x16_to_32x32_inverse_kernel.py`:12-79 | 7/3 | 2 sc i32 –; 2 si i32 –; 3 c2 f32 dyn | 3 c2 f32 dyn | none | dot | def · nw4 · (NT,B·H) | 16×16 ×3 | Y |
| 42 | `merge_fwd_bwd_kernel` · `test_merge_fwd_bwd_kernel.py`:30-148 (≡C 38-158) | 12/2 | 6 sc i32 –; 6 c2 elt st | 2 c2 elt st | lcd·d | dot | def · nw{2,4} · (⌈V/BV⌉,HV) | BK×BV (BV 32 or 64) | Y |
| 43 | `pre_process_fwd_kernel_merged` · `test_pre_process_fwd_kernel_merged.py`:81-314 (≡C 94-371) | 31/5 | 2 sc i64 –; 2 sc f32 –; 9 c2 elt dyn; 11 c2T elt dyn; 2 r1 f32 dyn; 5 c1 f32 st | 5 c2 elt st | lcd·d | dot | def · nw{2,4} · (⌈V/BS⌉+⌈K/BS⌉,HV) | BT×64 tiles; hm 64×BS | Y |
| 44 | `recompute_w_u_fwd_kernel_npu_kernel` · `test_recompute_w_u_fwd_kernel_npu_kernel.py`:27-106 | 9/2 | 2 sc i32 –; 2 si i32 –; 1 c2 f32 dyn; 2 c1 elt dyn; 2 c2 elt dyn | 2 c2 elt dyn | ind·s | dot | def · nw4 · (NT,B) | BT×BT; BT×128 | Y |

In rows 15–17 the `R2 f32` scale site is under `QUANT_KV`, which is False in the Q4 launches, so it is compiled out.

### 3b. Autotune-directory only (51 rows)

| # | kernel · C file:lines | L/S | loads | stores | loop/trip | compute | mode · nw · grid | elems/program (main sites) | dense |
|---|---|---|---|---|---|---|---|---|---|
| 45 | `_mix_fused_kernel` · R `test_mix_fused_kernel.py`:30-94 (≡C `test__mix_fused_kernel.py` 133-197) | 5/1 | 1 c1 f32 –; 4 c1 elt – | 1 c1 elt – | ind·d | red | def (multibuffer) · R nw?; C nw{1,2,4,8} · (cores) | H-wide rows | Y |
| 46 | `_append_local_block_to_topk_idx_kernel` · `test__append_local_block_to_topk_idx_kernel.py`:113-177 | 2/2 | 1 c1 i32 dyn; 1 c2 i32 dyn | 1 c2 i32 dyn; 1 r1 i32 dyn | none | ew | def · nw4 · (⌈B/BSQ⌉,KVH) | BSQ×BT int32 | Y |
| 47 | `_argmax_prob_kernel` · `test__argmax_prob_kernel.py`:87-117 | 1/2 | 1 c1 elt dyn | 1 sc i64 –; 1 sc f32 – | gs·d, lcd·d | red | def · nw{16,2,4,8} · (min(cores,B)) | BLOCK_V per chunk | Y |
| 48 | `_cache_update_kernel` · `test__cache_update_kernel.py`:104-139 | 7/2 | 5 sc i32 –; 2 c1 f32 – | 2 c1 f32 – | gs·d | copy | simt · nw{1,2,4}·sb{1..16} · (P) | HEAD_DIM-wide rows | Y* |
| 49 | `_chain_rejection_accept_kernel` · `test__chain_rejection_accept_kernel.py`:92-151 | 6/7 | 4 sc elt –; 2 si f32 – | 5 sc elt –; 2 xs elt – | lcd·s | other | simt · nw{1,2,4}·sb{1,4,8,16} · (B) | scalars only | N |
| 50 | `_chain_rejection_block_sum_kernel` · `test__chain_rejection_block_sum_kernel.py`:103-149 | 4/1 | 2 sc i64 –; 2 c1 f32 st | 1 sc f32 – | gs·d | red | def · nw{1,2,4,8} · (min(B·nblk,cores)) | 2048 | Y* |
| 51 | `_chain_rejection_sample_kernel` · `test__chain_rejection_sample_kernel.py`:74-154 | 7/1 | 3 sc i64 –; 1 c1 f32 st; 1 sc f32 –; 2 c1 f32 st | 1 xs i32 – | none | red | def · nw{1,2,4,8} · (B) | 128 + 2048 | Y* |
| 52 | `_merge_bnsd_score_topk_candidates_kernel` · `test__decode_bnsd_score_attn_chunk_kernel.py`:118-203 (two identical copies) | 2/1 | 1 r1 f32 st; 1 r1 i32 st | 1 sc i32 – | lcd·s | topk | def · nw{1,2,4} · (B,QH) | C·topk candidates | N |
| 53 | `_merge_bnsd_attn_out_kernel` · `test__decode_bnsd_score_attn_chunk_kernel.py`:547-618 (≡ `test__merge_bnsd_attn_out_kernel.py` 111-184) | 3/1 | 1 sc i32 –; 1 sc f32 dyn; 1 c1 elt dyn | 1 c1 elt dyn | lcd·s | red | simt in the dedicated file; def nw{2,4,8} in the other · (B,QH) | BLOCK_SIZE_D per chunk | Y |
| 54 | `_fused_gather_attn_dsv4_kernel` [new] · `test__fused_gather_attn_dsv4_kernel.py`:283-464 (+h 157-262) | 8/3 | 2 c2 bf16 dyn; 1 sc i32 –; 1 c1 i32 dyn; 1 c1 f32 dyn; h1 g2 u8 –; h1 g2 u8 st; h1 g2 bf16 – | 2 c2 bf16 dyn; 1 c1 f32 dyn | lcd·d | dot+dequant | simd · nw{4,8} · (⌈h_q/BH⌉,T) | q BH×512 + BH×64; per iter BN×512 B, BN×32 B, BN×64 | Y* |
| 55 | `…dsv4_splitk_kernel` [new] · `test__fused_gather_attn_dsv4_splitk_kernel.py`:281-469 (+h 158-185) | 7/3 | as row 54 without the sink load | 2 c2 f32 dyn; 1 c1 f32 dyn | lcd·d | dot+dequant | simd · nw{4,8} · (⌈h_q/BH⌉,T,S) | as row 54; fp32 partials | Y* |
| 56 | `…dsv4_dual_scope_kernel` [new] · `test__fused_gather_attn_dsv4_dual_scope_kernel.py`:305-593 (+h 167-194) | 10/3 | as row 54 with 2 sc i32 and 2 c1 i32 | as row 54 | lcd·d | dot+dequant | simd · nw{4,8} · (⌈h_q/BH⌉,T) | as row 54, two loops | Y* |
| 57 | `…dsv4_dual_scope_splitk_kernel` [new] · `test__fused_gather_attn_dsv4_dual_scope_splitk_kernel.py`:292-581 (+h 167-194) | 9/3 | as row 55 with 2 sc i32 and 2 c1 i32 | as row 55 | lcd·d | dot+dequant | simd · nw{4,8} · (⌈h_q/BH⌉,T,S) | as row 55 | Y* |
| 58 | `_glm5_next_lightning_indexer_score_kernel` · `test__glm5_next_lightning_indexer_score_kernel.py`:110-190 | 10/1 | 1 c1 i32 dyn; 1 sc i32 –; 3 si i32 –; 1 c1 f32 –; 2 c2 f32 dyn; 1 g1 i32 dyn; 1 g2 f32 dyn | 1 c1 f32 dyn | gs·d | red (no tl.dot) | def · nw{1,2,4,8} · (min(rows·chunks,256)) | k 128×HEAD_DIM | P |
| 59 | `_kda_gate_fwd_kernel` · `test__kda_gate_fwd_kernel.py`:90-148 | 3/1 | 1 sc f32 –; 1 c2 elt dyn; 1 c1 elt st | 1 c2 f32 dyn | none | ew | def · nw4 · (⌈tokens/BT⌉,heads) | BT×BD | Y |
| 60 | `_merge_bnsd_score_topk_candidates_guarded_kernel` · `test__merge_bnsd_score_topk_candidates_guarded_kernel.py`:206-261 (+h 97-175; identical copy in `…_impl.py` 200-255) | 4/1 | 1 sc i32 –; h1 sc i32 –; h1 r1 f32 st; h1 r1 i32 st | h1 sc i32 – | lcd·s | topk | simt · nw{1..64}·sb{1..64} (product ≤64) · (B,QH) | C·topk candidates | N |
| 61 | `_merge_topk_append_local_kernel` · `test__merge_topk_append_local_kernel.py`:264-332 (+h; identical copy in `…_impl.py` 261-329) | 4/2 | as row 60 | h2 sc i32 – | lcd·s | topk | simt + `simd_simt_template` · (B,QH) | as row 60 | N |
| 62 | `_native_sanitize_topk_kernel` · `test__native_sanitize_topk_kernel.py`:97-121 | 2/2 | 1 sc i32 –; 1 c1 i32 – | 1 c1 i32 –; 1 sc i32 – | none | ew | def · nw1 · (KVH,B) | 16-wide int32 | Y |
| 63 | `_prefill_topk_from_score_kernel` · `test__prefill_topk_from_score_kernel.py`:126-210 | 3/2 | 1 c1 i32 dyn; 1 c2 f32 dyn; 1 c2 i32 dyn | 2 r1 i32 dyn | lcd·s | topk | def · nw4 · (⌈Q/BSQ⌉,KVH) | scores BSQ×BSK | Y |
| 64 | `_pooled_blocked_launcher` · `test__pooled_blocked.py`:225-273 (+h 104-218) | 13/1 | 5 sc i32 –; h4 c2 f32 dyn; h4 g2 f32 dyn | 1 c1 f32 – | gs·d | red | simt · nw{1,2}·sb{1,4,8} · (P) | as row 22 | Y* |
| 65 | `_sparse_mla_fused_kernel` [new] · `test__sparse_mla_fused_kernel.py`:196-305 | 6/1 | 2 c2 bf16 st; 1 sc i32 –; 1 c1 i32 st; 2 g2 bf16 dyn | 1 c2 bf16 st | lcd·s | dot | simd · nw{2,4,8} · (seq,⌈H/16⌉) | q 16×512 + 16×64; kv BK×512 + BK×64 | Y* |
| 66 | `_sparse_mla_fwd_split_dim_kernel` [new] · `test__sparse_mla_fwd_split_dim_kernel.py`:172-254 | 5/1 | 2 c2 bf16 –; 1 c1 i32 dyn; 2 g2 bf16 dyn | 1 c2 elt – | lcd·d | dot | simd · nw{1,2,4} · (seq) | q H×512 + H×64; kv BN×512 + BN×64 | Y* |
| 67 | `_sparse_mla_reduce_kernel` · `test__sparse_mla_split_k_kernel.py`:393-450 (≡ `test__sparse_mla_decode_split_kernel.py` 415-472) | 2/1 | 1 r1 f32 st; 1 c2 bf16 st | 1 c1 bf16 st | none | red | def · nw{1,2,4,8} · (seq,H,chunks) | S_pow2×64 acc; 64 out | Y |
| 68 | `_swiglu_quant_kernel` [MX e4m3+e8m0] · `test__swiglu_quant_kernel.py`:95-191 | 3/3 | 1 sc i32 –; 1 c1 i32 st; 1 c1 elt st | 1 c1 fp8 st; 1 c1 u8 st; 1 c1 elt st | ind·d | quant | def (multibuffer) · nw4 · (cores) | row of INPUT_BLOCK; QUANT_BLOCK out | Y |
| 69 | `_swiglu_quant_kernel` [per-row int8] · `test__swiglu_quant_kernel2.py`:112-195 | 3/3 | as row 68 | 1 sc f32 –; 1 c1 i8 st; 1 c1 elt st | ind·d | quant | def (multibuffer) · nw{1,2,4,8} · (cores) | as row 68 | Y |
| 70 | `add_rmsnorm_bias_kernel` · `test_add_rmsnorm_bias_kernel.py`:204-274 | 6/3 | 4 c1 elt st; 2 c1 f32 st | 2 c1 elt st; 1 c1 i8 st | gs·d | red+quant | def · nw{1,2,4,8} · (min(B,cores)) | BLOCK_SIZE-wide rows | Y |
| 71 | `causal_conv1d_states_fwd_kernel` · `test_causal_conv1d_states_fwd_kernel.py`:116-178 | 4/1 | 2 sc i64 –; 1 c2 elt dyn; 1 c2T elt st | 1 c2 elt dyn | none | copy | def · nw{2,4} · (ND·N) | BW×BD | Y |
| 72 | `causal_conv1d_states_fwd_kernel_npu` · same file 219-273 | 4/1 | as row 71 | 1 c2 elt dyn | none | copy | mix (simd nw32 + simt) · (ND,batch chunks) | BW×BD | Y |
| 73 | `causal_conv1d_update_kernel` · `test_causal_conv1d_update_kernel.py`:126-195 | 5/2 | 3 c1 elt st; 2 c2 elt st | 1 c1 elt st; 1 c2 elt st | none | red | def · nw{4,8,16,32} · (ND·N) | BD; BD×BW | Y |
| 74 | `causal_conv1d_update_kernel_npu` · same file 329-376 | 4/2 | 2 c1 elt st; 2 r1 elt st | 1 r1 elt st; 1 c1 elt st | lcd·s | red | simt · nw·sb ∈ {32,64} · (ND,batch chunks) | BD lanes, stride W | N |
| 75 | `_silu_kernel` · same file 401-407 | 1/1 | 1 c1 f32 dyn | 1 c1 elt dyn | none | ew | def · nw? · (⌈n/2048⌉) | 2048 | Y |
| 76 | `_add_kernel` · same file 411-417 | 2/1 | 2 c1 f32 dyn | 1 c1 elt dyn | none | ew | def · nw? · (⌈n/2048⌉) | 2048 | Y |
| 77 | `chunk_gated_delta_rule_fwd_kkt_solve_kernel` · `test_chunk_gated_delta_rule_fwd_kkt_solve_kernel.py`:98-388 | 16/10 | 2 sc i32 –; 2 si i64 –; 8 r1 elt dyn; 4 c2 elt dyn | 10 c2 f32 dyn | lcd·s, lcd·d | dot | def · nw{1,2,4} · (NT,B·HV) | BC×BK; 16 16×16-equivalent outputs | Y |
| 78 | `fused_beta_sigmoid_bwd_kernel` · `test_fused_beta_sigmoid_bwd_kernel.py`:68-83 | 2/1 | 2 c1 elt dyn | 1 c1 elt dyn | none | ew | def · nw{4,8,16} · (⌈n/BS⌉) | BLOCK_SIZE (1k–4k) | Y |
| 79 | `fused_beta_sigmoid_fwd_kernel` · `test_fused_beta_sigmoid_fwd_kernel.py`:66-78 | 1/1 | 1 c1 elt dyn | 1 c1 f32 dyn | none | ew | def · nw{4,8,16} · (⌈n/BS⌉) | BLOCK_SIZE | Y |
| 80 | `fused_recurrent_delta_rule_bwd_kernel` · `test_fused_recurrent_delta_rule_bwd_kernel.py`:88-234 | 17/7 | 2 sc i64 –; 2 c2 f32 st; 11 c1 elt st; 2 sc elt – | 5 c1 elt st; 1 sc elt –; 1 c2 f32 st | lcd·d ×2 | recur | def · nw1 (BV {32,64,128}) · (NV·NK·B·H) | BK/BV lanes per step; state BK×BV | Y |
| 81 | `l2norm_fwd_kernel_row` · `test_fused_recurrent_delta_rule_fwd_kernel.py`:69-81 | 1/2 | 1 c1 elt dyn | 1 c1 f32 dyn; 1 sc f32 – | none | red | def · nw{2,4,8} · (T) | BD | Y |
| 82 | `fused_recurrent_delta_rule_fwd_kernel` · same file 140-220 | 8/3 | 2 sc i64 –; 1 c2T f32 st; 4 c1 elt st; 1 sc elt – | 2 c1 elt st; 1 c2T f32 st | lcd·d | recur | mix · nw{1,2,4} · (NV·NK·N·H) | BK/BV lanes per step | Y |
| 83 | `fused_recurrent_gated_delta_rule_fwd_kernel` · `test_fused_recurrent_gated_delta_rule_fwd_kernel.py`:119-270 | 13/2 | 2 sc i64 –; 1 c2 f32 st; 6 c1 elt st; 4 sc f32 – | 1 c1 elt st; 1 c2 f32 st | lcd·d | recur | mix · nw{1,2,4} · (NV·N·HV) | BK/BV lanes per step | Y |
| 84 | `fused_rope_qk_mqa_kernel_opt` · `test_fused_rope_qk_mqa_kernel_opt.py`:105-208 (pinned C 138-242) | 8/6 | 2 c1 f32 –; 4 R2 elt –; 2 c2 elt – | 4 R2 elt –; 2 c2 elt – | none | ew | def · nw{1,2,4,8} · (T) | (H × D_ROPE/2) tiles | P |
| 85 | `fused_sigmoid_gating_delta_rule_update_npu_kernel` · `test_fused_sigmoid_gating_delta_rule_update_npu_kernel.py`:129-269 | 12/2 | 4 sc i64 –; 3 c1 elt st; 4 sc f32 –; 1 c2 f32 st | 1 c2 f32 st; 1 c1 elt st | ind·s, ind·d | recur | def (multibuffer off) · nw{1,2,4} · (NV,N,HV/BHV) | BK/BV lanes; h BV×BK | Y* |
| 86 | `gdn_gate_bwd_kernel` · `test_gdn_gate_bwd_kernel.py`:133-174 | 4/3 | 2 sc f32 –; 2 r1 elt dyn | 1 r1 elt dyn; 2 sc f32 – | none | red | mix · nw{1,2,4,8} · (NT,H) | 32 lanes, stride H | N |
| 87 | `gdn_gate_chunk_cumsum_scalar_kernel` · `test_gdn_gate_chunk_cumsum_scalar_kernel.py`:139-182 | 7/1 | 4 sc i64 –; 2 sc f32 –; 1 r1 elt dyn | 1 r1 elt dyn | none | scan | mix · nw{1,2,4,8} · (NT,B·H) | 32 lanes, stride H | N |
| 88 | `layer_norm_gated_fwd_kernel_row` · `test_layer_norm_gated_fwd_kernel_row.py`:467-530 | 5/4 | 5 c1 elt st | 2 c1 elt st; 2 sc f32 – | none | red | def · nw{2,4,8,16} · (T) | BD per row | Y |
| 89 | `layer_norm_gated_bwd_kernel_row` · same file 547-659 | 8/6 | 6 c1 elt st; 2 sc f32 – | 4 c1 elt st; 2 c1 f32 st | lcd·d | red | def · nw{2,4,8,16} · (⌈T/BS⌉) | BD per row | Y |
| 90 | `layer_norm_gated_fwd_kernel_npu` · same file 785-853 | 5/4 | 2 c1 elt st; 3 c2 elt dyn | 2 c2 elt dyn; 2 c1 f32 dyn | gs·d | red | def (nw32 + multibuffer_mode) · (NS) | BT×BD tiles | Y |
| 91 | `layer_norm_gated_bwd_kernel_npu` · same file 858-956 | 8/7 | 2 c1 elt st; 4 c2 elt dyn; 2 c1 f32 dyn | 5 c2 elt dyn; 2 c1 f32 st | gs·d | red | def (nw32 + multibuffer_mode) · (NS) | BT×BD tiles | Y |
| 92 | `merge_16x16_to_32x32_inverse_kernel_v2` · `test_merge_16x16_to_32x32_inverse_kernel.py`:108-160 | 7/3 | 2 sc i32 –; 2 si i64 –; 3 c2 f32 dyn | 3 c2 f32 dyn | none | dot | def · nw4 · (NT,B·H) | 16×16 ×3 | Y |
| 93 | `pre_process_bwd_kernel_merged` · `test_pre_process_bwd_kernel_merged.py`:100-356 | 27/5 | 2 sc i64 –; 2 sc f32 –; 8 c2 elt dyn; 8 c2T elt dyn; 2 r1 f32 dyn; 5 c1 f32 st | 5 c2 elt st | lcd·d | dot | def · nw{2,4,8} · (⌈V/BS⌉+⌈K/BS⌉,HV) | as row 43 | Y |
| 94 | `solve_tril_16x16_kernel` · `test_solve_tril_16x16_kernel.py`:135-188 | 6/1 | 2 sc i32 –; 2 si i64 –; 1 c2 f32 dyn; 1 c1 elt – | 1 c2 f32 dyn | lcd·d | ew | def · nw{1,2,4,8} · (NT,B·H) | 16×16 + 16 per row | Y |
| 95 | `solve_tril_16x16_kernel_npu` · same file 225-269 | 6/1 | as row 94 | 1 c2 f32 dyn | lcd·d | ew | simt · nw{1..32}·sb (product ≤64) · (NT,B·H) | as row 94 | Y |

Row 94 also has a constexpr TMA-descriptor path (`desc.load` / `desc.store`, lines 173 and 188) that is not a `tl.load` and is not counted.

## 4. Tallies (95 rows, 793 load + 273 store = 1066 sites)

**(a) Load sites per kernel.** 1:5, 2:7, 3:5, 4:8, 5:8, 6:13, 7:9, 8:9, 9:4, 10:5, 11:5, 12:3, 13:2, 15:1, 16:1, 17:2, 19:2, 26:1, 27:2, 28:1, 29:1, 31:1. Median 7, mode 6. Of the 793 loads, 106 are helper-inlined.

**(b) Store sites per kernel.** 1:34, 2:22, 3:15, 4:6, 5:5, 6:4, 7:3, 9:4, 10:2. Median 2, mode 1; 56 of 95 kernels store to 1 or 2 sites.

**(c) Joint (n_load, n_store).** 50 distinct combinations. Those with count ≥2:
- (6,1)×7, (2,1)×5, (7,1)×4, (7,3)×4, (4,1)×4
- (10,1)×3, (5,4)×3, (9,2)×3, (8,1)×3, (4,2)×3, (1,1)×3
- (5,2), (19,2), (6,3), (10,3), (11,4), (11,5), (12,2), (5,1), (2,2), (1,2), (3,1), (8,3), (3,3), (8,6), each ×2
- 25 singletons

**(d) Dtype × sites.**

| dtype | all 1066 | loads 793 | stores 273 |
|---|---|---|---|
| `elt` (unknown statically) | 334 (31%) | 237 | 97 |
| f32 | 260 (24%) | 156 | 104 |
| i32 | 185 (17%) | 163 | 22 |
| bf16 | 151 (14%) | 106 | 45 |
| u8 | 74 (7%) | 73 | 1 |
| i64 | 58 (5%) | 57 | 1 |
| fp8 | 2 | 1 | 1 |
| i8 | 2 | 0 | 2 |

The autotune cache shows what `elt` resolves to in the recorded NPU runs:
- float16 for the decode_bnsd and prefill_bnsd kernels;
- bfloat16 for the dsv4, paged, sparse-MLA, sparse-GQA and merge kernels;
- float32 for pool, cache_update, glm5 and pooled_blocked.

**(e) Access kind.**

Per site:
- Contiguous 834 (78%): c2 355, c1 246, sc 207, c2T 26.
- Page-indirect dense rows (g2/g2T) 106, all loads.
- Strided 89: r1 69, R2 20.
- Indirect or scatter 37: si 26, g1 6, xs 4, x1 1.
- 940 of 1066 sites (88%) have unit stride on the innermost dimension.
- 57 kernels have at least one 2-D tile store and 65 have at least one 2-D tile load.

Per kernel, two readings:

| class | strict (page-indirect rows counted as indirect) | relaxed (page-indirect rows counted as contiguous) |
|---|---|---|
| contiguous | 38 | 57 |
| strided | 5 | 5 |
| indirect | 1 | 1 |
| mixed | 51 | 32 |

The 51 strict-mixed kernels break down as: contiguous + page-indirect 19, contiguous + page-indirect + strided 10, contiguous + strided 9, contiguous + indirect 8, page-indirect + contiguous + indirect 2, contiguous + indirect + strided 2, all four 1.

**(f) Mask.**

| | all 1066 | loads 793 | stores 273 |
|---|---|---|---|
| none | 292 (27%) | 243 | 49 |
| static | 223 (21%) | 144 | 79 |
| dynamic | 551 (52%) | 406 | 145 |

- Per kernel: dynamic 71, static 19, none 5.
- Contiguous vector sites only (c1/c2/c2T, 627 sites): none 44 (7%), static 209 (33%), dynamic 374 (60%).
- Page-indirect tile sites (106): none 8, static 4, dynamic 94.
- "Static" means derivable from constexpr in the source; whether the compiler folds it was not checked.

**(g) Loop structure.** none 22, loop-carried 52, independent iterations 11, grid-stride 10. The sparse-MLA loops have static trip counts because `topk` is constexpr.

**(h) Compute kind** (primary label). dot 40, reduction 28, elementwise 10, copy 4, quant 2, top-k 4, scan 2, recurrence 4, other 1.

**(i) Compile mode and num_warps.**
- **No compile mode stated:** 70 rows, which is all 44 root-file rows plus 26 autotune-directory rows.
- **Stated in source:**
  - `simd` only: 8 rows (dsv4 new ×4, sparse_mla fused and split-dim new, sparse_mla_decode_split, sparse_attn_v4_paged_prefill).
  - `simt_only` only: 12 rows (fia, cache_update, merge_topk_attn_out, store_kv, chain_accept, merge candidates guarded, merge topk append-local, pool, pooled_blocked_launcher, conv1d update npu, solve_tril npu, merge_bnsd_attn_out).
  - default + `simt_only` in the same autotune set: 4 rows (the two recurrent forward kernels, gdn bwd, gdn cumsum).
  - nw32 + `simt_only`: 1 row (conv1d states npu).
- **num_warps:** an autotune set in 65 rows, a fixed value in 24, unstated in 6 (rows 1, 13, 22, 25, 75, 76).
- **Tuned winners on NPU** (autotune cache, pinned commit, 620 entries):
  - The default mode won 522 entries and `simt_only` 98.
  - `simt_only` won in 10 kernels: chain_accept, merge candidates guarded, merge topk append-local, pool, conv1d states npu, conv1d update npu, rope, gdn bwd, gdn cumsum, solve_tril npu.
  - Four more kernels pass `simt_only` as a fixed launch kwarg (fia, cache_update, merge_topk_attn_out, store_kv).
  - `simt_only` never won for either recurrent forward kernel.

## 5. Most common joint patterns (n_load, n_store, loop, compute, mask)

80 distinct patterns across 95 rows; only 13 occur more than once:

| pattern | count | kernels |
|---|---|---|
| 6, 1, loop-carried, dot, dynamic | 4 | paged_decode_fused [6L], paged_mla_fwd, sparse_gqa_prefill, sparse_mla_fused [new] |
| 10, 1, loop-carried, dot, dynamic | 2 | chunk_gla_fwd_o, sparse_attn_v4_paged_prefill |
| 7, 1, loop-carried, dot, dynamic | 2 | paged_decode_fused [7L], chunk_scaled_dot_kkt_fwd_trans |
| 8, 1, loop-carried, dot, dynamic | 2 | sparse_gqa_chunk_prefill, chunk_fwd_kernel_o |
| 11, 4, loop-carried, dot, dynamic | 2 | sparse_mla_decode_fused, sparse_mla_fused [old] |
| 11, 5, loop-carried, dot, dynamic | 2 | sparse_mla_decode_split, sparse_mla_split_k |
| 9, 2, independent, dot, dynamic | 2 | prefill_bnsd_score, recompute_w_u_npu |
| 7, 3, none, dot, dynamic | 2 | merge_16x16 inverse ×2 |
| 3, 3, independent, quant, static | 2 | swiglu_quant ×2 |
| 4, 1, none, copy, dynamic | 2 | conv1d states ×2 |
| 6, 1, loop-carried, ew, dynamic | 2 | solve_tril ×2 |
| 1, 1, none, ew, dynamic | 2 | `_silu_kernel`, beta_sigmoid_fwd |
| 2, 1, none, ew, dynamic | 2 | `_add_kernel`, beta_sigmoid_bwd |

Coarser cuts:
- **Loop, compute, mask:** loop-carried + dot + dynamic 34; grid-stride + reduction + dynamic 7; none + elementwise + dynamic 6.
- **Dominance, loop, compute, mask:** contiguous-tile + page-indirect, loop-carried, dot, dynamic 22; contiguous, loop-carried, dot, dynamic 8; contiguous, none, elementwise, dynamic 6.

## 6. Contiguous-dominated versus indirect/strided-dominated

**Contiguous-dominated: 80 of 95.**

- **Fully contiguous (49):**
  - combine ×3, merge_fwd_bwd, merge_16x16 ×2;
  - chunk_gla, chunk_fwd_o, chunk_gated ×2, chunk_kkt, chunk_kkt_solve;
  - pre_process fwd and bwd, recompute ×2;
  - layer_norm ×4, l2norm ×2, rmsnorm, kda_gate;
  - swiglu ×2, silu, add, beta_sigmoid ×2;
  - recurrent ×3, sigmoid_gating update;
  - conv1d states ×2, conv1d update, solve_tril ×2;
  - argmax, mix_fused, merge_attn_out ×2, sanitize, append_local, prefill_topk, paged_reduce ×2, sparse_mla_reduce.
- **Contiguous plus page-indirect dense rows (31):**
  - All sparse-MLA, sparse-GQA, paged-decode, paged-MLA, decode_bnsd, prefill_bnsd, gqa_share and sparse_attn_v4 kernels.
  - dsv4 [new] ×4.
  - pool, pooled_blocked ×2, cache_update, store_kv, chain block-sum and sample.
- **Most directly relevant to a contiguous timing model** (pure c1/c2, no indirection, no striding):
  - `_combine_splitk_kernel_8_optimized`, R `test__fused_gather_attn_dsv4_splitk_kernel.py`: loads at lines 858-865, 911, 972-979; store at 991.
  - `_combine_splitk_kernel`, same file: loads at 657-688, 717, 776-787; stores at 794 and 800.
  - `merge_fwd_bwd_kernel`, R `test_merge_fwd_bwd_kernel.py`: loads at 66-81, 93-95, 133-135; stores at 111 and 148.
  - `layer_norm_gated_fwd_kernel_npu`, C `test_layer_norm_gated_fwd_kernel_row.py`: loads at 814-847; stores at 829-853.
  - `layer_norm_gated_bwd_kernel_npu`, same file: loads at 892-948; stores at 923-956.
  - `add_rmsnorm_bias_kernel`, C `test_add_rmsnorm_bias_kernel.py`: loads at 224-257; stores at 232, 266, 272.
  - `_swiglu_quant_kernel`, C `test__swiglu_quant_kernel.py`: loads at 118, 122, 138; stores at 182, 187, 191.
  - `chunk_gated_delta_rule_fwd_kernel_h_blockdim64_npu_kernel`, R: loads at 76-187; stores at 118-223.
  - `pre_process_fwd_kernel_merged`, R: loads at 114-298; stores at 261-314.

**Not contiguous-dominated: 15.**

- **Mixed (7):**
  - dsv4 [old] ×4: strided scale bytes, byte-interleaved rope and per-64-column fp8 tiles. The [new] versions fix this with one 512-wide load, a 32-byte scale window and a bf16 rope view.
  - `_tiled_sparse_decode_kernel`: replicated scale lanes.
  - `_glm5_next_lightning_indexer_score_kernel`.
  - `fused_rope_qk_mqa_kernel_opt`: stride 2 when not neox-style, contiguous when neox-style.
- **Strided (6):** the merge candidates and merge top-k kernels (strided candidate pool), conv1d update npu, gdn bwd, gdn cumsum.
- **Indirect (2):** `_fia_prep_kernel` and `_chain_rejection_accept_kernel`, which are scalar gathers and scatters only.

## 7. Caveats

- Per-site line numbers are given per kernel range, not listed individually; the table groups identical sites.
- "Static" mask is a source-level judgement.
- Contiguity of pointer-tensor sites assumes unit inner stride, which holds for the Q4 launches (launchers call `.contiguous()` or assert it) but is not enforced by the kernel signatures.
- The dsv4, sparse_mla_fused, sparse_mla_fwd_split_dim and rope autotune results in the cache belong to the pinned commit, not to the git-HEAD bodies.
