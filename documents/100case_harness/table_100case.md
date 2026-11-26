| # | 用例 | route | 实测us | 改前预测 | 改后预测 | 改前误差 | 改后误差 | 改后是否PASS |
|---:|---|---|---:|---:|---:|---:|---:|---|
| 1 | muls_add_n2097152 | all_simd+F1 | 6.625 | 6.735 | 6.838 | +1.7% | +3.2% | PASS |
| 2 | muls_add_n1048576 | all_simd+F1 | 4.746 | 4.734 | 4.787 | -0.3% | +0.9% | PASS |
| 3 | memory_stream_l4_n2097152 | all_simd+F1 | 10.032 | 10.371 | 10.017 | +3.4% | -0.2% | PASS |
| 4 | memory_stream_l2_n1048576 | all_simd+F1 | 4.645 | 4.729 | 4.782 | +1.8% | +2.9% | PASS |
| 5 | cumsum_i32_w256 | all_simt_only+F2 | 14.856 | 15.144 | 16.298 | +1.9% | +9.7% | PASS |
| 6 | cumsum_i32_w128_reverse | all_simt_only+F2 → all_simd+F1 ⚠ | 16.628 | 16.756 | 18.921 | +0.8% | +13.8% | FAIL |
| 7 | gather_dot_f16_k16 | all_simt_only+F1 | 12.186 | 8.455 | 8.491 | -30.6% | -30.3% | FAIL |
| 8 | gather_dot_f16_k16_p112 | all_simt_only+F1 | 6.061 | 5.774 | 5.812 | -4.7% | -4.1% | PASS |
| 9 | masked_copy_r16_l64_v64_s64_k8 | all_simd+F1 | 3.095 | 3.116 | 2.989 | +0.7% | -3.4% | PASS |
| 10 | masked_copy_r64_l128_v128_s256_k12 | all_simd+F1 | 7.480 | 7.669 | 7.669 | +2.5% | +2.5% | PASS |
| 11 | grid_stride_gather_p224 | all_simt_only+F1 | 3.836 | 4.626 | 4.670 | +20.6% | +21.7% | FAIL |
| 12 | grid_stride_dot_p224 | all_simd+F1 | 5.027 | 5.530 | 5.360 | +10.0% | +6.6% | PASS |
| 13 | grid_stride_dot_p56 | all_simt_only+F1 | 3.976 | 3.990 | 3.968 | +0.4% | -0.2% | PASS |
| 14 | grid_stride_dot_p112 | all_simt_only+F1 | 4.720 | 4.941 | 4.873 | +4.7% | +3.2% | PASS |
| 15 | grid_stride_dot_p336 | all_simd+F1 | 6.035 | 5.963 | 5.728 | -1.2% | -5.1% | PASS |
| 16 | grid_stride_dot_p448 | all_simd+F1 | 6.000 | 6.397 | 6.097 | +6.6% | +1.6% | PASS |
| 17 | pytest_indirect_load_add_b8 | all_simt_only+F1 | 1.201 | 1.215 | 1.215 | +1.2% | +1.2% | PASS |
| 18 | pytest_indirect_index_div_b8 | all_simt_only+F1 | 1.244 | 1.263 | 1.376 | +1.5% | +10.6% | FAIL |
| 19 | pytest_indirect_index_and_b8 | all_simt_only+F1 | 1.169 | 1.231 | 1.262 | +5.3% | +8.0% | PASS |
| 20 | pytest_indirect_index_maxmin_b8 | all_simt_only+F1 | 1.166 | 1.231 | 1.263 | +5.6% | +8.3% | PASS |
| 21 | pytest_indirect_load_2d_min_m4_n16_k8 | all_simt_only+F1 | 1.174 | 1.255 | 1.255 | +6.9% | +6.9% | PASS |
| 22 | pytest_indirect_load_2d_grid_m4_n16_k8 | all_simt_only+F1 | 1.720 | 1.573 | 1.573 | -8.5% | -8.5% | PASS |
| 23 | pytest_index_select_n64_d32_m8 | all_simd+F1 | 1.136 | 1.084 | 1.037 | -4.6% | -8.7% | PASS |
| 24 | pytest_index_put_n64_d32_m8 | all_simt_only+F1 → mixed_simd_simt+F1 ⚠ | 1.166 | 1.264 | 1.220 | +8.4% | +4.6% | PASS |
| 25 | pytest_indirect_store_b8 | all_simt_only+F1 | 1.090 | 1.162 | 1.162 | +6.6% | +6.6% | PASS |
| 26 | pytest_gather_dot_f16_k16_p56 | all_simt_only+F1 | 4.619 | 4.433 | 4.473 | -4.0% | -3.2% | PASS |
| 27 | pytest_vector_add_n98432 | all_simd+F1 | 2.141 | 2.864 | 2.680 | +33.8% | +25.2% | FAIL |
| 28 | pytest_permute_x64_y32 | all_simd+F1 | 2.327 | 2.333 | 2.278 | +0.2% | -2.1% | PASS |
| 29 | pytest_sigmoid_f32_2x4096x8 | all_simd+F1 | 4.900 | 4.633 | 4.721 | -5.5% | -3.7% | PASS |
| 30 | pytest_rms_norm_f16_m128_n128 | all_simd+F1 | 6.152 | 6.611 | 6.611 | +7.5% | +7.5% | PASS |
| 31 | pytest_layer_norm_f16_m128_n128 | all_simt_only+F1 | 3.679 | 3.461 | 4.475 | -5.9% | +21.6% | FAIL |
| 32 | pytest_insert_slice_n1024_s32 | all_simd+F1 | 1.117 | 1.078 | 0.945 | -3.5% | -15.4% | FAIL |
| 33 | pytest_atomic_add_f32_32x32_c2 | all_simd+F1 | - | 1.849 | 1.800 | - | - | - |
| 34 | pytest_exp_f32_2x4096x8 | all_simd+F1 | 4.347 | 4.596 | 4.717 | +5.7% | +8.5% | PASS |
| 35 | pytest_log_f32_n781 | all_simd+F1 | 1.002 | 1.057 | 1.007 | +5.5% | +0.5% | PASS |
| 36 | pytest_relu_f32_2x4096x8 | all_simd+F1 | 4.377 | 4.628 | 4.716 | +5.7% | +7.8% | PASS |
| 37 | pytest_where_f32_2x1024x8 | all_simd+F1 | 1.947 | 1.959 | 1.982 | +0.6% | +1.8% | PASS |
| 38 | pytest_broadcast_bf16_2x4x8 | all_simd+F1 | 0.988 | 0.956 | 0.917 | -3.2% | -7.2% | PASS |
| 39 | pytest_max_dim1_f32_m64_n8 | all_simd+F1 | 1.246 | 1.397 | 1.389 | +12.1% | +11.5% | FAIL |
| 40 | pytest_mean_dim1_f32_m57_n3 | all_simd+F1 | 1.163 | 1.166 | 1.158 | +0.3% | -0.4% | PASS |
| 41 | pytest_mul_reduce_f16_16x1x1x1x1 | all_simd+F1 | 0.987 | 1.067 | 0.981 | +8.1% | -0.6% | PASS |
| 42 | pytest_cumprod_f32_n1024 | all_simt_only+F1 | 1.778 | 1.820 | 1.542 | +2.4% | -13.3% | FAIL |
| 43 | pytest_cummax_f32_16x32_dim1 | all_simt_only+F1 | 1.272 | 1.214 | 1.155 | -4.5% | -9.2% | PASS |
| 44 | pytest_atomic_max_i32_32x32_c2 | all_simd+F1 | 1.325 | 1.446 | 1.406 | +9.1% | +6.1% | PASS |
| 45 | atomic_continuous_i32_p1_b256 | all_simd+F1 | 1.049 | 1.009 | 0.969 | -3.8% | -7.6% | PASS |
| 46 | atomic_continuous_i32_p56_b256 | all_simd+F1 | 1.940 | 2.306 | 2.266 | +18.8% | +16.8% | FAIL |
| 47 | atomic_discrete_i32_p1_b256 | all_simt_only+F1 | 1.572 | 1.527 | 1.634 | -2.8% | +3.9% | PASS |
| 48 | atomic_discrete_i32_p56_b256 | all_simt_only+F1 | 2.438 | 2.824 | 2.930 | +15.8% | +20.2% | FAIL |
| 49 | rowred_r16_c128_k16 | all_simt_only+F1 | 28.477 | 15.880 | 13.322 | -44.2% | -53.2% | FAIL |
| 50 | rowred_r64_c256_k22 | all_simd+F1 | 97.115 | 92.769 | 92.769 | -4.5% | -4.5% | PASS |
| 51 | softmax_power2 | all_simd+F1 | 66.101 | 65.200 | 65.200 | -1.4% | -1.4% | PASS |
| 52 | softmax_original | all_simd+F1 | 32.494 | 31.261 | 32.710 | -3.8% | +0.7% | PASS |
| 53 | fze_default | all_simt_only+F2 | 2825.220 | 2840.585 | 2844.102 | +0.5% | +0.7% | PASS |
| 54 | solve_tril_b1_t1024_h32_bt64 | mixed_simd_simt+F4 | 185.085 | 178.894 | 206.228 | -3.3% | +11.4% | FAIL |
| 55 | solve_tril_b1_t1024_h64_bt64 | mixed_simd_simt+F4 | 325.322 | 324.141 | 385.644 | -0.4% | +18.5% | FAIL |
| 56 | solve_tril_b8_t1024_h32_bt64 | mixed_simd_simt+F4 → all_simt_only+F2 ⚠ | 1506.969 | 1424.071 | 1561.783 | -5.5% | +3.6% | PASS |
| 57 | solve_tril_b16_t1024_h64_bt64 | mixed_simd_simt+F4 → all_simt_only+F2 ⚠ | 5943.006 | 5885.014 | 6121.057 | -1.0% | +3.0% | PASS |
| 58 | solve_tril_b1_t8192_h64_bt64 | mixed_simd_simt+F4 → all_simt_only+F2 ⚠ | 2980.632 | 2899.816 | 3082.538 | -2.7% | +3.4% | PASS |
| 59 | solve_tril_b8_t8192_h32_bt64 | mixed_simd_simt+F4 → all_simt_only+F2 ⚠ | 11848.565 | 11840.531 | 12351.064 | -0.1% | +4.2% | PASS |
| 60 | solve_tril_b16_t8192_h64_bt64 | mixed_simd_simt+F4 → all_simt_only+F2 ⚠ | 47645.837 | 47550.853 | 48743.580 | -0.2% | +2.3% | PASS |
| 61 | solve_tril_b4_t131072_h32_bt64 | mixed_simd_simt+F4 → all_simt_only+F2 ⚠ | 95234.816 | 95172.210 | 98665.318 | -0.1% | +3.6% | PASS |
| 62 | masked_reduction_r32_l150_v256_s150_k12 | all_simd+F1 | 47.341 | 43.913 | 43.913 | -7.2% | -7.2% | PASS |
| 63 | masked_reduction_r64_l150_v256_s150_k22 | all_simd+F1 | 98.008 | 92.947 | 92.947 | -5.2% | -5.2% | PASS |
| 64 | masked_softmax_r32_l150_v256_s150_k12 | all_simd+F1 | 78.009 | 16.995 | 16.995 | -78.2% | -78.2% | FAIL |
| 65 | masked_softmax_r80_l150_v150_s150_k18 | all_simd+F1 | 32.261 | 31.260 | 32.709 | -3.1% | +1.4% | PASS |
| 66 | pytest_fbgemm_rowwise_quant_t256_d1024_e8_v512 | all_simt_only+F4 → all_simt_only+F2 ⚠ | 8.659 | 8.259 | 10.031 | -4.6% | +15.8% | FAIL |
| 67 | pytest_sum_low_f32_64x8192 | all_simd+F1 | 46.671 | 46.435 | 46.427 | -0.5% | -0.5% | PASS |
| 68 | pytest_sum_high_f32_64x8192 | all_simd+F1 | 4.500 | 3.961 | 3.961 | -12.0% | -12.0% | FAIL |
| 69 | histogram_i32_r8192_b256_uniform | mixed_simd_simt+F1 | - | 73.133 | 66.128 | - | - | - |
| 70 | histogram_i32_r8192_b256_single | mixed_simd_simt+F1 | - | 73.133 | 66.128 | - | - | - |
| 71 | histogram_i32_r8192_b256_radix | mixed_simd_simt+F1 | - | 73.133 | 66.128 | - | - | - |
| 72 | pytest_discrete_mask_4way_f16_8x8 | all_simt_only+F1 → all_simd+F1 ⚠ | 1.000 | 1.029 | 0.939 | +2.9% | -6.1% | PASS |
| 73 | pytest_reduce_sum_epilogue_f32_8x8x512 | all_simd+F1 | 2.772 | 2.380 | 2.748 | -14.1% | -0.9% | PASS |
| 74 | pytest_max_dim0_f32_64x8 | all_simd+F1 | 1.251 | 1.371 | 1.363 | +9.6% | +9.0% | PASS |
| 75 | pytest_argmax_f32_37x125_dim1 | all_simt_only+F1 | 22.148 | 22.483 | 20.958 | +1.5% | -5.4% | PASS |
| 76 | pytest_gather_after_reduce_f32_16x1024 | all_simd+F1 | 4.608 | 4.745 | 4.715 | +3.0% | +2.3% | PASS |
| 77 | pytest_view_f32_2x256x16 | all_simd+F1 | 1.283 | 1.304 | 1.323 | +1.7% | +3.1% | PASS |
| 78 | pytest_permute_reshape_fused_f32 | all_simd+F1 | 6.471 | 6.431 | 6.143 | -0.6% | -5.1% | PASS |
| 79 | pytest_nearest_resize_i32_1x4x64x64 | all_simt_only+F1 | 2.460 | 2.346 | 2.928 | -4.6% | +19.0% | FAIL |
| 80 | pytest_sort_f32_256x16 | all_simd+F1 | 51.767 | 51.612 | 51.550 | -0.3% | -0.4% | PASS |
| 81 | pytest_topk_f32_16x64_k4 | all_simt_only+F1 | 1.605 | 1.588 | 1.588 | -1.1% | -1.1% | PASS |
| 82 | pytest_multi_input_scan_f32_2x5x10 | all_simt_only+F1 | 1.694 | 1.571 | 1.571 | -7.3% | -7.3% | PASS |
| 83 | pytest_cummin_f32_3x5x7_dim1 | all_simd+F1 | 26.797 | 1.160 | 1.160 | -95.7% | -95.7% | FAIL |
| 84 | pytest_histogram_i32_2048_bins2 | mixed_simd_simt+F1 | - | 3.028 | 2.987 | - | - | - |
| 85 | pytest_scalar_reduce_store_f32_n16 | all_simd+F1 | 1.498 | 1.559 | 1.526 | +4.1% | +1.9% | PASS |
| 86 | pytest_conditional_load_f32_n32 | all_simt_only+F1 | 1.106 | 1.117 | 1.151 | +1.0% | +4.1% | PASS |
| 87 | pytest_dot_bf16_16x32x16 | all_simd+F1 | 1.244 | 1.246 | 1.159 | +0.1% | -6.9% | PASS |
| 88 | pytest_fused_softmax_f32_128x257 | all_simd+F1 | 3.158 | 3.006 | 3.164 | -4.8% | +0.2% | PASS |
| 89 | pytest_add_f32_2x4096x8 | all_simd+F1 | 4.349 | 4.628 | 4.717 | +6.4% | +8.5% | PASS |
| 90 | pytest_sqrt_f32_n781 | all_simd+F1 | 1.003 | 1.023 | 0.972 | +2.0% | -3.1% | PASS |
| 91 | pytest_strided_scatter_f32_s16 | all_simt_only+F1 | 4.302 | 3.979 | 3.631 | -7.5% | -15.6% | FAIL |
| 92 | pytest_block_ptr_strided_f32_4x8_s32x4 | all_simt_only+F1 | 1.112 | 1.091 | 1.091 | -1.9% | -1.9% | PASS |
| 93 | pytest_cos_f32_n781 | all_simd+F1 | 1.529 | 1.561 | 1.511 | +2.1% | -1.2% | PASS |
| 94 | pytest_mul_f32_2x4096x8 | all_simd+F1 | 4.355 | 4.628 | 4.717 | +6.3% | +8.3% | PASS |
| 95 | pytest_associative_scan_max_f32_128x4x16_dim2 | all_simt_only+F1 | 4.988 | 5.415 | 5.415 | +8.6% | +8.6% | PASS |
| 96 | pytest_div_f32_2x4096x8 | all_simd+F1 | 4.365 | 4.628 | 4.717 | +6.0% | +8.1% | PASS |
| 97 | pytest_f2i32_f32_n3 | all_simd+F1 | 0.986 | 0.958 | 0.912 | -2.8% | -7.5% | PASS |
| 98 | pytest_chunk_cumsum_f32_b4_t2048_h8_bt128 | all_simt_only+F2 | 3.906 | 3.869 | 3.869 | -0.9% | -0.9% | PASS |
| 99 | pytest_maximum_f32_2x4096x8 | all_simd+F1 | 5.661 | 5.673 | 5.762 | +0.2% | +1.8% | PASS |
| 100 | pytest_strided_compaction_f32_s16 | all_simd+F1 | 2.956 | 2.916 | 2.916 | -1.3% | -1.3% | PASS |

可评 95/100（其余 5 例编译不过：histogram×4、atomic_add×1）
改前中位绝对误差 3.82%，<10% 83/95
改后中位绝对误差 5.08%，<10% 75/95
route 变化 10 例
  - cumsum_i32_w128_reverse: all_simt_only+F2 → all_simd+F1
  - pytest_index_put_n64_d32_m8: all_simt_only+F1 → mixed_simd_simt+F1
  - solve_tril_b8_t1024_h32_bt64: mixed_simd_simt+F4 → all_simt_only+F2
  - solve_tril_b16_t1024_h64_bt64: mixed_simd_simt+F4 → all_simt_only+F2
  - solve_tril_b1_t8192_h64_bt64: mixed_simd_simt+F4 → all_simt_only+F2
  - solve_tril_b8_t8192_h32_bt64: mixed_simd_simt+F4 → all_simt_only+F2
  - solve_tril_b16_t8192_h64_bt64: mixed_simd_simt+F4 → all_simt_only+F2
  - solve_tril_b4_t131072_h32_bt64: mixed_simd_simt+F4 → all_simt_only+F2
  - pytest_fbgemm_rowwise_quant_t256_d1024_e8_v512: all_simt_only+F4 → all_simt_only+F2
  - pytest_discrete_mask_4way_f16_8x8: all_simt_only+F1 → all_simd+F1
