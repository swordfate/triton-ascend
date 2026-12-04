module attributes {"bishengir.shared-mem-dynamic-size" = 122880 : i32, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"AI_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"VECTOR_CORE_COUNT", 56 : i32>, #dlti.dl_entry<"UB_SIZE", 2031616 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0A_SIZE", 524288 : i32>, #dlti.dl_entry<"L0B_SIZE", 524288 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>, #dlti.dl_entry<"MINIMAL_D_CACHE_SIZE", 262144 : i32>, #dlti.dl_entry<"MAXIMUM_D_CACHE_SIZE", 983040 : i32>, #dlti.dl_entry<"ARCH", "dav-c310">>>, hacc.target = #hacc.target<"Ascend950PR_9579">, hivm.aic_bitcode = #hivm.aic_bitcode<"/home/c00946898/bishengir-install/lib/meta_op.aic.c310.bc">, hivm.aiv_bitcode = #hivm.aiv_bitcode<"/home/c00946898/bishengir-install/lib/meta_op.aiv.c310.bc">, hivm.mix_aic_bitcode = #hivm.mix_aic_bitcode<"/home/c00946898/bishengir-install/lib/meta_op.mix.aic.c310.bc">, hivm.mix_aiv_bitcode = #hivm.mix_aiv_bitcode<"/home/c00946898/bishengir-install/lib/meta_op.mix.aiv.c310.bc">, "ttg.enable-bishengir-simt-optimization" = 900101 : i32, "ttg.enable-global-scratch-allocation" = false, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 20 : i32, "ttg.super-block-factor" = 1 : ui32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  llvm.func @_mlir_ciface_simt_umulhi_uint32_t(i32, i32) -> i32 attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm_regbaseintrins.cconv = #hivm_regbaseintrins.simt_callable, llvm.emit_c_interface, sym_visibility = "private"}
  llvm.func @_mlir_ciface_simt_div_magic_mul_uint32_t(i32 {tt.constancy = 1 : i64, tt.contiguity = 1 : i64, tt.divisibility = 1 : i64}, i32 {tt.constancy = 1 : i64, tt.contiguity = 1 : i64, tt.divisibility = 1 : i64}) -> i32 attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface, sym_visibility = "private"}
  llvm.func @_mlir_ciface_simt_div_magic_shift_uint32_t(i32 {tt.constancy = 1 : i64, tt.contiguity = 1 : i64, tt.divisibility = 1 : i64}) -> i32 attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface, sym_visibility = "private"}
  llvm.func @multi(%arg0: !llvm.ptr<1> {tt.divisibility = 16 : i32}, %arg1: !llvm.ptr<1> {tt.divisibility = 16 : i32}, %arg2: !llvm.ptr<1> {tt.divisibility = 16 : i32}, %arg3: !llvm.ptr<1> {tt.divisibility = 16 : i32}, %arg4: !llvm.ptr<1> {tt.divisibility = 16 : i32}, %arg5: i32 {gpu.block = #gpu.block<x>, tt.divisibility = 1 : i32}, %arg6: i32 {gpu.block = #gpu.block<y>, tt.divisibility = 1 : i32}, %arg7: i32 {gpu.block = #gpu.block<z>, tt.divisibility = 1 : i32}, %arg8: !llvm.ptr<1>, %arg9: !llvm.ptr<1>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm_regbaseintrins.kernel, hivm_regbaseintrins.target = #hivm_regbaseintrins.target<"dav-c310">} {
    %0 = llvm.mlir.constant(128 : i64) : i64
    %1 = llvm.mlir.constant(1 : i64) : i64
    %2 = llvm.mlir.constant(1 : i64) : i64
    %3 = hivm.hir.get_block_idx -> i64
    %4 = llvm.zext %arg5 : i32 to i64
    %5 = llvm.zext %arg6 : i32 to i64
    %6 = llvm.zext %arg7 : i32 to i64
    %7 = llvm.urem %3, %4  : i64
    %8 = llvm.udiv %3, %4  : i64
    %9 = llvm.urem %8, %5  : i64
    %10 = llvm.udiv %8, %5  : i64
    %11 = llvm.mlir.constant(0 : i64) : i64
    %12 = llvm.inttoptr %11 {hivm.shared_memory} : i64 to !llvm.ptr<6>
    %13 = llvm.call @_mlir_ciface_simt_div_magic_shift_uint32_t(%arg5) : (i32) -> i32
    llvm.store %13, %12 : i32, !llvm.ptr<6>
    %14 = llvm.call @_mlir_ciface_simt_div_magic_mul_uint32_t(%arg5, %13) : (i32, i32) -> i32
    %15 = llvm.getelementptr %12[16] : (!llvm.ptr<6>) -> !llvm.ptr<6>, i8
    llvm.store %14, %15 : i32, !llvm.ptr<6>
    hivm_regbaseintrins.intrins.launch_func @multi_vf_simt threads in (%0, %1, %2) args(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %arg7, %12) : !llvm.ptr<1>, !llvm.ptr<1>, !llvm.ptr<1>, !llvm.ptr<1>, !llvm.ptr<1>, i32, i32, i32, !llvm.ptr<6>
    llvm.return
  }
  llvm.func @multi_vf_simt(%arg0: !llvm.ptr<1> {tt.divisibility = 16 : i32}, %arg1: !llvm.ptr<1> {tt.divisibility = 16 : i32}, %arg2: !llvm.ptr<1> {tt.divisibility = 16 : i32}, %arg3: !llvm.ptr<1> {tt.divisibility = 16 : i32}, %arg4: !llvm.ptr<1> {tt.divisibility = 16 : i32}, %arg5: i32 {gpu.block = #gpu.block<x>, tt.divisibility = 1 : i32}, %arg6: i32 {gpu.block = #gpu.block<y>, tt.divisibility = 1 : i32}, %arg7: i32 {gpu.block = #gpu.block<z>, tt.divisibility = 1 : i32}, %arg8: !llvm.ptr<6> {hivm.shared_memory}) attributes {hivm_regbaseintrins.cconv = #hivm_regbaseintrins.simt_entry<128>, noinline = false, nvvm.kernel = 1 : ui1, nvvm.reqntid = array<i32: 128>} {
    %0 = llvm.mlir.constant(5.000000e-01 : f32) : f32
    %1 = llvm.mlir.constant(0.000000e+00 : f32) : f32
    %2 = llvm.mlir.constant(1 : i32) : i32
    %3 = llvm.mlir.constant(56 : i32) : i32
    %4 = llvm.mlir.constant(2 : i32) : i32
    %5 = llvm.mlir.constant(256 : i32) : i32
    %6 = llvm.mlir.constant(0 : i32) : i32
    %7 = llvm.mlir.constant(32 : i32) : i32
    %8 = llvm.mlir.constant(5 : i32) : i32
    %9 = llvm.mlir.constant(127 : i32) : i32
    %10 = llvm.mlir.undef : vector<2xi32>
    %11 = llvm.mlir.undef : vector<1xi64>
    %12 = llvm.mlir.constant(-1 : i32) : i32
    %13 = llvm.mlir.constant(0 : index) : i32
    %14 = llvm.load %arg8 : !llvm.ptr<6> -> i32
    %15 = llvm.mul %arg6, %arg7 : i32
    %16 = llvm.mul %arg5, %15 : i32
    %17 = hivm_regbaseintrins.block_idx
    %18 = llvm.icmp "eq" %16, %6 : i32
    %19 = llvm.sub %16, %2 : i32
    %20 = llvm.sdiv %19, %3  : i32
    %21 = llvm.add %20, %2 : i32
    %22 = llvm.select %18, %6, %21 : i1, i32
    %23 = llvm.mul %17, %22 : i32
    %24 = llvm.add %23, %22 : i32
    %25 = llvm.intr.umin(%24, %16)  : (i32, i32) -> i32
    %26 = hivm_regbaseintrins.thread_id_x
    %27 = llvm.urem %26, %7  : i32
    %28 = llvm.udiv %26, %7  : i32
    %29 = llvm.shl %27, %6 : i32
    %30 = llvm.or %6, %29  : i32
    %31 = llvm.shl %28, %8 : i32
    %32 = llvm.or %30, %31  : i32
    %33 = llvm.and %32, %9  : i32
    %34 = llvm.shl %33, %2 : i32
    %35 = llvm.or %34, %6  : i32
    %36 = llvm.xor %6, %35  : i32
    %37 = llvm.xor %36, %6  : i32
    %38 = llvm.add %37, %13 : i32
    llvm.br ^bb1(%23 : i32)
  ^bb1(%39: i32):  // 2 preds: ^bb0, ^bb6
    %40 = llvm.icmp "slt" %39, %25 : i32
    llvm.cond_br %40, ^bb2, ^bb7
  ^bb2:  // pred: ^bb1
    %41 = llvm.getelementptr %arg8[16] : (!llvm.ptr<6>) -> !llvm.ptr<6>, i8
    %42 = llvm.load %41 : !llvm.ptr<6> -> i32
    %43 = llvm.call @_mlir_ciface_simt_umulhi_uint32_t(%39, %42) : (i32, i32) -> i32
    %44 = llvm.add %43, %39 : i32
    %45 = llvm.load %arg8 : !llvm.ptr<6> -> i32
    %46 = llvm.lshr %44, %45  : i32
    %47 = llvm.mul %46, %arg5 : i32
    %48 = llvm.sub %39, %47 : i32
    %49 = llvm.mul %48, %5 : i32
    %50 = llvm.add %49, %38 : i32
    hivm_regbaseintrins.sync_threads
    %51 = llvm.getelementptr %arg2[%50] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, f32
    %52 = llvm.getelementptr %arg0[%50] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, f32
    %53 = llvm.load %52 : !llvm.ptr<1> -> vector<2xf32>
    %54 = llvm.extractelement %53[%6 : i32] : vector<2xf32>
    %55 = llvm.fadd %54, %1  : f32
    %56 = llvm.getelementptr %arg1[%50] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, f32
    %57 = llvm.load %56 : !llvm.ptr<1> -> vector<2xf32>
    %58 = llvm.extractelement %57[%6 : i32] : vector<2xf32>
    %59 = llvm.fadd %55, %58  : f32
    %60 = llvm.fadd %59, %0  : f32
    %61 = llvm.bitcast %60 : f32 to i32
    %62 = llvm.insertelement %61, %10[%6 : i32] : vector<2xi32>
    %63 = llvm.extractelement %53[%2 : i32] : vector<2xf32>
    %64 = llvm.fadd %63, %1  : f32
    %65 = llvm.extractelement %57[%2 : i32] : vector<2xf32>
    %66 = llvm.fadd %64, %65  : f32
    %67 = llvm.fadd %66, %0  : f32
    %68 = llvm.bitcast %67 : f32 to i32
    %69 = llvm.insertelement %68, %62[%2 : i32] : vector<2xi32>
    llvm.store %69, %51 : vector<2xi32>, !llvm.ptr<1>
    %70 = hivm_regbaseintrins.clock64
    hivm_regbaseintrins.sync_threads
    %71 = llvm.getelementptr %arg3[%50] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, f32
    %72 = llvm.bitcast %59 : f32 to i32
    %73 = llvm.insertelement %72, %10[%6 : i32] : vector<2xi32>
    %74 = llvm.bitcast %66 : f32 to i32
    %75 = llvm.insertelement %74, %73[%2 : i32] : vector<2xi32>
    llvm.store %75, %71 : vector<2xi32>, !llvm.ptr<1>
    %76 = llvm.mul %48, %4 : i32
    %77 = llvm.getelementptr %arg4[%76] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, i64
    %78 = llvm.insertelement %70, %11[%6 : i32] : vector<1xi64>
    %79 = llvm.and %27, %12  : i32
    %80 = llvm.icmp "eq" %79, %6 : i32
    %81 = llvm.and %28, %12  : i32
    %82 = llvm.icmp "eq" %81, %6 : i32
    %83 = llvm.and %80, %82  : i1
    %84 = llvm.and %6, %12  : i32
    %85 = llvm.icmp "eq" %84, %6 : i32
    %86 = llvm.and %83, %85  : i1
    cf.cond_br %86, ^bb3, ^bb4
  ^bb3:  // pred: ^bb2
    llvm.store %78, %77 : vector<1xi64>, !llvm.ptr<1>
    cf.br ^bb4
  ^bb4:  // 2 preds: ^bb2, ^bb3
    %87 = llvm.getelementptr %77[1] : (!llvm.ptr<1>) -> !llvm.ptr<1>, i64
    %88 = hivm_regbaseintrins.clock64
    %89 = llvm.insertelement %88, %11[%6 : i32] : vector<1xi64>
    cf.cond_br %86, ^bb5, ^bb6
  ^bb5:  // pred: ^bb4
    llvm.store %89, %87 : vector<1xi64>, !llvm.ptr<1>
    cf.br ^bb6
  ^bb6:  // 2 preds: ^bb4, ^bb5
    %90 = llvm.add %39, %2 : i32
    llvm.br ^bb1(%90 : i32)
  ^bb7:  // pred: ^bb1
    llvm.return
  }
}
