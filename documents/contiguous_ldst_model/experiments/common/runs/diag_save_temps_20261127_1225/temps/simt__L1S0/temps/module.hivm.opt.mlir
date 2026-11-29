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
    hivm_regbaseintrins.intrins.launch_func @multi_vf_simt threads in (%0, %1, %2) args(%arg0, %arg3, %arg4, %arg5, %arg6, %arg7, %12) : !llvm.ptr<1>, !llvm.ptr<1>, !llvm.ptr<1>, i32, i32, i32, !llvm.ptr<6>
    llvm.return
  }
  llvm.func @multi_vf_simt(%arg0: !llvm.ptr<1> {tt.divisibility = 16 : i32}, %arg1: !llvm.ptr<1> {tt.divisibility = 16 : i32}, %arg2: !llvm.ptr<1> {tt.divisibility = 16 : i32}, %arg3: i32 {gpu.block = #gpu.block<x>, tt.divisibility = 1 : i32}, %arg4: i32 {gpu.block = #gpu.block<y>, tt.divisibility = 1 : i32}, %arg5: i32 {gpu.block = #gpu.block<z>, tt.divisibility = 1 : i32}, %arg6: !llvm.ptr<6> {hivm.shared_memory}) attributes {hivm_regbaseintrins.cconv = #hivm_regbaseintrins.simt_entry<128>, noinline = false, nvvm.kernel = 1 : ui1, nvvm.reqntid = array<i32: 128>} {
    %0 = llvm.mlir.constant(0.000000e+00 : f32) : f32
    %1 = llvm.mlir.constant(1 : i32) : i32
    %2 = llvm.mlir.constant(56 : i32) : i32
    %3 = llvm.mlir.constant(2 : i32) : i32
    %4 = llvm.mlir.constant(256 : i32) : i32
    %5 = llvm.mlir.constant(0 : i32) : i32
    %6 = llvm.mlir.constant(32 : i32) : i32
    %7 = llvm.mlir.constant(5 : i32) : i32
    %8 = llvm.mlir.constant(127 : i32) : i32
    %9 = llvm.mlir.undef : vector<2xi32>
    %10 = llvm.mlir.undef : vector<1xi64>
    %11 = llvm.mlir.constant(-1 : i32) : i32
    %12 = llvm.mlir.constant(0 : index) : i32
    %13 = llvm.load %arg6 : !llvm.ptr<6> -> i32
    %14 = llvm.mul %arg4, %arg5 : i32
    %15 = llvm.mul %arg3, %14 : i32
    %16 = hivm_regbaseintrins.block_idx
    %17 = llvm.icmp "eq" %15, %5 : i32
    %18 = llvm.sub %15, %1 : i32
    %19 = llvm.sdiv %18, %2  : i32
    %20 = llvm.add %19, %1 : i32
    %21 = llvm.select %17, %5, %20 : i1, i32
    %22 = llvm.mul %16, %21 : i32
    %23 = llvm.add %22, %21 : i32
    %24 = llvm.intr.umin(%23, %15)  : (i32, i32) -> i32
    %25 = hivm_regbaseintrins.thread_id_x
    %26 = llvm.urem %25, %6  : i32
    %27 = llvm.udiv %25, %6  : i32
    %28 = llvm.shl %26, %5 : i32
    %29 = llvm.or %5, %28  : i32
    %30 = llvm.shl %27, %7 : i32
    %31 = llvm.or %29, %30  : i32
    %32 = llvm.and %31, %8  : i32
    %33 = llvm.shl %32, %1 : i32
    %34 = llvm.or %33, %5  : i32
    %35 = llvm.xor %5, %34  : i32
    %36 = llvm.xor %35, %5  : i32
    %37 = llvm.add %36, %12 : i32
    llvm.br ^bb1(%22 : i32)
  ^bb1(%38: i32):  // 2 preds: ^bb0, ^bb6
    %39 = llvm.icmp "slt" %38, %24 : i32
    llvm.cond_br %39, ^bb2, ^bb7
  ^bb2:  // pred: ^bb1
    %40 = llvm.getelementptr %arg6[16] : (!llvm.ptr<6>) -> !llvm.ptr<6>, i8
    %41 = llvm.load %40 : !llvm.ptr<6> -> i32
    %42 = llvm.call @_mlir_ciface_simt_umulhi_uint32_t(%38, %41) : (i32, i32) -> i32
    %43 = llvm.add %42, %38 : i32
    %44 = llvm.load %arg6 : !llvm.ptr<6> -> i32
    %45 = llvm.lshr %43, %44  : i32
    %46 = llvm.mul %45, %arg3 : i32
    %47 = llvm.sub %38, %46 : i32
    %48 = llvm.mul %47, %4 : i32
    %49 = llvm.add %48, %37 : i32
    hivm_regbaseintrins.sync_threads
    %50 = hivm_regbaseintrins.clock64
    %51 = llvm.getelementptr %arg0[%49] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, f32
    %52 = llvm.load %51 : !llvm.ptr<1> -> vector<2xf32>
    %53 = llvm.extractelement %52[%5 : i32] : vector<2xf32>
    %54 = llvm.extractelement %52[%1 : i32] : vector<2xf32>
    %55 = llvm.fadd %53, %0  : f32
    %56 = llvm.fadd %54, %0  : f32
    hivm_regbaseintrins.sync_threads
    %57 = llvm.getelementptr %arg1[%49] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, f32
    %58 = llvm.bitcast %55 : f32 to i32
    %59 = llvm.insertelement %58, %9[%5 : i32] : vector<2xi32>
    %60 = llvm.bitcast %56 : f32 to i32
    %61 = llvm.insertelement %60, %59[%1 : i32] : vector<2xi32>
    llvm.store %61, %57 : vector<2xi32>, !llvm.ptr<1>
    %62 = llvm.mul %47, %3 : i32
    %63 = llvm.getelementptr %arg2[%62] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, i64
    %64 = llvm.insertelement %50, %10[%5 : i32] : vector<1xi64>
    %65 = llvm.and %26, %11  : i32
    %66 = llvm.icmp "eq" %65, %5 : i32
    %67 = llvm.and %27, %11  : i32
    %68 = llvm.icmp "eq" %67, %5 : i32
    %69 = llvm.and %66, %68  : i1
    %70 = llvm.and %5, %11  : i32
    %71 = llvm.icmp "eq" %70, %5 : i32
    %72 = llvm.and %69, %71  : i1
    cf.cond_br %72, ^bb3, ^bb4
  ^bb3:  // pred: ^bb2
    llvm.store %64, %63 : vector<1xi64>, !llvm.ptr<1>
    cf.br ^bb4
  ^bb4:  // 2 preds: ^bb2, ^bb3
    %73 = llvm.getelementptr %63[1] : (!llvm.ptr<1>) -> !llvm.ptr<1>, i64
    %74 = hivm_regbaseintrins.clock64
    %75 = llvm.insertelement %74, %10[%5 : i32] : vector<1xi64>
    cf.cond_br %72, ^bb5, ^bb6
  ^bb5:  // pred: ^bb4
    llvm.store %75, %73 : vector<1xi64>, !llvm.ptr<1>
    cf.br ^bb6
  ^bb6:  // 2 preds: ^bb4, ^bb5
    %76 = llvm.add %38, %1 : i32
    llvm.br ^bb1(%76 : i32)
  ^bb7:  // pred: ^bb1
    llvm.return
  }
}
