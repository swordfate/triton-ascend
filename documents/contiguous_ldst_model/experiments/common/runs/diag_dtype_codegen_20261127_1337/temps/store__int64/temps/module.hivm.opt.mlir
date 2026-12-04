module attributes {"bishengir.shared-mem-dynamic-size" = 122880 : i32, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"AI_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"VECTOR_CORE_COUNT", 56 : i32>, #dlti.dl_entry<"UB_SIZE", 2031616 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0A_SIZE", 524288 : i32>, #dlti.dl_entry<"L0B_SIZE", 524288 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>, #dlti.dl_entry<"MINIMAL_D_CACHE_SIZE", 262144 : i32>, #dlti.dl_entry<"MAXIMUM_D_CACHE_SIZE", 983040 : i32>, #dlti.dl_entry<"ARCH", "dav-c310">>>, hacc.target = #hacc.target<"Ascend950PR_9579">, hivm.aic_bitcode = #hivm.aic_bitcode<"/home/c00946898/bishengir-install/lib/meta_op.aic.c310.bc">, hivm.aiv_bitcode = #hivm.aiv_bitcode<"/home/c00946898/bishengir-install/lib/meta_op.aiv.c310.bc">, hivm.mix_aic_bitcode = #hivm.mix_aic_bitcode<"/home/c00946898/bishengir-install/lib/meta_op.mix.aic.c310.bc">, hivm.mix_aiv_bitcode = #hivm.mix_aiv_bitcode<"/home/c00946898/bishengir-install/lib/meta_op.mix.aiv.c310.bc">, "ttg.enable-bishengir-simt-optimization" = 900101 : i32, "ttg.enable-global-scratch-allocation" = false, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 16 : i32, ttg.shared = 20 : i32, "ttg.super-block-factor" = 1 : ui32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  llvm.func @_mlir_ciface_simt_umulhi_uint32_t(i32, i32) -> i32 attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm_regbaseintrins.cconv = #hivm_regbaseintrins.simt_callable, llvm.emit_c_interface, sym_visibility = "private"}
  llvm.func @_mlir_ciface_simt_div_magic_mul_uint32_t(i32 {tt.constancy = 1 : i64, tt.contiguity = 1 : i64, tt.divisibility = 1 : i64}, i32 {tt.constancy = 1 : i64, tt.contiguity = 1 : i64, tt.divisibility = 1 : i64}) -> i32 attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface, sym_visibility = "private"}
  llvm.func @_mlir_ciface_simt_div_magic_shift_uint32_t(i32 {tt.constancy = 1 : i64, tt.contiguity = 1 : i64, tt.divisibility = 1 : i64}) -> i32 attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface, sym_visibility = "private"}
  llvm.func @dc_store(%arg0: !llvm.ptr<1> {tt.divisibility = 16 : i32}, %arg1: !llvm.ptr<1> {tt.divisibility = 16 : i32}, %arg2: i32 {gpu.block = #gpu.block<x>, tt.divisibility = 1 : i32}, %arg3: i32 {gpu.block = #gpu.block<y>, tt.divisibility = 1 : i32}, %arg4: i32 {gpu.block = #gpu.block<z>, tt.divisibility = 1 : i32}, %arg5: !llvm.ptr<1>, %arg6: !llvm.ptr<1>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm_regbaseintrins.kernel, hivm_regbaseintrins.target = #hivm_regbaseintrins.target<"dav-c310">} {
    %0 = llvm.mlir.constant(512 : i64) : i64
    %1 = llvm.mlir.constant(1 : i64) : i64
    %2 = llvm.mlir.constant(1 : i64) : i64
    %3 = hivm.hir.get_block_idx -> i64
    %4 = llvm.zext %arg2 : i32 to i64
    %5 = llvm.zext %arg3 : i32 to i64
    %6 = llvm.zext %arg4 : i32 to i64
    %7 = llvm.urem %3, %4  : i64
    %8 = llvm.udiv %3, %4  : i64
    %9 = llvm.urem %8, %5  : i64
    %10 = llvm.udiv %8, %5  : i64
    %11 = llvm.mlir.constant(0 : i64) : i64
    %12 = llvm.inttoptr %11 {hivm.shared_memory} : i64 to !llvm.ptr<6>
    %13 = llvm.call @_mlir_ciface_simt_div_magic_shift_uint32_t(%arg2) : (i32) -> i32
    llvm.store %13, %12 : i32, !llvm.ptr<6>
    %14 = llvm.call @_mlir_ciface_simt_div_magic_mul_uint32_t(%arg2, %13) : (i32, i32) -> i32
    %15 = llvm.getelementptr %12[16] : (!llvm.ptr<6>) -> !llvm.ptr<6>, i8
    llvm.store %14, %15 : i32, !llvm.ptr<6>
    hivm_regbaseintrins.intrins.launch_func @dc_store_vf_simt threads in (%0, %1, %2) args(%arg0, %arg1, %arg2, %arg3, %arg4, %12) : !llvm.ptr<1>, !llvm.ptr<1>, i32, i32, i32, !llvm.ptr<6>
    llvm.return
  }
  llvm.func @dc_store_vf_simt(%arg0: !llvm.ptr<1> {tt.divisibility = 16 : i32}, %arg1: !llvm.ptr<1> {tt.divisibility = 16 : i32}, %arg2: i32 {gpu.block = #gpu.block<x>, tt.divisibility = 1 : i32}, %arg3: i32 {gpu.block = #gpu.block<y>, tt.divisibility = 1 : i32}, %arg4: i32 {gpu.block = #gpu.block<z>, tt.divisibility = 1 : i32}, %arg5: !llvm.ptr<6> {hivm.shared_memory}) attributes {hivm_regbaseintrins.cconv = #hivm_regbaseintrins.simt_entry<512>, noinline = false, nvvm.kernel = 1 : ui1, nvvm.reqntid = array<i32: 512>} {
    %0 = llvm.mlir.constant(1 : i32) : i32
    %1 = llvm.mlir.constant(2 : i32) : i32
    %2 = llvm.mlir.constant(56 : i32) : i32
    %3 = llvm.mlir.constant(2048 : i32) : i32
    %4 = llvm.mlir.constant(0 : i32) : i32
    %5 = llvm.mlir.constant(32 : i32) : i32
    %6 = llvm.mlir.constant(5 : i32) : i32
    %7 = llvm.mlir.constant(511 : i32) : i32
    %8 = llvm.mlir.constant(1024 : i32) : i32
    %9 = llvm.mlir.constant(1025 : i32) : i32
    %10 = llvm.mlir.undef : vector<1xi64>
    %11 = llvm.mlir.constant(-1 : i32) : i32
    %12 = llvm.mlir.undef : vector<2xi64>
    %13 = llvm.mlir.constant(0 : index) : i32
    %14 = llvm.load %arg5 : !llvm.ptr<6> -> i32
    %15 = llvm.mul %arg3, %arg4 : i32
    %16 = llvm.mul %arg2, %15 : i32
    %17 = hivm_regbaseintrins.block_idx
    %18 = llvm.icmp "eq" %16, %4 : i32
    %19 = llvm.sub %16, %0 : i32
    %20 = llvm.sdiv %19, %2  : i32
    %21 = llvm.add %20, %0 : i32
    %22 = llvm.select %18, %4, %21 : i1, i32
    %23 = llvm.mul %17, %22 : i32
    %24 = llvm.add %23, %22 : i32
    %25 = llvm.intr.umin(%24, %16)  : (i32, i32) -> i32
    %26 = hivm_regbaseintrins.thread_id_x
    %27 = llvm.urem %26, %5  : i32
    %28 = llvm.udiv %26, %5  : i32
    %29 = llvm.shl %27, %4 : i32
    %30 = llvm.or %4, %29  : i32
    %31 = llvm.shl %28, %6 : i32
    %32 = llvm.or %30, %31  : i32
    %33 = llvm.and %32, %7  : i32
    %34 = llvm.shl %33, %0 : i32
    %35 = llvm.or %34, %4  : i32
    %36 = llvm.xor %4, %35  : i32
    %37 = llvm.xor %36, %4  : i32
    %38 = llvm.xor %36, %0  : i32
    %39 = llvm.xor %36, %8  : i32
    %40 = llvm.xor %36, %9  : i32
    %41 = llvm.add %37, %13 : i32
    %42 = llvm.add %38, %13 : i32
    %43 = llvm.add %39, %13 : i32
    %44 = llvm.add %40, %13 : i32
    llvm.br ^bb1(%23 : i32)
  ^bb1(%45: i32):  // 2 preds: ^bb0, ^bb6
    %46 = llvm.icmp "slt" %45, %25 : i32
    llvm.cond_br %46, ^bb2, ^bb7
  ^bb2:  // pred: ^bb1
    %47 = llvm.getelementptr %arg5[16] : (!llvm.ptr<6>) -> !llvm.ptr<6>, i8
    %48 = llvm.load %47 : !llvm.ptr<6> -> i32
    %49 = llvm.call @_mlir_ciface_simt_umulhi_uint32_t(%45, %48) : (i32, i32) -> i32
    %50 = llvm.add %49, %45 : i32
    %51 = llvm.load %arg5 : !llvm.ptr<6> -> i32
    %52 = llvm.lshr %50, %51  : i32
    %53 = llvm.mul %52, %arg2 : i32
    %54 = llvm.sub %45, %53 : i32
    %55 = llvm.mul %54, %3 : i32
    %56 = llvm.add %55, %41 : i32
    %57 = llvm.add %55, %42 : i32
    %58 = llvm.add %55, %43 : i32
    %59 = llvm.add %55, %44 : i32
    %60 = llvm.add %56, %0 : i32
    %61 = llvm.add %57, %0 : i32
    %62 = llvm.add %58, %0 : i32
    %63 = llvm.add %59, %0 : i32
    %64 = llvm.sext %60 : i32 to i64
    %65 = llvm.sext %61 : i32 to i64
    %66 = llvm.sext %62 : i32 to i64
    %67 = llvm.sext %63 : i32 to i64
    hivm_regbaseintrins.sync_threads
    %68 = llvm.mul %54, %1 : i32
    %69 = llvm.getelementptr %arg1[%68] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, i64
    %70 = hivm_regbaseintrins.clock64
    %71 = llvm.insertelement %70, %10[%4 : i32] : vector<1xi64>
    %72 = llvm.and %27, %11  : i32
    %73 = llvm.icmp "eq" %72, %4 : i32
    %74 = llvm.and %28, %11  : i32
    %75 = llvm.icmp "eq" %74, %4 : i32
    %76 = llvm.and %73, %75  : i1
    %77 = llvm.and %4, %11  : i32
    %78 = llvm.icmp "eq" %77, %4 : i32
    %79 = llvm.and %76, %78  : i1
    cf.cond_br %79, ^bb3, ^bb4
  ^bb3:  // pred: ^bb2
    llvm.store %71, %69 : vector<1xi64>, !llvm.ptr<1>
    cf.br ^bb4
  ^bb4:  // 2 preds: ^bb2, ^bb3
    %80 = llvm.getelementptr %arg0[%56] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, i64
    %81 = llvm.insertelement %64, %12[%4 : i32] : vector<2xi64>
    %82 = llvm.insertelement %65, %81[%0 : i32] : vector<2xi64>
    %83 = llvm.mlir.undef : vector<1xi64>
    %84 = llvm.mlir.constant(0 : i32) : i32
    %85 = llvm.mlir.constant(0 : i32) : i32
    %86 = llvm.extractelement %82[%85 : i32] : vector<2xi64>
    %87 = llvm.insertelement %86, %83[%84 : i32] : vector<1xi64>
    llvm.store %87, %80 : vector<1xi64>, !llvm.ptr<1>
    %88 = llvm.mlir.undef : vector<1xi64>
    %89 = llvm.getelementptr %80[1] : (!llvm.ptr<1>) -> !llvm.ptr<1>, i64
    %90 = llvm.mlir.constant(0 : i32) : i32
    %91 = llvm.mlir.constant(1 : i32) : i32
    %92 = llvm.extractelement %82[%91 : i32] : vector<2xi64>
    %93 = llvm.insertelement %92, %88[%90 : i32] : vector<1xi64>
    llvm.store %93, %89 : vector<1xi64>, !llvm.ptr<1>
    %94 = llvm.getelementptr %arg0[%58] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, i64
    %95 = llvm.insertelement %66, %12[%4 : i32] : vector<2xi64>
    %96 = llvm.insertelement %67, %95[%0 : i32] : vector<2xi64>
    %97 = llvm.mlir.undef : vector<1xi64>
    %98 = llvm.mlir.constant(0 : i32) : i32
    %99 = llvm.mlir.constant(0 : i32) : i32
    %100 = llvm.extractelement %96[%99 : i32] : vector<2xi64>
    %101 = llvm.insertelement %100, %97[%98 : i32] : vector<1xi64>
    llvm.store %101, %94 : vector<1xi64>, !llvm.ptr<1>
    %102 = llvm.mlir.undef : vector<1xi64>
    %103 = llvm.getelementptr %94[1] : (!llvm.ptr<1>) -> !llvm.ptr<1>, i64
    %104 = llvm.mlir.constant(0 : i32) : i32
    %105 = llvm.mlir.constant(1 : i32) : i32
    %106 = llvm.extractelement %96[%105 : i32] : vector<2xi64>
    %107 = llvm.insertelement %106, %102[%104 : i32] : vector<1xi64>
    llvm.store %107, %103 : vector<1xi64>, !llvm.ptr<1>
    hivm_regbaseintrins.sync_threads
    %108 = llvm.getelementptr %69[1] : (!llvm.ptr<1>) -> !llvm.ptr<1>, i64
    %109 = hivm_regbaseintrins.clock64
    %110 = llvm.insertelement %109, %10[%4 : i32] : vector<1xi64>
    cf.cond_br %79, ^bb5, ^bb6
  ^bb5:  // pred: ^bb4
    llvm.store %110, %108 : vector<1xi64>, !llvm.ptr<1>
    cf.br ^bb6
  ^bb6:  // 2 preds: ^bb4, ^bb5
    %111 = llvm.add %45, %0 : i32
    llvm.br ^bb1(%111 : i32)
  ^bb7:  // pred: ^bb1
    llvm.return
  }
}
