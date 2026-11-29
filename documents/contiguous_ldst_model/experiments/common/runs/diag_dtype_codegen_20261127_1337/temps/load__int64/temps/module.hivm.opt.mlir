module attributes {"bishengir.shared-mem-dynamic-size" = 122880 : i32, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"AI_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"VECTOR_CORE_COUNT", 56 : i32>, #dlti.dl_entry<"UB_SIZE", 2031616 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0A_SIZE", 524288 : i32>, #dlti.dl_entry<"L0B_SIZE", 524288 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>, #dlti.dl_entry<"MINIMAL_D_CACHE_SIZE", 262144 : i32>, #dlti.dl_entry<"MAXIMUM_D_CACHE_SIZE", 983040 : i32>, #dlti.dl_entry<"ARCH", "dav-c310">>>, hacc.target = #hacc.target<"Ascend950PR_9579">, hivm.aic_bitcode = #hivm.aic_bitcode<"/home/c00946898/bishengir-install/lib/meta_op.aic.c310.bc">, hivm.aiv_bitcode = #hivm.aiv_bitcode<"/home/c00946898/bishengir-install/lib/meta_op.aiv.c310.bc">, hivm.mix_aic_bitcode = #hivm.mix_aic_bitcode<"/home/c00946898/bishengir-install/lib/meta_op.mix.aic.c310.bc">, hivm.mix_aiv_bitcode = #hivm.mix_aiv_bitcode<"/home/c00946898/bishengir-install/lib/meta_op.mix.aiv.c310.bc">, "ttg.enable-bishengir-simt-optimization" = 900101 : i32, "ttg.enable-global-scratch-allocation" = false, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 16 : i32, ttg.shared = 20 : i32, "ttg.super-block-factor" = 1 : ui32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  llvm.func @_mlir_ciface_simt_umulhi_uint32_t(i32, i32) -> i32 attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm_regbaseintrins.cconv = #hivm_regbaseintrins.simt_callable, llvm.emit_c_interface, sym_visibility = "private"}
  llvm.func @_mlir_ciface_simt_div_magic_mul_uint32_t(i32 {tt.constancy = 1 : i64, tt.contiguity = 1 : i64, tt.divisibility = 1 : i64}, i32 {tt.constancy = 1 : i64, tt.contiguity = 1 : i64, tt.divisibility = 1 : i64}) -> i32 attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface, sym_visibility = "private"}
  llvm.func @_mlir_ciface_simt_div_magic_shift_uint32_t(i32 {tt.constancy = 1 : i64, tt.contiguity = 1 : i64, tt.divisibility = 1 : i64}) -> i32 attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface, sym_visibility = "private"}
  llvm.func @dc_load(%arg0: !llvm.ptr<1> {tt.divisibility = 16 : i32}, %arg1: !llvm.ptr<1> {tt.divisibility = 16 : i32}, %arg2: !llvm.ptr<1> {tt.divisibility = 16 : i32}, %arg3: i32 {gpu.block = #gpu.block<x>, tt.divisibility = 1 : i32}, %arg4: i32 {gpu.block = #gpu.block<y>, tt.divisibility = 1 : i32}, %arg5: i32 {gpu.block = #gpu.block<z>, tt.divisibility = 1 : i32}, %arg6: !llvm.ptr<1>, %arg7: !llvm.ptr<1>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm_regbaseintrins.kernel, hivm_regbaseintrins.target = #hivm_regbaseintrins.target<"dav-c310">} {
    %0 = llvm.mlir.constant(512 : i64) : i64
    %1 = llvm.mlir.constant(1 : i64) : i64
    %2 = llvm.mlir.constant(1 : i64) : i64
    %3 = hivm.hir.get_block_idx -> i64
    %4 = llvm.zext %arg3 : i32 to i64
    %5 = llvm.zext %arg4 : i32 to i64
    %6 = llvm.zext %arg5 : i32 to i64
    %7 = llvm.urem %3, %4  : i64
    %8 = llvm.udiv %3, %4  : i64
    %9 = llvm.urem %8, %5  : i64
    %10 = llvm.udiv %8, %5  : i64
    %11 = llvm.mlir.constant(0 : i64) : i64
    %12 = llvm.inttoptr %11 {hivm.shared_memory} : i64 to !llvm.ptr<6>
    %13 = llvm.call @_mlir_ciface_simt_div_magic_shift_uint32_t(%arg3) : (i32) -> i32
    llvm.store %13, %12 : i32, !llvm.ptr<6>
    %14 = llvm.call @_mlir_ciface_simt_div_magic_mul_uint32_t(%arg3, %13) : (i32, i32) -> i32
    %15 = llvm.getelementptr %12[16] : (!llvm.ptr<6>) -> !llvm.ptr<6>, i8
    llvm.store %14, %15 : i32, !llvm.ptr<6>
    hivm_regbaseintrins.intrins.launch_func @dc_load_vf_simt threads in (%0, %1, %2) args(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %12) : !llvm.ptr<1>, !llvm.ptr<1>, !llvm.ptr<1>, i32, i32, i32, !llvm.ptr<6>
    llvm.return
  }
  llvm.func @dc_load_vf_simt(%arg0: !llvm.ptr<1> {tt.divisibility = 16 : i32}, %arg1: !llvm.ptr<1> {tt.divisibility = 16 : i32}, %arg2: !llvm.ptr<1> {tt.divisibility = 16 : i32}, %arg3: i32 {gpu.block = #gpu.block<x>, tt.divisibility = 1 : i32}, %arg4: i32 {gpu.block = #gpu.block<y>, tt.divisibility = 1 : i32}, %arg5: i32 {gpu.block = #gpu.block<z>, tt.divisibility = 1 : i32}, %arg6: !llvm.ptr<6> {hivm.shared_memory}) attributes {hivm_regbaseintrins.cconv = #hivm_regbaseintrins.simt_entry<512>, noinline = false, nvvm.kernel = 1 : ui1, nvvm.reqntid = array<i32: 512>} {
    %0 = llvm.mlir.constant(2048 : i32) : i32
    %1 = llvm.mlir.constant(2 : i32) : i32
    %2 = llvm.mlir.constant(1 : i32) : i32
    %3 = llvm.mlir.constant(56 : i32) : i32
    %4 = llvm.mlir.constant(0 : i32) : i32
    %5 = llvm.mlir.constant(32 : i32) : i32
    %6 = llvm.mlir.constant(5 : i32) : i32
    %7 = llvm.mlir.constant(511 : i32) : i32
    %8 = llvm.mlir.constant(1024 : i32) : i32
    %9 = llvm.mlir.undef : vector<1xi64>
    %10 = llvm.mlir.constant(-1 : i32) : i32
    %11 = llvm.mlir.undef : vector<2xi64>
    %12 = llvm.mlir.constant(0 : index) : i32
    %13 = llvm.load %arg6 : !llvm.ptr<6> -> i32
    %14 = llvm.mul %arg4, %arg5 : i32
    %15 = llvm.mul %arg3, %14 : i32
    %16 = hivm_regbaseintrins.block_idx
    %17 = llvm.icmp "eq" %15, %4 : i32
    %18 = llvm.sub %15, %2 : i32
    %19 = llvm.sdiv %18, %3  : i32
    %20 = llvm.add %19, %2 : i32
    %21 = llvm.select %17, %4, %20 : i1, i32
    %22 = llvm.mul %16, %21 : i32
    %23 = llvm.add %22, %21 : i32
    %24 = llvm.intr.umin(%23, %15)  : (i32, i32) -> i32
    %25 = hivm_regbaseintrins.thread_id_x
    %26 = llvm.urem %25, %5  : i32
    %27 = llvm.udiv %25, %5  : i32
    %28 = llvm.shl %26, %4 : i32
    %29 = llvm.or %4, %28  : i32
    %30 = llvm.shl %27, %6 : i32
    %31 = llvm.or %29, %30  : i32
    %32 = llvm.and %31, %7  : i32
    %33 = llvm.shl %32, %2 : i32
    %34 = llvm.or %33, %4  : i32
    %35 = llvm.xor %4, %34  : i32
    %36 = llvm.xor %35, %4  : i32
    %37 = llvm.xor %35, %8  : i32
    %38 = llvm.add %36, %12 : i32
    %39 = llvm.add %37, %12 : i32
    llvm.br ^bb1(%22 : i32)
  ^bb1(%40: i32):  // 2 preds: ^bb0, ^bb6
    %41 = llvm.icmp "slt" %40, %24 : i32
    llvm.cond_br %41, ^bb2, ^bb7
  ^bb2:  // pred: ^bb1
    %42 = llvm.getelementptr %arg6[16] : (!llvm.ptr<6>) -> !llvm.ptr<6>, i8
    %43 = llvm.load %42 : !llvm.ptr<6> -> i32
    %44 = llvm.call @_mlir_ciface_simt_umulhi_uint32_t(%40, %43) : (i32, i32) -> i32
    %45 = llvm.add %44, %40 : i32
    %46 = llvm.load %arg6 : !llvm.ptr<6> -> i32
    %47 = llvm.lshr %45, %46  : i32
    %48 = llvm.mul %47, %arg3 : i32
    %49 = llvm.sub %40, %48 : i32
    %50 = llvm.mul %49, %0 : i32
    %51 = llvm.add %50, %38 : i32
    %52 = llvm.add %50, %39 : i32
    hivm_regbaseintrins.sync_threads
    %53 = llvm.mul %49, %1 : i32
    %54 = llvm.getelementptr %arg2[%53] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, i64
    %55 = hivm_regbaseintrins.clock64
    %56 = llvm.insertelement %55, %9[%4 : i32] : vector<1xi64>
    %57 = llvm.and %26, %10  : i32
    %58 = llvm.icmp "eq" %57, %4 : i32
    %59 = llvm.and %27, %10  : i32
    %60 = llvm.icmp "eq" %59, %4 : i32
    %61 = llvm.and %58, %60  : i1
    %62 = llvm.and %4, %10  : i32
    %63 = llvm.icmp "eq" %62, %4 : i32
    %64 = llvm.and %61, %63  : i1
    cf.cond_br %64, ^bb3, ^bb4
  ^bb3:  // pred: ^bb2
    llvm.store %56, %54 : vector<1xi64>, !llvm.ptr<1>
    cf.br ^bb4
  ^bb4:  // 2 preds: ^bb2, ^bb3
    %65 = llvm.getelementptr %arg0[%51] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, i64
    %66 = llvm.getelementptr %arg0[%52] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, i64
    %67 = llvm.mlir.undef : vector<2xi64>
    %68 = llvm.load %65 : !llvm.ptr<1> -> vector<1xi64>
    %69 = llvm.mlir.constant(0 : i32) : i32
    %70 = llvm.extractelement %68[%69 : i32] : vector<1xi64>
    %71 = llvm.mlir.constant(0 : i32) : i32
    %72 = llvm.insertelement %70, %67[%71 : i32] : vector<2xi64>
    %73 = llvm.getelementptr %65[1] : (!llvm.ptr<1>) -> !llvm.ptr<1>, i64
    %74 = llvm.load %73 : !llvm.ptr<1> -> vector<1xi64>
    %75 = llvm.mlir.constant(0 : i32) : i32
    %76 = llvm.extractelement %74[%75 : i32] : vector<1xi64>
    %77 = llvm.mlir.constant(1 : i32) : i32
    %78 = llvm.insertelement %76, %72[%77 : i32] : vector<2xi64>
    %79 = llvm.extractelement %78[%4 : i32] : vector<2xi64>
    %80 = llvm.extractelement %78[%2 : i32] : vector<2xi64>
    %81 = llvm.mlir.undef : vector<2xi64>
    %82 = llvm.load %66 : !llvm.ptr<1> -> vector<1xi64>
    %83 = llvm.mlir.constant(0 : i32) : i32
    %84 = llvm.extractelement %82[%83 : i32] : vector<1xi64>
    %85 = llvm.mlir.constant(0 : i32) : i32
    %86 = llvm.insertelement %84, %81[%85 : i32] : vector<2xi64>
    %87 = llvm.getelementptr %66[1] : (!llvm.ptr<1>) -> !llvm.ptr<1>, i64
    %88 = llvm.load %87 : !llvm.ptr<1> -> vector<1xi64>
    %89 = llvm.mlir.constant(0 : i32) : i32
    %90 = llvm.extractelement %88[%89 : i32] : vector<1xi64>
    %91 = llvm.mlir.constant(1 : i32) : i32
    %92 = llvm.insertelement %90, %86[%91 : i32] : vector<2xi64>
    %93 = llvm.extractelement %92[%4 : i32] : vector<2xi64>
    %94 = llvm.extractelement %92[%2 : i32] : vector<2xi64>
    hivm_regbaseintrins.sync_threads
    %95 = llvm.getelementptr %arg1[%51] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, i64
    %96 = llvm.insertelement %79, %11[%4 : i32] : vector<2xi64>
    %97 = llvm.insertelement %80, %96[%2 : i32] : vector<2xi64>
    %98 = llvm.mlir.undef : vector<1xi64>
    %99 = llvm.mlir.constant(0 : i32) : i32
    %100 = llvm.mlir.constant(0 : i32) : i32
    %101 = llvm.extractelement %97[%100 : i32] : vector<2xi64>
    %102 = llvm.insertelement %101, %98[%99 : i32] : vector<1xi64>
    llvm.store %102, %95 : vector<1xi64>, !llvm.ptr<1>
    %103 = llvm.mlir.undef : vector<1xi64>
    %104 = llvm.getelementptr %95[1] : (!llvm.ptr<1>) -> !llvm.ptr<1>, i64
    %105 = llvm.mlir.constant(0 : i32) : i32
    %106 = llvm.mlir.constant(1 : i32) : i32
    %107 = llvm.extractelement %97[%106 : i32] : vector<2xi64>
    %108 = llvm.insertelement %107, %103[%105 : i32] : vector<1xi64>
    llvm.store %108, %104 : vector<1xi64>, !llvm.ptr<1>
    %109 = llvm.getelementptr %arg1[%52] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, i64
    %110 = llvm.insertelement %93, %11[%4 : i32] : vector<2xi64>
    %111 = llvm.insertelement %94, %110[%2 : i32] : vector<2xi64>
    %112 = llvm.mlir.undef : vector<1xi64>
    %113 = llvm.mlir.constant(0 : i32) : i32
    %114 = llvm.mlir.constant(0 : i32) : i32
    %115 = llvm.extractelement %111[%114 : i32] : vector<2xi64>
    %116 = llvm.insertelement %115, %112[%113 : i32] : vector<1xi64>
    llvm.store %116, %109 : vector<1xi64>, !llvm.ptr<1>
    %117 = llvm.mlir.undef : vector<1xi64>
    %118 = llvm.getelementptr %109[1] : (!llvm.ptr<1>) -> !llvm.ptr<1>, i64
    %119 = llvm.mlir.constant(0 : i32) : i32
    %120 = llvm.mlir.constant(1 : i32) : i32
    %121 = llvm.extractelement %111[%120 : i32] : vector<2xi64>
    %122 = llvm.insertelement %121, %117[%119 : i32] : vector<1xi64>
    llvm.store %122, %118 : vector<1xi64>, !llvm.ptr<1>
    %123 = llvm.getelementptr %54[1] : (!llvm.ptr<1>) -> !llvm.ptr<1>, i64
    %124 = hivm_regbaseintrins.clock64
    %125 = llvm.insertelement %124, %9[%4 : i32] : vector<1xi64>
    cf.cond_br %64, ^bb5, ^bb6
  ^bb5:  // pred: ^bb4
    llvm.store %125, %123 : vector<1xi64>, !llvm.ptr<1>
    cf.br ^bb6
  ^bb6:  // 2 preds: ^bb4, ^bb5
    %126 = llvm.add %40, %2 : i32
    llvm.br ^bb1(%126 : i32)
  ^bb7:  // pred: ^bb1
    llvm.return
  }
}
