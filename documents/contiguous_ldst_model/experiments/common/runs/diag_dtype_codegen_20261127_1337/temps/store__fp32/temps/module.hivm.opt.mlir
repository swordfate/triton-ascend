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
    %3 = llvm.mlir.constant(4096 : i32) : i32
    %4 = llvm.mlir.constant(0 : i32) : i32
    %5 = llvm.mlir.constant(32 : i32) : i32
    %6 = llvm.mlir.constant(5 : i32) : i32
    %7 = llvm.mlir.constant(511 : i32) : i32
    %8 = llvm.mlir.constant(3 : i32) : i32
    %9 = llvm.mlir.constant(2048 : i32) : i32
    %10 = llvm.mlir.constant(2049 : i32) : i32
    %11 = llvm.mlir.constant(2050 : i32) : i32
    %12 = llvm.mlir.constant(2051 : i32) : i32
    %13 = llvm.mlir.undef : vector<1xi64>
    %14 = llvm.mlir.constant(-1 : i32) : i32
    %15 = llvm.mlir.undef : vector<4xi32>
    %16 = llvm.mlir.constant(0 : index) : i32
    %17 = llvm.load %arg5 : !llvm.ptr<6> -> i32
    %18 = llvm.mul %arg3, %arg4 : i32
    %19 = llvm.mul %arg2, %18 : i32
    %20 = hivm_regbaseintrins.block_idx
    %21 = llvm.icmp "eq" %19, %4 : i32
    %22 = llvm.sub %19, %0 : i32
    %23 = llvm.sdiv %22, %2  : i32
    %24 = llvm.add %23, %0 : i32
    %25 = llvm.select %21, %4, %24 : i1, i32
    %26 = llvm.mul %20, %25 : i32
    %27 = llvm.add %26, %25 : i32
    %28 = llvm.intr.umin(%27, %19)  : (i32, i32) -> i32
    %29 = hivm_regbaseintrins.thread_id_x
    %30 = llvm.urem %29, %5  : i32
    %31 = llvm.udiv %29, %5  : i32
    %32 = llvm.shl %30, %4 : i32
    %33 = llvm.or %4, %32  : i32
    %34 = llvm.shl %31, %6 : i32
    %35 = llvm.or %33, %34  : i32
    %36 = llvm.and %35, %7  : i32
    %37 = llvm.shl %36, %1 : i32
    %38 = llvm.or %37, %4  : i32
    %39 = llvm.xor %4, %38  : i32
    %40 = llvm.xor %39, %4  : i32
    %41 = llvm.xor %39, %0  : i32
    %42 = llvm.xor %39, %1  : i32
    %43 = llvm.xor %39, %8  : i32
    %44 = llvm.xor %39, %9  : i32
    %45 = llvm.xor %39, %10  : i32
    %46 = llvm.xor %39, %11  : i32
    %47 = llvm.xor %39, %12  : i32
    %48 = llvm.add %40, %16 : i32
    %49 = llvm.add %41, %16 : i32
    %50 = llvm.add %42, %16 : i32
    %51 = llvm.add %43, %16 : i32
    %52 = llvm.add %44, %16 : i32
    %53 = llvm.add %45, %16 : i32
    %54 = llvm.add %46, %16 : i32
    %55 = llvm.add %47, %16 : i32
    llvm.br ^bb1(%26 : i32)
  ^bb1(%56: i32):  // 2 preds: ^bb0, ^bb6
    %57 = llvm.icmp "slt" %56, %28 : i32
    llvm.cond_br %57, ^bb2, ^bb7
  ^bb2:  // pred: ^bb1
    %58 = llvm.getelementptr %arg5[16] : (!llvm.ptr<6>) -> !llvm.ptr<6>, i8
    %59 = llvm.load %58 : !llvm.ptr<6> -> i32
    %60 = llvm.call @_mlir_ciface_simt_umulhi_uint32_t(%56, %59) : (i32, i32) -> i32
    %61 = llvm.add %60, %56 : i32
    %62 = llvm.load %arg5 : !llvm.ptr<6> -> i32
    %63 = llvm.lshr %61, %62  : i32
    %64 = llvm.mul %63, %arg2 : i32
    %65 = llvm.sub %56, %64 : i32
    %66 = llvm.mul %65, %3 : i32
    %67 = llvm.add %66, %48 : i32
    %68 = llvm.add %66, %49 : i32
    %69 = llvm.add %66, %50 : i32
    %70 = llvm.add %66, %51 : i32
    %71 = llvm.add %66, %52 : i32
    %72 = llvm.add %66, %53 : i32
    %73 = llvm.add %66, %54 : i32
    %74 = llvm.add %66, %55 : i32
    %75 = llvm.add %67, %0 : i32
    %76 = llvm.add %68, %0 : i32
    %77 = llvm.add %69, %0 : i32
    %78 = llvm.add %70, %0 : i32
    %79 = llvm.add %71, %0 : i32
    %80 = llvm.add %72, %0 : i32
    %81 = llvm.add %73, %0 : i32
    %82 = llvm.add %74, %0 : i32
    %83 = llvm.sitofp %75 : i32 to f32
    %84 = llvm.sitofp %76 : i32 to f32
    %85 = llvm.sitofp %77 : i32 to f32
    %86 = llvm.sitofp %78 : i32 to f32
    %87 = llvm.sitofp %79 : i32 to f32
    %88 = llvm.sitofp %80 : i32 to f32
    %89 = llvm.sitofp %81 : i32 to f32
    %90 = llvm.sitofp %82 : i32 to f32
    hivm_regbaseintrins.sync_threads
    %91 = llvm.mul %65, %1 : i32
    %92 = llvm.getelementptr %arg1[%91] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, i64
    %93 = hivm_regbaseintrins.clock64
    %94 = llvm.insertelement %93, %13[%4 : i32] : vector<1xi64>
    %95 = llvm.and %30, %14  : i32
    %96 = llvm.icmp "eq" %95, %4 : i32
    %97 = llvm.and %31, %14  : i32
    %98 = llvm.icmp "eq" %97, %4 : i32
    %99 = llvm.and %96, %98  : i1
    %100 = llvm.and %4, %14  : i32
    %101 = llvm.icmp "eq" %100, %4 : i32
    %102 = llvm.and %99, %101  : i1
    cf.cond_br %102, ^bb3, ^bb4
  ^bb3:  // pred: ^bb2
    llvm.store %94, %92 : vector<1xi64>, !llvm.ptr<1>
    cf.br ^bb4
  ^bb4:  // 2 preds: ^bb2, ^bb3
    %103 = llvm.getelementptr %arg0[%67] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, f32
    %104 = llvm.bitcast %83 : f32 to i32
    %105 = llvm.insertelement %104, %15[%4 : i32] : vector<4xi32>
    %106 = llvm.bitcast %84 : f32 to i32
    %107 = llvm.insertelement %106, %105[%0 : i32] : vector<4xi32>
    %108 = llvm.bitcast %85 : f32 to i32
    %109 = llvm.insertelement %108, %107[%1 : i32] : vector<4xi32>
    %110 = llvm.bitcast %86 : f32 to i32
    %111 = llvm.insertelement %110, %109[%8 : i32] : vector<4xi32>
    %112 = llvm.mlir.undef : vector<2xi32>
    %113 = llvm.mlir.constant(0 : i32) : i32
    %114 = llvm.mlir.constant(0 : i32) : i32
    %115 = llvm.extractelement %111[%114 : i32] : vector<4xi32>
    %116 = llvm.insertelement %115, %112[%113 : i32] : vector<2xi32>
    %117 = llvm.mlir.constant(1 : i32) : i32
    %118 = llvm.mlir.constant(1 : i32) : i32
    %119 = llvm.extractelement %111[%118 : i32] : vector<4xi32>
    %120 = llvm.insertelement %119, %116[%117 : i32] : vector<2xi32>
    llvm.store %120, %103 : vector<2xi32>, !llvm.ptr<1>
    %121 = llvm.mlir.undef : vector<2xi32>
    %122 = llvm.getelementptr %103[2] : (!llvm.ptr<1>) -> !llvm.ptr<1>, i32
    %123 = llvm.mlir.constant(0 : i32) : i32
    %124 = llvm.mlir.constant(2 : i32) : i32
    %125 = llvm.extractelement %111[%124 : i32] : vector<4xi32>
    %126 = llvm.insertelement %125, %121[%123 : i32] : vector<2xi32>
    %127 = llvm.mlir.constant(1 : i32) : i32
    %128 = llvm.mlir.constant(3 : i32) : i32
    %129 = llvm.extractelement %111[%128 : i32] : vector<4xi32>
    %130 = llvm.insertelement %129, %126[%127 : i32] : vector<2xi32>
    llvm.store %130, %122 : vector<2xi32>, !llvm.ptr<1>
    %131 = llvm.getelementptr %arg0[%71] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, f32
    %132 = llvm.bitcast %87 : f32 to i32
    %133 = llvm.insertelement %132, %15[%4 : i32] : vector<4xi32>
    %134 = llvm.bitcast %88 : f32 to i32
    %135 = llvm.insertelement %134, %133[%0 : i32] : vector<4xi32>
    %136 = llvm.bitcast %89 : f32 to i32
    %137 = llvm.insertelement %136, %135[%1 : i32] : vector<4xi32>
    %138 = llvm.bitcast %90 : f32 to i32
    %139 = llvm.insertelement %138, %137[%8 : i32] : vector<4xi32>
    %140 = llvm.mlir.undef : vector<2xi32>
    %141 = llvm.mlir.constant(0 : i32) : i32
    %142 = llvm.mlir.constant(0 : i32) : i32
    %143 = llvm.extractelement %139[%142 : i32] : vector<4xi32>
    %144 = llvm.insertelement %143, %140[%141 : i32] : vector<2xi32>
    %145 = llvm.mlir.constant(1 : i32) : i32
    %146 = llvm.mlir.constant(1 : i32) : i32
    %147 = llvm.extractelement %139[%146 : i32] : vector<4xi32>
    %148 = llvm.insertelement %147, %144[%145 : i32] : vector<2xi32>
    llvm.store %148, %131 : vector<2xi32>, !llvm.ptr<1>
    %149 = llvm.mlir.undef : vector<2xi32>
    %150 = llvm.getelementptr %131[2] : (!llvm.ptr<1>) -> !llvm.ptr<1>, i32
    %151 = llvm.mlir.constant(0 : i32) : i32
    %152 = llvm.mlir.constant(2 : i32) : i32
    %153 = llvm.extractelement %139[%152 : i32] : vector<4xi32>
    %154 = llvm.insertelement %153, %149[%151 : i32] : vector<2xi32>
    %155 = llvm.mlir.constant(1 : i32) : i32
    %156 = llvm.mlir.constant(3 : i32) : i32
    %157 = llvm.extractelement %139[%156 : i32] : vector<4xi32>
    %158 = llvm.insertelement %157, %154[%155 : i32] : vector<2xi32>
    llvm.store %158, %150 : vector<2xi32>, !llvm.ptr<1>
    hivm_regbaseintrins.sync_threads
    %159 = llvm.getelementptr %92[1] : (!llvm.ptr<1>) -> !llvm.ptr<1>, i64
    %160 = hivm_regbaseintrins.clock64
    %161 = llvm.insertelement %160, %13[%4 : i32] : vector<1xi64>
    cf.cond_br %102, ^bb5, ^bb6
  ^bb5:  // pred: ^bb4
    llvm.store %161, %159 : vector<1xi64>, !llvm.ptr<1>
    cf.br ^bb6
  ^bb6:  // 2 preds: ^bb4, ^bb5
    %162 = llvm.add %56, %0 : i32
    llvm.br ^bb1(%162 : i32)
  ^bb7:  // pred: ^bb1
    llvm.return
  }
}
