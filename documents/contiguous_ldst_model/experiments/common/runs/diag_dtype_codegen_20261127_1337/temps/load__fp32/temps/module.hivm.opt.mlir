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
    %0 = llvm.mlir.constant(4096 : i32) : i32
    %1 = llvm.mlir.constant(2 : i32) : i32
    %2 = llvm.mlir.constant(1 : i32) : i32
    %3 = llvm.mlir.constant(56 : i32) : i32
    %4 = llvm.mlir.constant(0 : i32) : i32
    %5 = llvm.mlir.constant(32 : i32) : i32
    %6 = llvm.mlir.constant(5 : i32) : i32
    %7 = llvm.mlir.constant(511 : i32) : i32
    %8 = llvm.mlir.constant(3 : i32) : i32
    %9 = llvm.mlir.constant(2048 : i32) : i32
    %10 = llvm.mlir.undef : vector<1xi64>
    %11 = llvm.mlir.constant(-1 : i32) : i32
    %12 = llvm.mlir.undef : vector<4xi32>
    %13 = llvm.mlir.constant(0 : index) : i32
    %14 = llvm.load %arg6 : !llvm.ptr<6> -> i32
    %15 = llvm.mul %arg4, %arg5 : i32
    %16 = llvm.mul %arg3, %15 : i32
    %17 = hivm_regbaseintrins.block_idx
    %18 = llvm.icmp "eq" %16, %4 : i32
    %19 = llvm.sub %16, %2 : i32
    %20 = llvm.sdiv %19, %3  : i32
    %21 = llvm.add %20, %2 : i32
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
    %34 = llvm.shl %33, %1 : i32
    %35 = llvm.or %34, %4  : i32
    %36 = llvm.xor %4, %35  : i32
    %37 = llvm.xor %36, %4  : i32
    %38 = llvm.xor %36, %9  : i32
    %39 = llvm.add %37, %13 : i32
    %40 = llvm.add %38, %13 : i32
    llvm.br ^bb1(%23 : i32)
  ^bb1(%41: i32):  // 2 preds: ^bb0, ^bb6
    %42 = llvm.icmp "slt" %41, %25 : i32
    llvm.cond_br %42, ^bb2, ^bb7
  ^bb2:  // pred: ^bb1
    %43 = llvm.getelementptr %arg6[16] : (!llvm.ptr<6>) -> !llvm.ptr<6>, i8
    %44 = llvm.load %43 : !llvm.ptr<6> -> i32
    %45 = llvm.call @_mlir_ciface_simt_umulhi_uint32_t(%41, %44) : (i32, i32) -> i32
    %46 = llvm.add %45, %41 : i32
    %47 = llvm.load %arg6 : !llvm.ptr<6> -> i32
    %48 = llvm.lshr %46, %47  : i32
    %49 = llvm.mul %48, %arg3 : i32
    %50 = llvm.sub %41, %49 : i32
    %51 = llvm.mul %50, %0 : i32
    %52 = llvm.add %51, %39 : i32
    %53 = llvm.add %51, %40 : i32
    hivm_regbaseintrins.sync_threads
    %54 = llvm.mul %50, %1 : i32
    %55 = llvm.getelementptr %arg2[%54] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, i64
    %56 = hivm_regbaseintrins.clock64
    %57 = llvm.insertelement %56, %10[%4 : i32] : vector<1xi64>
    %58 = llvm.and %27, %11  : i32
    %59 = llvm.icmp "eq" %58, %4 : i32
    %60 = llvm.and %28, %11  : i32
    %61 = llvm.icmp "eq" %60, %4 : i32
    %62 = llvm.and %59, %61  : i1
    %63 = llvm.and %4, %11  : i32
    %64 = llvm.icmp "eq" %63, %4 : i32
    %65 = llvm.and %62, %64  : i1
    cf.cond_br %65, ^bb3, ^bb4
  ^bb3:  // pred: ^bb2
    llvm.store %57, %55 : vector<1xi64>, !llvm.ptr<1>
    cf.br ^bb4
  ^bb4:  // 2 preds: ^bb2, ^bb3
    %66 = llvm.getelementptr %arg0[%52] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, f32
    %67 = llvm.getelementptr %arg0[%53] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, f32
    %68 = llvm.mlir.undef : vector<4xf32>
    %69 = llvm.load %66 : !llvm.ptr<1> -> vector<2xf32>
    %70 = llvm.mlir.constant(0 : i32) : i32
    %71 = llvm.extractelement %69[%70 : i32] : vector<2xf32>
    %72 = llvm.mlir.constant(0 : i32) : i32
    %73 = llvm.insertelement %71, %68[%72 : i32] : vector<4xf32>
    %74 = llvm.mlir.constant(1 : i32) : i32
    %75 = llvm.extractelement %69[%74 : i32] : vector<2xf32>
    %76 = llvm.mlir.constant(1 : i32) : i32
    %77 = llvm.insertelement %75, %73[%76 : i32] : vector<4xf32>
    %78 = llvm.getelementptr %66[2] : (!llvm.ptr<1>) -> !llvm.ptr<1>, f32
    %79 = llvm.load %78 : !llvm.ptr<1> -> vector<2xf32>
    %80 = llvm.mlir.constant(0 : i32) : i32
    %81 = llvm.extractelement %79[%80 : i32] : vector<2xf32>
    %82 = llvm.mlir.constant(2 : i32) : i32
    %83 = llvm.insertelement %81, %77[%82 : i32] : vector<4xf32>
    %84 = llvm.mlir.constant(1 : i32) : i32
    %85 = llvm.extractelement %79[%84 : i32] : vector<2xf32>
    %86 = llvm.mlir.constant(3 : i32) : i32
    %87 = llvm.insertelement %85, %83[%86 : i32] : vector<4xf32>
    %88 = llvm.extractelement %87[%4 : i32] : vector<4xf32>
    %89 = llvm.extractelement %87[%2 : i32] : vector<4xf32>
    %90 = llvm.extractelement %87[%1 : i32] : vector<4xf32>
    %91 = llvm.extractelement %87[%8 : i32] : vector<4xf32>
    %92 = llvm.mlir.undef : vector<4xf32>
    %93 = llvm.load %67 : !llvm.ptr<1> -> vector<2xf32>
    %94 = llvm.mlir.constant(0 : i32) : i32
    %95 = llvm.extractelement %93[%94 : i32] : vector<2xf32>
    %96 = llvm.mlir.constant(0 : i32) : i32
    %97 = llvm.insertelement %95, %92[%96 : i32] : vector<4xf32>
    %98 = llvm.mlir.constant(1 : i32) : i32
    %99 = llvm.extractelement %93[%98 : i32] : vector<2xf32>
    %100 = llvm.mlir.constant(1 : i32) : i32
    %101 = llvm.insertelement %99, %97[%100 : i32] : vector<4xf32>
    %102 = llvm.getelementptr %67[2] : (!llvm.ptr<1>) -> !llvm.ptr<1>, f32
    %103 = llvm.load %102 : !llvm.ptr<1> -> vector<2xf32>
    %104 = llvm.mlir.constant(0 : i32) : i32
    %105 = llvm.extractelement %103[%104 : i32] : vector<2xf32>
    %106 = llvm.mlir.constant(2 : i32) : i32
    %107 = llvm.insertelement %105, %101[%106 : i32] : vector<4xf32>
    %108 = llvm.mlir.constant(1 : i32) : i32
    %109 = llvm.extractelement %103[%108 : i32] : vector<2xf32>
    %110 = llvm.mlir.constant(3 : i32) : i32
    %111 = llvm.insertelement %109, %107[%110 : i32] : vector<4xf32>
    %112 = llvm.extractelement %111[%4 : i32] : vector<4xf32>
    %113 = llvm.extractelement %111[%2 : i32] : vector<4xf32>
    %114 = llvm.extractelement %111[%1 : i32] : vector<4xf32>
    %115 = llvm.extractelement %111[%8 : i32] : vector<4xf32>
    hivm_regbaseintrins.sync_threads
    %116 = llvm.getelementptr %arg1[%52] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, f32
    %117 = llvm.bitcast %88 : f32 to i32
    %118 = llvm.insertelement %117, %12[%4 : i32] : vector<4xi32>
    %119 = llvm.bitcast %89 : f32 to i32
    %120 = llvm.insertelement %119, %118[%2 : i32] : vector<4xi32>
    %121 = llvm.bitcast %90 : f32 to i32
    %122 = llvm.insertelement %121, %120[%1 : i32] : vector<4xi32>
    %123 = llvm.bitcast %91 : f32 to i32
    %124 = llvm.insertelement %123, %122[%8 : i32] : vector<4xi32>
    %125 = llvm.mlir.undef : vector<2xi32>
    %126 = llvm.mlir.constant(0 : i32) : i32
    %127 = llvm.mlir.constant(0 : i32) : i32
    %128 = llvm.extractelement %124[%127 : i32] : vector<4xi32>
    %129 = llvm.insertelement %128, %125[%126 : i32] : vector<2xi32>
    %130 = llvm.mlir.constant(1 : i32) : i32
    %131 = llvm.mlir.constant(1 : i32) : i32
    %132 = llvm.extractelement %124[%131 : i32] : vector<4xi32>
    %133 = llvm.insertelement %132, %129[%130 : i32] : vector<2xi32>
    llvm.store %133, %116 : vector<2xi32>, !llvm.ptr<1>
    %134 = llvm.mlir.undef : vector<2xi32>
    %135 = llvm.getelementptr %116[2] : (!llvm.ptr<1>) -> !llvm.ptr<1>, i32
    %136 = llvm.mlir.constant(0 : i32) : i32
    %137 = llvm.mlir.constant(2 : i32) : i32
    %138 = llvm.extractelement %124[%137 : i32] : vector<4xi32>
    %139 = llvm.insertelement %138, %134[%136 : i32] : vector<2xi32>
    %140 = llvm.mlir.constant(1 : i32) : i32
    %141 = llvm.mlir.constant(3 : i32) : i32
    %142 = llvm.extractelement %124[%141 : i32] : vector<4xi32>
    %143 = llvm.insertelement %142, %139[%140 : i32] : vector<2xi32>
    llvm.store %143, %135 : vector<2xi32>, !llvm.ptr<1>
    %144 = llvm.getelementptr %arg1[%53] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, f32
    %145 = llvm.bitcast %112 : f32 to i32
    %146 = llvm.insertelement %145, %12[%4 : i32] : vector<4xi32>
    %147 = llvm.bitcast %113 : f32 to i32
    %148 = llvm.insertelement %147, %146[%2 : i32] : vector<4xi32>
    %149 = llvm.bitcast %114 : f32 to i32
    %150 = llvm.insertelement %149, %148[%1 : i32] : vector<4xi32>
    %151 = llvm.bitcast %115 : f32 to i32
    %152 = llvm.insertelement %151, %150[%8 : i32] : vector<4xi32>
    %153 = llvm.mlir.undef : vector<2xi32>
    %154 = llvm.mlir.constant(0 : i32) : i32
    %155 = llvm.mlir.constant(0 : i32) : i32
    %156 = llvm.extractelement %152[%155 : i32] : vector<4xi32>
    %157 = llvm.insertelement %156, %153[%154 : i32] : vector<2xi32>
    %158 = llvm.mlir.constant(1 : i32) : i32
    %159 = llvm.mlir.constant(1 : i32) : i32
    %160 = llvm.extractelement %152[%159 : i32] : vector<4xi32>
    %161 = llvm.insertelement %160, %157[%158 : i32] : vector<2xi32>
    llvm.store %161, %144 : vector<2xi32>, !llvm.ptr<1>
    %162 = llvm.mlir.undef : vector<2xi32>
    %163 = llvm.getelementptr %144[2] : (!llvm.ptr<1>) -> !llvm.ptr<1>, i32
    %164 = llvm.mlir.constant(0 : i32) : i32
    %165 = llvm.mlir.constant(2 : i32) : i32
    %166 = llvm.extractelement %152[%165 : i32] : vector<4xi32>
    %167 = llvm.insertelement %166, %162[%164 : i32] : vector<2xi32>
    %168 = llvm.mlir.constant(1 : i32) : i32
    %169 = llvm.mlir.constant(3 : i32) : i32
    %170 = llvm.extractelement %152[%169 : i32] : vector<4xi32>
    %171 = llvm.insertelement %170, %167[%168 : i32] : vector<2xi32>
    llvm.store %171, %163 : vector<2xi32>, !llvm.ptr<1>
    %172 = llvm.getelementptr %55[1] : (!llvm.ptr<1>) -> !llvm.ptr<1>, i64
    %173 = hivm_regbaseintrins.clock64
    %174 = llvm.insertelement %173, %10[%4 : i32] : vector<1xi64>
    cf.cond_br %65, ^bb5, ^bb6
  ^bb5:  // pred: ^bb4
    llvm.store %174, %172 : vector<1xi64>, !llvm.ptr<1>
    cf.br ^bb6
  ^bb6:  // 2 preds: ^bb4, ^bb5
    %175 = llvm.add %41, %2 : i32
    llvm.br ^bb1(%175 : i32)
  ^bb7:  // pred: ^bb1
    llvm.return
  }
}
