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
    %3 = llvm.mlir.constant(8192 : i32) : i32
    %4 = llvm.mlir.constant(0 : i32) : i32
    %5 = llvm.mlir.constant(32 : i32) : i32
    %6 = llvm.mlir.constant(5 : i32) : i32
    %7 = llvm.mlir.constant(511 : i32) : i32
    %8 = llvm.mlir.constant(3 : i32) : i32
    %9 = llvm.mlir.constant(4 : i32) : i32
    %10 = llvm.mlir.constant(6 : i32) : i32
    %11 = llvm.mlir.constant(7 : i32) : i32
    %12 = llvm.mlir.constant(4096 : i32) : i32
    %13 = llvm.mlir.constant(4097 : i32) : i32
    %14 = llvm.mlir.constant(4098 : i32) : i32
    %15 = llvm.mlir.constant(4099 : i32) : i32
    %16 = llvm.mlir.constant(4100 : i32) : i32
    %17 = llvm.mlir.constant(4101 : i32) : i32
    %18 = llvm.mlir.constant(4102 : i32) : i32
    %19 = llvm.mlir.constant(4103 : i32) : i32
    %20 = llvm.mlir.undef : vector<1xi64>
    %21 = llvm.mlir.constant(-1 : i32) : i32
    %22 = llvm.mlir.undef : vector<4xi32>
    %23 = llvm.mlir.undef : vector<2xbf16>
    %24 = llvm.mlir.constant(0 : index) : i32
    %25 = llvm.load %arg5 : !llvm.ptr<6> -> i32
    %26 = llvm.mul %arg3, %arg4 : i32
    %27 = llvm.mul %arg2, %26 : i32
    %28 = hivm_regbaseintrins.block_idx
    %29 = llvm.icmp "eq" %27, %4 : i32
    %30 = llvm.sub %27, %0 : i32
    %31 = llvm.sdiv %30, %2  : i32
    %32 = llvm.add %31, %0 : i32
    %33 = llvm.select %29, %4, %32 : i1, i32
    %34 = llvm.mul %28, %33 : i32
    %35 = llvm.add %34, %33 : i32
    %36 = llvm.intr.umin(%35, %27)  : (i32, i32) -> i32
    %37 = hivm_regbaseintrins.thread_id_x
    %38 = llvm.urem %37, %5  : i32
    %39 = llvm.udiv %37, %5  : i32
    %40 = llvm.shl %38, %4 : i32
    %41 = llvm.or %4, %40  : i32
    %42 = llvm.shl %39, %6 : i32
    %43 = llvm.or %41, %42  : i32
    %44 = llvm.and %43, %7  : i32
    %45 = llvm.shl %44, %8 : i32
    %46 = llvm.or %45, %4  : i32
    %47 = llvm.xor %4, %46  : i32
    %48 = llvm.xor %47, %4  : i32
    %49 = llvm.xor %47, %0  : i32
    %50 = llvm.xor %47, %1  : i32
    %51 = llvm.xor %47, %8  : i32
    %52 = llvm.xor %47, %9  : i32
    %53 = llvm.xor %47, %6  : i32
    %54 = llvm.xor %47, %10  : i32
    %55 = llvm.xor %47, %11  : i32
    %56 = llvm.xor %47, %12  : i32
    %57 = llvm.xor %47, %13  : i32
    %58 = llvm.xor %47, %14  : i32
    %59 = llvm.xor %47, %15  : i32
    %60 = llvm.xor %47, %16  : i32
    %61 = llvm.xor %47, %17  : i32
    %62 = llvm.xor %47, %18  : i32
    %63 = llvm.xor %47, %19  : i32
    %64 = llvm.add %48, %24 : i32
    %65 = llvm.add %49, %24 : i32
    %66 = llvm.add %50, %24 : i32
    %67 = llvm.add %51, %24 : i32
    %68 = llvm.add %52, %24 : i32
    %69 = llvm.add %53, %24 : i32
    %70 = llvm.add %54, %24 : i32
    %71 = llvm.add %55, %24 : i32
    %72 = llvm.add %56, %24 : i32
    %73 = llvm.add %57, %24 : i32
    %74 = llvm.add %58, %24 : i32
    %75 = llvm.add %59, %24 : i32
    %76 = llvm.add %60, %24 : i32
    %77 = llvm.add %61, %24 : i32
    %78 = llvm.add %62, %24 : i32
    %79 = llvm.add %63, %24 : i32
    llvm.br ^bb1(%34 : i32)
  ^bb1(%80: i32):  // 2 preds: ^bb0, ^bb6
    %81 = llvm.icmp "slt" %80, %36 : i32
    llvm.cond_br %81, ^bb2, ^bb7
  ^bb2:  // pred: ^bb1
    %82 = llvm.getelementptr %arg5[16] : (!llvm.ptr<6>) -> !llvm.ptr<6>, i8
    %83 = llvm.load %82 : !llvm.ptr<6> -> i32
    %84 = llvm.call @_mlir_ciface_simt_umulhi_uint32_t(%80, %83) : (i32, i32) -> i32
    %85 = llvm.add %84, %80 : i32
    %86 = llvm.load %arg5 : !llvm.ptr<6> -> i32
    %87 = llvm.lshr %85, %86  : i32
    %88 = llvm.mul %87, %arg2 : i32
    %89 = llvm.sub %80, %88 : i32
    %90 = llvm.mul %89, %3 : i32
    %91 = llvm.add %90, %64 : i32
    %92 = llvm.add %90, %65 : i32
    %93 = llvm.add %90, %66 : i32
    %94 = llvm.add %90, %67 : i32
    %95 = llvm.add %90, %68 : i32
    %96 = llvm.add %90, %69 : i32
    %97 = llvm.add %90, %70 : i32
    %98 = llvm.add %90, %71 : i32
    %99 = llvm.add %90, %72 : i32
    %100 = llvm.add %90, %73 : i32
    %101 = llvm.add %90, %74 : i32
    %102 = llvm.add %90, %75 : i32
    %103 = llvm.add %90, %76 : i32
    %104 = llvm.add %90, %77 : i32
    %105 = llvm.add %90, %78 : i32
    %106 = llvm.add %90, %79 : i32
    %107 = llvm.add %91, %0 : i32
    %108 = llvm.add %92, %0 : i32
    %109 = llvm.add %93, %0 : i32
    %110 = llvm.add %94, %0 : i32
    %111 = llvm.add %95, %0 : i32
    %112 = llvm.add %96, %0 : i32
    %113 = llvm.add %97, %0 : i32
    %114 = llvm.add %98, %0 : i32
    %115 = llvm.add %99, %0 : i32
    %116 = llvm.add %100, %0 : i32
    %117 = llvm.add %101, %0 : i32
    %118 = llvm.add %102, %0 : i32
    %119 = llvm.add %103, %0 : i32
    %120 = llvm.add %104, %0 : i32
    %121 = llvm.add %105, %0 : i32
    %122 = llvm.add %106, %0 : i32
    %123 = llvm.sitofp %107 : i32 to bf16
    %124 = llvm.sitofp %108 : i32 to bf16
    %125 = llvm.sitofp %109 : i32 to bf16
    %126 = llvm.sitofp %110 : i32 to bf16
    %127 = llvm.sitofp %111 : i32 to bf16
    %128 = llvm.sitofp %112 : i32 to bf16
    %129 = llvm.sitofp %113 : i32 to bf16
    %130 = llvm.sitofp %114 : i32 to bf16
    %131 = llvm.sitofp %115 : i32 to bf16
    %132 = llvm.sitofp %116 : i32 to bf16
    %133 = llvm.sitofp %117 : i32 to bf16
    %134 = llvm.sitofp %118 : i32 to bf16
    %135 = llvm.sitofp %119 : i32 to bf16
    %136 = llvm.sitofp %120 : i32 to bf16
    %137 = llvm.sitofp %121 : i32 to bf16
    %138 = llvm.sitofp %122 : i32 to bf16
    hivm_regbaseintrins.sync_threads
    %139 = llvm.mul %89, %1 : i32
    %140 = llvm.getelementptr %arg1[%139] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, i64
    %141 = hivm_regbaseintrins.clock64
    %142 = llvm.insertelement %141, %20[%4 : i32] : vector<1xi64>
    %143 = llvm.and %38, %21  : i32
    %144 = llvm.icmp "eq" %143, %4 : i32
    %145 = llvm.and %39, %21  : i32
    %146 = llvm.icmp "eq" %145, %4 : i32
    %147 = llvm.and %144, %146  : i1
    %148 = llvm.and %4, %21  : i32
    %149 = llvm.icmp "eq" %148, %4 : i32
    %150 = llvm.and %147, %149  : i1
    cf.cond_br %150, ^bb3, ^bb4
  ^bb3:  // pred: ^bb2
    llvm.store %142, %140 : vector<1xi64>, !llvm.ptr<1>
    cf.br ^bb4
  ^bb4:  // 2 preds: ^bb2, ^bb3
    %151 = llvm.getelementptr %arg0[%91] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, bf16
    %152 = llvm.insertelement %123, %23[%4 : i32] : vector<2xbf16>
    %153 = llvm.insertelement %124, %152[%0 : i32] : vector<2xbf16>
    %154 = llvm.bitcast %153 : vector<2xbf16> to i32
    %155 = llvm.insertelement %154, %22[%4 : i32] : vector<4xi32>
    %156 = llvm.insertelement %125, %23[%4 : i32] : vector<2xbf16>
    %157 = llvm.insertelement %126, %156[%0 : i32] : vector<2xbf16>
    %158 = llvm.bitcast %157 : vector<2xbf16> to i32
    %159 = llvm.insertelement %158, %155[%0 : i32] : vector<4xi32>
    %160 = llvm.insertelement %127, %23[%4 : i32] : vector<2xbf16>
    %161 = llvm.insertelement %128, %160[%0 : i32] : vector<2xbf16>
    %162 = llvm.bitcast %161 : vector<2xbf16> to i32
    %163 = llvm.insertelement %162, %159[%1 : i32] : vector<4xi32>
    %164 = llvm.insertelement %129, %23[%4 : i32] : vector<2xbf16>
    %165 = llvm.insertelement %130, %164[%0 : i32] : vector<2xbf16>
    %166 = llvm.bitcast %165 : vector<2xbf16> to i32
    %167 = llvm.insertelement %166, %163[%8 : i32] : vector<4xi32>
    %168 = llvm.mlir.undef : vector<2xi32>
    %169 = llvm.mlir.constant(0 : i32) : i32
    %170 = llvm.mlir.constant(0 : i32) : i32
    %171 = llvm.extractelement %167[%170 : i32] : vector<4xi32>
    %172 = llvm.insertelement %171, %168[%169 : i32] : vector<2xi32>
    %173 = llvm.mlir.constant(1 : i32) : i32
    %174 = llvm.mlir.constant(1 : i32) : i32
    %175 = llvm.extractelement %167[%174 : i32] : vector<4xi32>
    %176 = llvm.insertelement %175, %172[%173 : i32] : vector<2xi32>
    llvm.store %176, %151 : vector<2xi32>, !llvm.ptr<1>
    %177 = llvm.mlir.undef : vector<2xi32>
    %178 = llvm.getelementptr %151[2] : (!llvm.ptr<1>) -> !llvm.ptr<1>, i32
    %179 = llvm.mlir.constant(0 : i32) : i32
    %180 = llvm.mlir.constant(2 : i32) : i32
    %181 = llvm.extractelement %167[%180 : i32] : vector<4xi32>
    %182 = llvm.insertelement %181, %177[%179 : i32] : vector<2xi32>
    %183 = llvm.mlir.constant(1 : i32) : i32
    %184 = llvm.mlir.constant(3 : i32) : i32
    %185 = llvm.extractelement %167[%184 : i32] : vector<4xi32>
    %186 = llvm.insertelement %185, %182[%183 : i32] : vector<2xi32>
    llvm.store %186, %178 : vector<2xi32>, !llvm.ptr<1>
    %187 = llvm.getelementptr %arg0[%99] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, bf16
    %188 = llvm.insertelement %131, %23[%4 : i32] : vector<2xbf16>
    %189 = llvm.insertelement %132, %188[%0 : i32] : vector<2xbf16>
    %190 = llvm.bitcast %189 : vector<2xbf16> to i32
    %191 = llvm.insertelement %190, %22[%4 : i32] : vector<4xi32>
    %192 = llvm.insertelement %133, %23[%4 : i32] : vector<2xbf16>
    %193 = llvm.insertelement %134, %192[%0 : i32] : vector<2xbf16>
    %194 = llvm.bitcast %193 : vector<2xbf16> to i32
    %195 = llvm.insertelement %194, %191[%0 : i32] : vector<4xi32>
    %196 = llvm.insertelement %135, %23[%4 : i32] : vector<2xbf16>
    %197 = llvm.insertelement %136, %196[%0 : i32] : vector<2xbf16>
    %198 = llvm.bitcast %197 : vector<2xbf16> to i32
    %199 = llvm.insertelement %198, %195[%1 : i32] : vector<4xi32>
    %200 = llvm.insertelement %137, %23[%4 : i32] : vector<2xbf16>
    %201 = llvm.insertelement %138, %200[%0 : i32] : vector<2xbf16>
    %202 = llvm.bitcast %201 : vector<2xbf16> to i32
    %203 = llvm.insertelement %202, %199[%8 : i32] : vector<4xi32>
    %204 = llvm.mlir.undef : vector<2xi32>
    %205 = llvm.mlir.constant(0 : i32) : i32
    %206 = llvm.mlir.constant(0 : i32) : i32
    %207 = llvm.extractelement %203[%206 : i32] : vector<4xi32>
    %208 = llvm.insertelement %207, %204[%205 : i32] : vector<2xi32>
    %209 = llvm.mlir.constant(1 : i32) : i32
    %210 = llvm.mlir.constant(1 : i32) : i32
    %211 = llvm.extractelement %203[%210 : i32] : vector<4xi32>
    %212 = llvm.insertelement %211, %208[%209 : i32] : vector<2xi32>
    llvm.store %212, %187 : vector<2xi32>, !llvm.ptr<1>
    %213 = llvm.mlir.undef : vector<2xi32>
    %214 = llvm.getelementptr %187[2] : (!llvm.ptr<1>) -> !llvm.ptr<1>, i32
    %215 = llvm.mlir.constant(0 : i32) : i32
    %216 = llvm.mlir.constant(2 : i32) : i32
    %217 = llvm.extractelement %203[%216 : i32] : vector<4xi32>
    %218 = llvm.insertelement %217, %213[%215 : i32] : vector<2xi32>
    %219 = llvm.mlir.constant(1 : i32) : i32
    %220 = llvm.mlir.constant(3 : i32) : i32
    %221 = llvm.extractelement %203[%220 : i32] : vector<4xi32>
    %222 = llvm.insertelement %221, %218[%219 : i32] : vector<2xi32>
    llvm.store %222, %214 : vector<2xi32>, !llvm.ptr<1>
    hivm_regbaseintrins.sync_threads
    %223 = llvm.getelementptr %140[1] : (!llvm.ptr<1>) -> !llvm.ptr<1>, i64
    %224 = hivm_regbaseintrins.clock64
    %225 = llvm.insertelement %224, %20[%4 : i32] : vector<1xi64>
    cf.cond_br %150, ^bb5, ^bb6
  ^bb5:  // pred: ^bb4
    llvm.store %225, %223 : vector<1xi64>, !llvm.ptr<1>
    cf.br ^bb6
  ^bb6:  // 2 preds: ^bb4, ^bb5
    %226 = llvm.add %80, %0 : i32
    llvm.br ^bb1(%226 : i32)
  ^bb7:  // pred: ^bb1
    llvm.return
  }
}
