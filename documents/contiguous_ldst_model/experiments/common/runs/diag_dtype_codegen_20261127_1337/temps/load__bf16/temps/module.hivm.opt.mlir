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
    %0 = llvm.mlir.constant(8192 : i32) : i32
    %1 = llvm.mlir.constant(2 : i32) : i32
    %2 = llvm.mlir.constant(1 : i32) : i32
    %3 = llvm.mlir.constant(56 : i32) : i32
    %4 = llvm.mlir.constant(0 : i32) : i32
    %5 = llvm.mlir.constant(32 : i32) : i32
    %6 = llvm.mlir.constant(5 : i32) : i32
    %7 = llvm.mlir.constant(511 : i32) : i32
    %8 = llvm.mlir.constant(3 : i32) : i32
    %9 = llvm.mlir.constant(4 : i32) : i32
    %10 = llvm.mlir.constant(6 : i32) : i32
    %11 = llvm.mlir.constant(7 : i32) : i32
    %12 = llvm.mlir.constant(4096 : i32) : i32
    %13 = llvm.mlir.undef : vector<1xi64>
    %14 = llvm.mlir.constant(-1 : i32) : i32
    %15 = llvm.mlir.undef : vector<4xi32>
    %16 = llvm.mlir.undef : vector<2xbf16>
    %17 = llvm.mlir.constant(0 : index) : i32
    %18 = llvm.load %arg6 : !llvm.ptr<6> -> i32
    %19 = llvm.mul %arg4, %arg5 : i32
    %20 = llvm.mul %arg3, %19 : i32
    %21 = hivm_regbaseintrins.block_idx
    %22 = llvm.icmp "eq" %20, %4 : i32
    %23 = llvm.sub %20, %2 : i32
    %24 = llvm.sdiv %23, %3  : i32
    %25 = llvm.add %24, %2 : i32
    %26 = llvm.select %22, %4, %25 : i1, i32
    %27 = llvm.mul %21, %26 : i32
    %28 = llvm.add %27, %26 : i32
    %29 = llvm.intr.umin(%28, %20)  : (i32, i32) -> i32
    %30 = hivm_regbaseintrins.thread_id_x
    %31 = llvm.urem %30, %5  : i32
    %32 = llvm.udiv %30, %5  : i32
    %33 = llvm.shl %31, %4 : i32
    %34 = llvm.or %4, %33  : i32
    %35 = llvm.shl %32, %6 : i32
    %36 = llvm.or %34, %35  : i32
    %37 = llvm.and %36, %7  : i32
    %38 = llvm.shl %37, %8 : i32
    %39 = llvm.or %38, %4  : i32
    %40 = llvm.xor %4, %39  : i32
    %41 = llvm.xor %40, %4  : i32
    %42 = llvm.xor %40, %12  : i32
    %43 = llvm.add %41, %17 : i32
    %44 = llvm.add %42, %17 : i32
    llvm.br ^bb1(%27 : i32)
  ^bb1(%45: i32):  // 2 preds: ^bb0, ^bb6
    %46 = llvm.icmp "slt" %45, %29 : i32
    llvm.cond_br %46, ^bb2, ^bb7
  ^bb2:  // pred: ^bb1
    %47 = llvm.getelementptr %arg6[16] : (!llvm.ptr<6>) -> !llvm.ptr<6>, i8
    %48 = llvm.load %47 : !llvm.ptr<6> -> i32
    %49 = llvm.call @_mlir_ciface_simt_umulhi_uint32_t(%45, %48) : (i32, i32) -> i32
    %50 = llvm.add %49, %45 : i32
    %51 = llvm.load %arg6 : !llvm.ptr<6> -> i32
    %52 = llvm.lshr %50, %51  : i32
    %53 = llvm.mul %52, %arg3 : i32
    %54 = llvm.sub %45, %53 : i32
    %55 = llvm.mul %54, %0 : i32
    %56 = llvm.add %55, %43 : i32
    %57 = llvm.add %55, %44 : i32
    hivm_regbaseintrins.sync_threads
    %58 = llvm.mul %54, %1 : i32
    %59 = llvm.getelementptr %arg2[%58] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, i64
    %60 = hivm_regbaseintrins.clock64
    %61 = llvm.insertelement %60, %13[%4 : i32] : vector<1xi64>
    %62 = llvm.and %31, %14  : i32
    %63 = llvm.icmp "eq" %62, %4 : i32
    %64 = llvm.and %32, %14  : i32
    %65 = llvm.icmp "eq" %64, %4 : i32
    %66 = llvm.and %63, %65  : i1
    %67 = llvm.and %4, %14  : i32
    %68 = llvm.icmp "eq" %67, %4 : i32
    %69 = llvm.and %66, %68  : i1
    cf.cond_br %69, ^bb3, ^bb4
  ^bb3:  // pred: ^bb2
    llvm.store %61, %59 : vector<1xi64>, !llvm.ptr<1>
    cf.br ^bb4
  ^bb4:  // 2 preds: ^bb2, ^bb3
    %70 = llvm.getelementptr %arg0[%56] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, bf16
    %71 = llvm.getelementptr %arg0[%57] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, bf16
    %72 = llvm.mlir.undef : vector<8xbf16>
    %73 = llvm.load %70 : !llvm.ptr<1> -> vector<4xbf16>
    %74 = llvm.mlir.constant(0 : i32) : i32
    %75 = llvm.extractelement %73[%74 : i32] : vector<4xbf16>
    %76 = llvm.mlir.constant(0 : i32) : i32
    %77 = llvm.insertelement %75, %72[%76 : i32] : vector<8xbf16>
    %78 = llvm.mlir.constant(1 : i32) : i32
    %79 = llvm.extractelement %73[%78 : i32] : vector<4xbf16>
    %80 = llvm.mlir.constant(1 : i32) : i32
    %81 = llvm.insertelement %79, %77[%80 : i32] : vector<8xbf16>
    %82 = llvm.mlir.constant(2 : i32) : i32
    %83 = llvm.extractelement %73[%82 : i32] : vector<4xbf16>
    %84 = llvm.mlir.constant(2 : i32) : i32
    %85 = llvm.insertelement %83, %81[%84 : i32] : vector<8xbf16>
    %86 = llvm.mlir.constant(3 : i32) : i32
    %87 = llvm.extractelement %73[%86 : i32] : vector<4xbf16>
    %88 = llvm.mlir.constant(3 : i32) : i32
    %89 = llvm.insertelement %87, %85[%88 : i32] : vector<8xbf16>
    %90 = llvm.getelementptr %70[4] : (!llvm.ptr<1>) -> !llvm.ptr<1>, bf16
    %91 = llvm.load %90 : !llvm.ptr<1> -> vector<4xbf16>
    %92 = llvm.mlir.constant(0 : i32) : i32
    %93 = llvm.extractelement %91[%92 : i32] : vector<4xbf16>
    %94 = llvm.mlir.constant(4 : i32) : i32
    %95 = llvm.insertelement %93, %89[%94 : i32] : vector<8xbf16>
    %96 = llvm.mlir.constant(1 : i32) : i32
    %97 = llvm.extractelement %91[%96 : i32] : vector<4xbf16>
    %98 = llvm.mlir.constant(5 : i32) : i32
    %99 = llvm.insertelement %97, %95[%98 : i32] : vector<8xbf16>
    %100 = llvm.mlir.constant(2 : i32) : i32
    %101 = llvm.extractelement %91[%100 : i32] : vector<4xbf16>
    %102 = llvm.mlir.constant(6 : i32) : i32
    %103 = llvm.insertelement %101, %99[%102 : i32] : vector<8xbf16>
    %104 = llvm.mlir.constant(3 : i32) : i32
    %105 = llvm.extractelement %91[%104 : i32] : vector<4xbf16>
    %106 = llvm.mlir.constant(7 : i32) : i32
    %107 = llvm.insertelement %105, %103[%106 : i32] : vector<8xbf16>
    %108 = llvm.extractelement %107[%4 : i32] : vector<8xbf16>
    %109 = llvm.extractelement %107[%2 : i32] : vector<8xbf16>
    %110 = llvm.extractelement %107[%1 : i32] : vector<8xbf16>
    %111 = llvm.extractelement %107[%8 : i32] : vector<8xbf16>
    %112 = llvm.extractelement %107[%9 : i32] : vector<8xbf16>
    %113 = llvm.extractelement %107[%6 : i32] : vector<8xbf16>
    %114 = llvm.extractelement %107[%10 : i32] : vector<8xbf16>
    %115 = llvm.extractelement %107[%11 : i32] : vector<8xbf16>
    %116 = llvm.mlir.undef : vector<8xbf16>
    %117 = llvm.load %71 : !llvm.ptr<1> -> vector<4xbf16>
    %118 = llvm.mlir.constant(0 : i32) : i32
    %119 = llvm.extractelement %117[%118 : i32] : vector<4xbf16>
    %120 = llvm.mlir.constant(0 : i32) : i32
    %121 = llvm.insertelement %119, %116[%120 : i32] : vector<8xbf16>
    %122 = llvm.mlir.constant(1 : i32) : i32
    %123 = llvm.extractelement %117[%122 : i32] : vector<4xbf16>
    %124 = llvm.mlir.constant(1 : i32) : i32
    %125 = llvm.insertelement %123, %121[%124 : i32] : vector<8xbf16>
    %126 = llvm.mlir.constant(2 : i32) : i32
    %127 = llvm.extractelement %117[%126 : i32] : vector<4xbf16>
    %128 = llvm.mlir.constant(2 : i32) : i32
    %129 = llvm.insertelement %127, %125[%128 : i32] : vector<8xbf16>
    %130 = llvm.mlir.constant(3 : i32) : i32
    %131 = llvm.extractelement %117[%130 : i32] : vector<4xbf16>
    %132 = llvm.mlir.constant(3 : i32) : i32
    %133 = llvm.insertelement %131, %129[%132 : i32] : vector<8xbf16>
    %134 = llvm.getelementptr %71[4] : (!llvm.ptr<1>) -> !llvm.ptr<1>, bf16
    %135 = llvm.load %134 : !llvm.ptr<1> -> vector<4xbf16>
    %136 = llvm.mlir.constant(0 : i32) : i32
    %137 = llvm.extractelement %135[%136 : i32] : vector<4xbf16>
    %138 = llvm.mlir.constant(4 : i32) : i32
    %139 = llvm.insertelement %137, %133[%138 : i32] : vector<8xbf16>
    %140 = llvm.mlir.constant(1 : i32) : i32
    %141 = llvm.extractelement %135[%140 : i32] : vector<4xbf16>
    %142 = llvm.mlir.constant(5 : i32) : i32
    %143 = llvm.insertelement %141, %139[%142 : i32] : vector<8xbf16>
    %144 = llvm.mlir.constant(2 : i32) : i32
    %145 = llvm.extractelement %135[%144 : i32] : vector<4xbf16>
    %146 = llvm.mlir.constant(6 : i32) : i32
    %147 = llvm.insertelement %145, %143[%146 : i32] : vector<8xbf16>
    %148 = llvm.mlir.constant(3 : i32) : i32
    %149 = llvm.extractelement %135[%148 : i32] : vector<4xbf16>
    %150 = llvm.mlir.constant(7 : i32) : i32
    %151 = llvm.insertelement %149, %147[%150 : i32] : vector<8xbf16>
    %152 = llvm.extractelement %151[%4 : i32] : vector<8xbf16>
    %153 = llvm.extractelement %151[%2 : i32] : vector<8xbf16>
    %154 = llvm.extractelement %151[%1 : i32] : vector<8xbf16>
    %155 = llvm.extractelement %151[%8 : i32] : vector<8xbf16>
    %156 = llvm.extractelement %151[%9 : i32] : vector<8xbf16>
    %157 = llvm.extractelement %151[%6 : i32] : vector<8xbf16>
    %158 = llvm.extractelement %151[%10 : i32] : vector<8xbf16>
    %159 = llvm.extractelement %151[%11 : i32] : vector<8xbf16>
    hivm_regbaseintrins.sync_threads
    %160 = llvm.getelementptr %arg1[%56] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, bf16
    %161 = llvm.insertelement %108, %16[%4 : i32] : vector<2xbf16>
    %162 = llvm.insertelement %109, %161[%2 : i32] : vector<2xbf16>
    %163 = llvm.bitcast %162 : vector<2xbf16> to i32
    %164 = llvm.insertelement %163, %15[%4 : i32] : vector<4xi32>
    %165 = llvm.insertelement %110, %16[%4 : i32] : vector<2xbf16>
    %166 = llvm.insertelement %111, %165[%2 : i32] : vector<2xbf16>
    %167 = llvm.bitcast %166 : vector<2xbf16> to i32
    %168 = llvm.insertelement %167, %164[%2 : i32] : vector<4xi32>
    %169 = llvm.insertelement %112, %16[%4 : i32] : vector<2xbf16>
    %170 = llvm.insertelement %113, %169[%2 : i32] : vector<2xbf16>
    %171 = llvm.bitcast %170 : vector<2xbf16> to i32
    %172 = llvm.insertelement %171, %168[%1 : i32] : vector<4xi32>
    %173 = llvm.insertelement %114, %16[%4 : i32] : vector<2xbf16>
    %174 = llvm.insertelement %115, %173[%2 : i32] : vector<2xbf16>
    %175 = llvm.bitcast %174 : vector<2xbf16> to i32
    %176 = llvm.insertelement %175, %172[%8 : i32] : vector<4xi32>
    %177 = llvm.mlir.undef : vector<2xi32>
    %178 = llvm.mlir.constant(0 : i32) : i32
    %179 = llvm.mlir.constant(0 : i32) : i32
    %180 = llvm.extractelement %176[%179 : i32] : vector<4xi32>
    %181 = llvm.insertelement %180, %177[%178 : i32] : vector<2xi32>
    %182 = llvm.mlir.constant(1 : i32) : i32
    %183 = llvm.mlir.constant(1 : i32) : i32
    %184 = llvm.extractelement %176[%183 : i32] : vector<4xi32>
    %185 = llvm.insertelement %184, %181[%182 : i32] : vector<2xi32>
    llvm.store %185, %160 : vector<2xi32>, !llvm.ptr<1>
    %186 = llvm.mlir.undef : vector<2xi32>
    %187 = llvm.getelementptr %160[2] : (!llvm.ptr<1>) -> !llvm.ptr<1>, i32
    %188 = llvm.mlir.constant(0 : i32) : i32
    %189 = llvm.mlir.constant(2 : i32) : i32
    %190 = llvm.extractelement %176[%189 : i32] : vector<4xi32>
    %191 = llvm.insertelement %190, %186[%188 : i32] : vector<2xi32>
    %192 = llvm.mlir.constant(1 : i32) : i32
    %193 = llvm.mlir.constant(3 : i32) : i32
    %194 = llvm.extractelement %176[%193 : i32] : vector<4xi32>
    %195 = llvm.insertelement %194, %191[%192 : i32] : vector<2xi32>
    llvm.store %195, %187 : vector<2xi32>, !llvm.ptr<1>
    %196 = llvm.getelementptr %arg1[%57] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, bf16
    %197 = llvm.insertelement %152, %16[%4 : i32] : vector<2xbf16>
    %198 = llvm.insertelement %153, %197[%2 : i32] : vector<2xbf16>
    %199 = llvm.bitcast %198 : vector<2xbf16> to i32
    %200 = llvm.insertelement %199, %15[%4 : i32] : vector<4xi32>
    %201 = llvm.insertelement %154, %16[%4 : i32] : vector<2xbf16>
    %202 = llvm.insertelement %155, %201[%2 : i32] : vector<2xbf16>
    %203 = llvm.bitcast %202 : vector<2xbf16> to i32
    %204 = llvm.insertelement %203, %200[%2 : i32] : vector<4xi32>
    %205 = llvm.insertelement %156, %16[%4 : i32] : vector<2xbf16>
    %206 = llvm.insertelement %157, %205[%2 : i32] : vector<2xbf16>
    %207 = llvm.bitcast %206 : vector<2xbf16> to i32
    %208 = llvm.insertelement %207, %204[%1 : i32] : vector<4xi32>
    %209 = llvm.insertelement %158, %16[%4 : i32] : vector<2xbf16>
    %210 = llvm.insertelement %159, %209[%2 : i32] : vector<2xbf16>
    %211 = llvm.bitcast %210 : vector<2xbf16> to i32
    %212 = llvm.insertelement %211, %208[%8 : i32] : vector<4xi32>
    %213 = llvm.mlir.undef : vector<2xi32>
    %214 = llvm.mlir.constant(0 : i32) : i32
    %215 = llvm.mlir.constant(0 : i32) : i32
    %216 = llvm.extractelement %212[%215 : i32] : vector<4xi32>
    %217 = llvm.insertelement %216, %213[%214 : i32] : vector<2xi32>
    %218 = llvm.mlir.constant(1 : i32) : i32
    %219 = llvm.mlir.constant(1 : i32) : i32
    %220 = llvm.extractelement %212[%219 : i32] : vector<4xi32>
    %221 = llvm.insertelement %220, %217[%218 : i32] : vector<2xi32>
    llvm.store %221, %196 : vector<2xi32>, !llvm.ptr<1>
    %222 = llvm.mlir.undef : vector<2xi32>
    %223 = llvm.getelementptr %196[2] : (!llvm.ptr<1>) -> !llvm.ptr<1>, i32
    %224 = llvm.mlir.constant(0 : i32) : i32
    %225 = llvm.mlir.constant(2 : i32) : i32
    %226 = llvm.extractelement %212[%225 : i32] : vector<4xi32>
    %227 = llvm.insertelement %226, %222[%224 : i32] : vector<2xi32>
    %228 = llvm.mlir.constant(1 : i32) : i32
    %229 = llvm.mlir.constant(3 : i32) : i32
    %230 = llvm.extractelement %212[%229 : i32] : vector<4xi32>
    %231 = llvm.insertelement %230, %227[%228 : i32] : vector<2xi32>
    llvm.store %231, %223 : vector<2xi32>, !llvm.ptr<1>
    %232 = llvm.getelementptr %59[1] : (!llvm.ptr<1>) -> !llvm.ptr<1>, i64
    %233 = hivm_regbaseintrins.clock64
    %234 = llvm.insertelement %233, %13[%4 : i32] : vector<1xi64>
    cf.cond_br %69, ^bb5, ^bb6
  ^bb5:  // pred: ^bb4
    llvm.store %234, %232 : vector<1xi64>, !llvm.ptr<1>
    cf.br ^bb6
  ^bb6:  // 2 preds: ^bb4, ^bb5
    %235 = llvm.add %45, %2 : i32
    llvm.br ^bb1(%235 : i32)
  ^bb7:  // pred: ^bb1
    llvm.return
  }
}
