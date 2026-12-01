module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, ssbuffer.insertionOptimization} {
  func.func @fused_rope_qk_mqa_kernel_opt(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xbf16> {tt.tensor_kind = 1 : i32}, %arg6: memref<?xbf16> {tt.tensor_kind = 1 : i32}, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32, %arg12: i32, %arg13: i32, %arg14: i32, %arg15: i32, %arg16: i32, %arg17: i32, %arg18: i32, %arg19: i32, %arg20: i32, %arg21: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %c64 = arith.constant 64 : index
    %0 = arith.muli %arg19, %arg11 : i32
    %1 = arith.index_cast %0 : i32 to index
    %reinterpret_cast = memref.reinterpret_cast %arg4 to offset: [%1], sizes: [64], strides: [1] : memref<?xf32> to memref<64xf32, strided<[1], offset: ?>>
    %alloc = memref.alloc() : memref<64xf32>
    memref.copy %reinterpret_cast, %alloc : memref<64xf32, strided<[1], offset: ?>> to memref<64xf32>
    %2 = bufferization.to_tensor %alloc restrict writable : memref<64xf32> to tensor<64xf32>
    %3 = arith.addi %1, %c64 : index
    %reinterpret_cast_0 = memref.reinterpret_cast %arg4 to offset: [%3], sizes: [64], strides: [1] : memref<?xf32> to memref<64xf32, strided<[1], offset: ?>>
    %alloc_1 = memref.alloc() : memref<64xf32>
    memref.copy %reinterpret_cast_0, %alloc_1 : memref<64xf32, strided<[1], offset: ?>> to memref<64xf32>
    %4 = bufferization.to_tensor %alloc_1 restrict writable : memref<64xf32> to tensor<64xf32>
    %5 = arith.muli %arg19, %arg7 : i32
    %6 = arith.index_cast %5 : i32 to index
    %7 = arith.index_cast %arg8 : i32 to index
    %reinterpret_cast_2 = memref.reinterpret_cast %arg2 to offset: [%6], sizes: [8, 128], strides: [%7, 1] : memref<?xbf16> to memref<8x128xbf16, strided<[?, 1], offset: ?>>
    %alloc_3 = memref.alloc() : memref<8x128xbf16>
    memref.copy %reinterpret_cast_2, %alloc_3 : memref<8x128xbf16, strided<[?, 1], offset: ?>> to memref<8x128xbf16>
    %8 = bufferization.to_tensor %alloc_3 restrict writable : memref<8x128xbf16> to tensor<8x128xbf16>
    %extracted_slice = tensor.extract_slice %8[0, 0] [8, 64] [1, 2] : tensor<8x128xbf16> to tensor<8x64xbf16>
    %alloc_4 = memref.alloc() : memref<8x128xbf16>
    memref.copy %reinterpret_cast_2, %alloc_4 : memref<8x128xbf16, strided<[?, 1], offset: ?>> to memref<8x128xbf16>
    %9 = bufferization.to_tensor %alloc_4 restrict writable : memref<8x128xbf16> to tensor<8x128xbf16>
    %extracted_slice_5 = tensor.extract_slice %9[0, 1] [8, 64] [1, 2] : tensor<8x128xbf16> to tensor<8x64xbf16>
    %expanded = tensor.expand_shape %2 [[0, 1]] output_shape [1, 64] : tensor<64xf32> into tensor<1x64xf32>
    %10 = arith.extf %extracted_slice : tensor<8x64xbf16> to tensor<8x64xf32>
    %11 = tensor.empty() : tensor<8x64xf32>
    %broadcasted = linalg.broadcast ins(%2 : tensor<64xf32>) outs(%11 : tensor<8x64xf32>) dimensions = [0] 
    %12 = arith.mulf %10, %broadcasted : tensor<8x64xf32>
    %expanded_6 = tensor.expand_shape %4 [[0, 1]] output_shape [1, 64] : tensor<64xf32> into tensor<1x64xf32>
    %13 = arith.extf %extracted_slice_5 : tensor<8x64xbf16> to tensor<8x64xf32>
    %broadcasted_7 = linalg.broadcast ins(%4 : tensor<64xf32>) outs(%11 : tensor<8x64xf32>) dimensions = [0] 
    %14 = arith.mulf %13, %broadcasted_7 : tensor<8x64xf32>
    %15 = arith.subf %12, %14 : tensor<8x64xf32>
    %16 = arith.mulf %10, %broadcasted_7 : tensor<8x64xf32>
    %17 = arith.mulf %13, %broadcasted : tensor<8x64xf32>
    %18 = arith.addf %16, %17 : tensor<8x64xf32>
    %19 = arith.muli %arg19, %arg12 : i32
    %20 = arith.index_cast %19 : i32 to index
    %21 = arith.index_cast %arg13 : i32 to index
    %22 = arith.truncf %15 : tensor<8x64xf32> to tensor<8x64xbf16>
    %23 = arith.truncf %18 : tensor<8x64xf32> to tensor<8x64xbf16>
    %24 = tensor.empty() : tensor<8x128xbf16>
    %inserted_slice = tensor.insert_slice %22 into %24[0, 0] [8, 64] [1, 2] : tensor<8x64xbf16> into tensor<8x128xbf16>
    %inserted_slice_8 = tensor.insert_slice %23 into %inserted_slice[0, 1] [8, 64] [1, 2] : tensor<8x64xbf16> into tensor<8x128xbf16>
    %reinterpret_cast_9 = memref.reinterpret_cast %arg5 to offset: [%20], sizes: [8, 128], strides: [%21, 1] : memref<?xbf16> to memref<8x128xbf16, strided<[?, 1], offset: ?>>
    bufferization.materialize_in_destination %inserted_slice_8 in writable %reinterpret_cast_9 : (tensor<8x128xbf16>, memref<8x128xbf16, strided<[?, 1], offset: ?>>) -> ()
    %25 = arith.muli %arg19, %arg9 : i32
    %26 = arith.index_cast %25 : i32 to index
    %reinterpret_cast_10 = memref.reinterpret_cast %arg3 to offset: [%26], sizes: [1, 128], strides: [64, 1] : memref<?xbf16> to memref<1x128xbf16, strided<[64, 1], offset: ?>>
    %alloc_11 = memref.alloc() : memref<1x128xbf16>
    memref.copy %reinterpret_cast_10, %alloc_11 : memref<1x128xbf16, strided<[64, 1], offset: ?>> to memref<1x128xbf16>
    %27 = bufferization.to_tensor %alloc_11 restrict writable : memref<1x128xbf16> to tensor<1x128xbf16>
    %extracted_slice_12 = tensor.extract_slice %27[0, 0] [1, 64] [1, 2] : tensor<1x128xbf16> to tensor<1x64xbf16>
    %alloc_13 = memref.alloc() : memref<1x128xbf16>
    memref.copy %reinterpret_cast_10, %alloc_13 : memref<1x128xbf16, strided<[64, 1], offset: ?>> to memref<1x128xbf16>
    %28 = bufferization.to_tensor %alloc_13 restrict writable : memref<1x128xbf16> to tensor<1x128xbf16>
    %extracted_slice_14 = tensor.extract_slice %28[0, 1] [1, 64] [1, 2] : tensor<1x128xbf16> to tensor<1x64xbf16>
    %29 = arith.extf %extracted_slice_12 : tensor<1x64xbf16> to tensor<1x64xf32>
    %30 = arith.mulf %29, %expanded : tensor<1x64xf32>
    %31 = arith.extf %extracted_slice_14 : tensor<1x64xbf16> to tensor<1x64xf32>
    %32 = arith.mulf %31, %expanded_6 : tensor<1x64xf32>
    %33 = arith.subf %30, %32 : tensor<1x64xf32>
    %34 = arith.mulf %29, %expanded_6 : tensor<1x64xf32>
    %35 = arith.mulf %31, %expanded : tensor<1x64xf32>
    %36 = arith.addf %34, %35 : tensor<1x64xf32>
    %37 = arith.muli %arg19, %arg14 : i32
    %38 = arith.index_cast %37 : i32 to index
    %39 = arith.truncf %33 : tensor<1x64xf32> to tensor<1x64xbf16>
    %40 = arith.truncf %36 : tensor<1x64xf32> to tensor<1x64xbf16>
    %41 = tensor.empty() : tensor<1x128xbf16>
    %inserted_slice_15 = tensor.insert_slice %39 into %41[0, 0] [1, 64] [1, 2] : tensor<1x64xbf16> into tensor<1x128xbf16>
    %inserted_slice_16 = tensor.insert_slice %40 into %inserted_slice_15[0, 1] [1, 64] [1, 2] : tensor<1x64xbf16> into tensor<1x128xbf16>
    %reinterpret_cast_17 = memref.reinterpret_cast %arg6 to offset: [%38], sizes: [1, 128], strides: [64, 1] : memref<?xbf16> to memref<1x128xbf16, strided<[64, 1], offset: ?>>
    bufferization.materialize_in_destination %inserted_slice_16 in writable %reinterpret_cast_17 : (tensor<1x128xbf16>, memref<1x128xbf16, strided<[64, 1], offset: ?>>) -> ()
    return
  }
}
