module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @multi(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg4: !tt.ptr<i64> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<256xf32>
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %cst_0 = arith.constant dense<5.000000e-01> : tensor<256xf32>
    %c256_i32 = arith.constant 256 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c256_i32 : i32
    %2 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32>
    %3 = tt.splat %1 : i32 -> tensor<256xi32>
    %4 = arith.addi %3, %2 : tensor<256xi32>
    gpu.barrier
    %5 = tt.elementwise_inline_asm "MOV $0, SYS_CNT" {constraints = "=l,~{memory}", packed_element = 1 : i32, pure = false} -> i64
    %6 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %7 = tt.addptr %6, %4 : tensor<256x!tt.ptr<f32>>, tensor<256xi32>
    %8 = tt.load %7 : tensor<256x!tt.ptr<f32>>
    %9 = arith.addf %8, %cst : tensor<256xf32>
    %10 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %11 = tt.addptr %10, %4 : tensor<256x!tt.ptr<f32>>, tensor<256xi32>
    %12 = tt.load %11 : tensor<256x!tt.ptr<f32>>
    %13 = arith.addf %9, %12 : tensor<256xf32>
    %14 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %15 = tt.addptr %14, %4 : tensor<256x!tt.ptr<f32>>, tensor<256xi32>
    %16 = arith.addf %13, %cst_0 : tensor<256xf32>
    tt.store %15, %16 : tensor<256x!tt.ptr<f32>>
    gpu.barrier
    %17 = tt.elementwise_inline_asm "MOV $0, SYS_CNT" {constraints = "=l,~{memory}", packed_element = 1 : i32, pure = false} -> i64
    %18 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %19 = tt.addptr %18, %4 : tensor<256x!tt.ptr<f32>>, tensor<256xi32>
    tt.store %19, %13 : tensor<256x!tt.ptr<f32>>
    %20 = arith.muli %0, %c2_i32 : i32
    %21 = tt.addptr %arg4, %20 : !tt.ptr<i64>, i32
    tt.store %21, %5 : !tt.ptr<i64>
    %22 = tt.addptr %21, %c1_i32 : !tt.ptr<i64>, i32
    tt.store %22, %17 : !tt.ptr<i64>
    tt.return
  }
}
