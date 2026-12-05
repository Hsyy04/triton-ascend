#map = affine_map<(d0) -> (d0)>
#map1 = affine_map<(d0, d1, d2) -> (d0, d2)>
#map2 = affine_map<(d0, d1, d2) -> (d2, d1)>
#map3 = affine_map<(d0, d1, d2) -> (d0, d1)>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func private @triton_gather(tensor<32x128xf32>, tensor<1x128xi16>, i32) -> tensor<1x128xf32>
  func.func @chunk_kda_bwd_kernel_intra(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg6: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg7: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg8: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg9: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg10: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg11: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg12: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg13: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg14: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg15: i32, %arg16: i32, %arg17: i32, %arg18: i32, %arg19: i32, %arg20: i32, %arg21: i32, %arg22: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "mix", parallel_mode = "mix_simd_simt"} {
    %cst = arith.constant dense<[4, 2, 16, 8]> : tensor<4xi64>
    %cst_0 = arith.constant dense<[32, 4, 8]> : tensor<3xi64>
    %c2048 = arith.constant 2048 : index
    %c64 = arith.constant 64 : index
    %cst_1 = arith.constant dense<[16, 2, 16, 8]> : tensor<4xi64>
    %cst_2 = arith.constant dense<[32, 16, 8]> : tensor<3xi64>
    %c128_i32 = arith.constant 128 : i32
    %c64_i32 = arith.constant 64 : i32
    %c1_i32 = arith.constant 1 : i32
    %c32_i32 = arith.constant 32 : i32
    %c4096 = arith.constant 4096 : index
    %c0 = arith.constant 0 : index
    %c128 = arith.constant 128 : index
    %cst_3 = arith.constant 0.000000e+00 : bf16
    %c16_i32 = arith.constant 16 : i32
    %c4096_i32 = arith.constant 4096 : i32
    %c31_i32 = arith.constant 31 : i32
    %c32 = arith.constant 32 : index
    %c2_i32 = arith.constant 2 : i32
    %cst_4 = arith.constant 0.000000e+00 : f32
    %c0_i32 = arith.constant 0 : i32
    hivm.hir.sync_block_set[<VECTOR>, <PIPE_S>, <PIPE_S>] flag = 15
    hivm.hir.sync_block_wait[<VECTOR>, <PIPE_S>, <PIPE_S>] flag = 15
    hivm.hir.sync_block_wait[<CUBE>, <PIPE_S>, <PIPE_S>] flag = 15
    hivm.hir.sync_block_set[<CUBE>, <PIPE_S>, <PIPE_S>] flag = 15
    %c0_i32_5 = arith.constant 0 : i32
    %c24_i64 = arith.constant 24 : i64
    %0 = hivm.hir.pointer_cast(%c24_i64) : memref<i32, #hivm.address_space<ssbuf>>
    memref.store %c0_i32_5, %0[] : memref<i32, #hivm.address_space<ssbuf>>
    %c1048_i64 = arith.constant 1048 : i64
    %1 = hivm.hir.pointer_cast(%c1048_i64) : memref<i32, #hivm.address_space<ssbuf>>
    memref.store %c0_i32_5, %1[] : memref<i32, #hivm.address_space<ssbuf>>
    %c32_i64 = arith.constant 32 : i64
    %2 = hivm.hir.pointer_cast(%c32_i64) : memref<i32, #hivm.address_space<ssbuf>>
    memref.store %c0_i32_5, %2[] : memref<i32, #hivm.address_space<ssbuf>>
    %c1056_i64 = arith.constant 1056 : i64
    %3 = hivm.hir.pointer_cast(%c1056_i64) : memref<i32, #hivm.address_space<ssbuf>>
    memref.store %c0_i32_5, %3[] : memref<i32, #hivm.address_space<ssbuf>>
    %c40_i64 = arith.constant 40 : i64
    %4 = hivm.hir.pointer_cast(%c40_i64) : memref<i32, #hivm.address_space<ssbuf>>
    memref.store %c0_i32_5, %4[] : memref<i32, #hivm.address_space<ssbuf>>
    %c1064_i64 = arith.constant 1064 : i64
    %5 = hivm.hir.pointer_cast(%c1064_i64) : memref<i32, #hivm.address_space<ssbuf>>
    memref.store %c0_i32_5, %5[] : memref<i32, #hivm.address_space<ssbuf>>
    %c48_i64 = arith.constant 48 : i64
    %6 = hivm.hir.pointer_cast(%c48_i64) : memref<i32, #hivm.address_space<ssbuf>>
    memref.store %c0_i32_5, %6[] : memref<i32, #hivm.address_space<ssbuf>>
    %c1072_i64 = arith.constant 1072 : i64
    %7 = hivm.hir.pointer_cast(%c1072_i64) : memref<i32, #hivm.address_space<ssbuf>>
    memref.store %c0_i32_5, %7[] : memref<i32, #hivm.address_space<ssbuf>>
    %c56_i64 = arith.constant 56 : i64
    %8 = hivm.hir.pointer_cast(%c56_i64) : memref<i32, #hivm.address_space<ssbuf>>
    memref.store %c0_i32_5, %8[] : memref<i32, #hivm.address_space<ssbuf>>
    %c64_i64 = arith.constant 64 : i64
    %9 = hivm.hir.pointer_cast(%c64_i64) : memref<i32, #hivm.address_space<ssbuf>>
    memref.store %c0_i32_5, %9[] : memref<i32, #hivm.address_space<ssbuf>>
    %c72_i64 = arith.constant 72 : i64
    %10 = hivm.hir.pointer_cast(%c72_i64) : memref<i32, #hivm.address_space<ssbuf>>
    memref.store %c0_i32_5, %10[] : memref<i32, #hivm.address_space<ssbuf>>
    %c80_i64 = arith.constant 80 : i64
    %11 = hivm.hir.pointer_cast(%c80_i64) : memref<i32, #hivm.address_space<ssbuf>>
    memref.store %c0_i32_5, %11[] : memref<i32, #hivm.address_space<ssbuf>>
    hivm.hir.sync_block_set[<VECTOR>, <PIPE_S>, <PIPE_S>] flag = 15
    hivm.hir.sync_block_wait[<CUBE>, <PIPE_S>, <PIPE_S>] flag = 15
    hivm.hir.sync_block_set[<CUBE>, <PIPE_S>, <PIPE_S>] flag = 15
    hivm.hir.sync_block_wait[<VECTOR>, <PIPE_S>, <PIPE_S>] flag = 15
    scope.scope : () -> () {
      %c1024_i64 = arith.constant 1024 : i64
      %12 = hivm.hir.get_sub_block_idx -> i64
      %13 = arith.muli %12, %c1024_i64 : i64
      %c40_i64_6 = arith.constant 40 : i64
      %14 = arith.addi %c40_i64_6, %13 : i64
      %15 = hivm.hir.pointer_cast(%14) : memref<i32, #hivm.address_space<ssbuf>>
      %c32_i64_7 = arith.constant 32 : i64
      %16 = arith.addi %c32_i64_7, %13 : i64
      %17 = hivm.hir.pointer_cast(%16) : memref<i32, #hivm.address_space<ssbuf>>
      %c48_i64_8 = arith.constant 48 : i64
      %18 = arith.addi %c48_i64_8, %13 : i64
      %19 = hivm.hir.pointer_cast(%18) : memref<i32, #hivm.address_space<ssbuf>>
      %c24_i64_9 = arith.constant 24 : i64
      %20 = arith.addi %c24_i64_9, %13 : i64
      %21 = hivm.hir.pointer_cast(%20) : memref<i32, #hivm.address_space<ssbuf>>
      %22 = arith.remsi %arg20, %c2_i32 : i32
      %23 = tensor.empty() : tensor<32x128xf32>
      %24 = linalg.fill ins(%cst_4 : f32) outs(%23 : tensor<32x128xf32>) -> tensor<32x128xf32>
      %25 = tensor.empty() : tensor<32x32xf32>
      %26 = linalg.fill ins(%cst_4 : f32) outs(%25 : tensor<32x32xf32>) -> tensor<32x32xf32>
      %27 = arith.divsi %arg22, %c32_i32 : i32
      %28 = arith.remsi %arg22, %c32_i32 : i32
      %29 = arith.divsi %arg20, %c2_i32 : i32
      %30 = arith.remsi %arg20, %c2_i32 : i32
      %31 = arith.muli %arg15, %arg16 : i32
      %32 = arith.muli %27, %arg16 : i32
      %33 = arith.muli %arg21, %c64_i32 : i32
      %34 = arith.muli %30, %c32_i32 : i32
      %35 = arith.addi %33, %34 : i32
      %36 = arith.index_cast %35 : i32 to index
      %37 = arith.cmpi sge, %35, %arg16 : i32
      scf.if %37 {
      } else {
        %38 = arith.muli %29, %c128_i32 : i32
        %39 = arith.index_cast %38 : i32 to index
        %40 = arith.muli %32, %c32_i32 : i32
        %41 = arith.addi %40, %28 : i32
        %42 = arith.muli %41, %c128_i32 : i32
        %43 = arith.index_cast %42 : i32 to index
        %44 = arith.index_cast %41 : i32 to index
        %45 = arith.index_cast %arg16 : i32 to index
        %46 = arith.maxsi %38, %c0_i32 : i32
        %47 = arith.index_cast %46 : i32 to index
        %48 = arith.cmpi ult, %39, %c128 : index
        %49 = arith.select %48, %c128, %c0 : index
        %50 = arith.cmpi slt, %49, %c128 : index
        %51 = arith.divsi %arg22, %c32_i32 : i32
        %52 = arith.remsi %arg22, %c32_i32 : i32
        %53 = arith.divsi %arg20, %c2_i32 : i32
        %54 = arith.remsi %arg20, %c2_i32 : i32
        %55 = arith.muli %51, %arg16 : i32
        %56 = arith.muli %arg21, %c64_i32 : i32
        %57 = arith.muli %54, %c32_i32 : i32
        %58 = arith.addi %56, %57 : i32
        %59 = arith.index_cast %58 : i32 to index
        %60 = arith.muli %53, %c128_i32 : i32
        %61 = arith.index_cast %60 : i32 to index
        %62 = arith.muli %55, %c32_i32 : i32
        %63 = arith.addi %62, %52 : i32
        %64 = arith.muli %63, %c128_i32 : i32
        %65 = arith.index_cast %64 : i32 to index
        %66 = arith.index_cast %arg16 : i32 to index
        %67 = arith.maxsi %58, %c0_i32 : i32
        %68 = arith.index_cast %67 : i32 to index
        %69 = arith.maxsi %60, %c0_i32 : i32
        %70 = arith.index_cast %69 : i32 to index
        %71 = arith.muli %68, %c4096 : index
        %72 = arith.addi %65, %71 : index
        %73 = arith.addi %72, %70 : index
        %reinterpret_cast = memref.reinterpret_cast %arg4 to offset: [%73], sizes: [32, 128], strides: [4096, 1] : memref<?xf32> to memref<32x128xf32, strided<[4096, 1], offset: ?>>
        %alloc = memref.alloc() : memref<32x128xf32>
        annotation.mark %alloc : memref<32x128xf32>
        %74 = arith.cmpi sge, %59, %c0 : index
        %75 = arith.subi %66, %68 : index
        %76 = arith.maxsi %75, %c0 : index
        %77 = arith.minsi %76, %c32 : index
        %78 = arith.select %74, %77, %c0 : index
        %79 = arith.cmpi ult, %61, %c128 : index
        %80 = arith.select %79, %c128, %c0 : index
        %81 = arith.cmpi slt, %78, %c32 : index
        %82 = arith.cmpi slt, %80, %c128 : index
        %83 = arith.ori %81, %82 : i1
        scf.if %83 {
          linalg.fill ins(%cst_4 : f32) outs(%alloc : memref<32x128xf32>)
        } {hivm.unlikely_condition}
        %subview = memref.subview %reinterpret_cast[0, 0] [%78, %80] [1, 1] : memref<32x128xf32, strided<[4096, 1], offset: ?>> to memref<?x?xf32, strided<[4096, 1], offset: ?>>
        %subview_10 = memref.subview %alloc[0, 0] [%78, %80] [1, 1] : memref<32x128xf32> to memref<?x?xf32, strided<[128, 1]>>
        memref.copy %subview, %subview_10 : memref<?x?xf32, strided<[4096, 1], offset: ?>> to memref<?x?xf32, strided<[128, 1]>>
        %84 = bufferization.to_tensor %alloc restrict writable : memref<32x128xf32>
        %85 = arith.cmpi sgt, %30, %c0_i32 : i32
        %86 = arith.subi %arg16, %33 : i32
        %87 = arith.addi %86, %c31_i32 : i32
        %88 = arith.divsi %87, %c32_i32 : i32
        %89 = arith.minsi %88, %c2_i32 : i32
        %90 = arith.subi %89, %c1_i32 : i32
        %91 = arith.cmpi slt, %30, %90 : i32
        %92 = arith.divsi %arg22, %c32_i32 : i32
        %93 = arith.remsi %arg22, %c32_i32 : i32
        %94 = arith.remsi %arg20, %c2_i32 : i32
        %95 = arith.muli %92, %arg16 : i32
        %96 = arith.muli %arg21, %c64_i32 : i32
        %97 = arith.muli %94, %c32_i32 : i32
        %98 = arith.addi %96, %97 : i32
        %99 = arith.index_cast %98 : i32 to index
        %100 = arith.muli %95, %c32_i32 : i32
        %101 = arith.addi %100, %93 : i32
        %102 = arith.index_cast %101 : i32 to index
        %103 = arith.index_cast %arg16 : i32 to index
        %104 = arith.maxsi %98, %c0_i32 : i32
        %105 = arith.index_cast %104 : i32 to index
        %106 = arith.cmpi sge, %99, %c0 : index
        %107 = arith.subi %103, %105 : index
        %108 = arith.maxsi %107, %c0 : index
        %109 = arith.minsi %108, %c32 : index
        %110 = arith.select %106, %109, %c0 : index
        %111 = arith.cmpi slt, %110, %c32 : index
        %112 = arith.muli %105, %c32 : index
        %113 = arith.addi %102, %112 : index
        %reinterpret_cast_11 = memref.reinterpret_cast %arg5 to offset: [%113], sizes: [32], strides: [32] : memref<?xf32> to memref<32xf32, strided<[32], offset: ?>>
        %alloc_12 = memref.alloc() : memref<32xf32>
        annotation.mark %alloc_12 : memref<32xf32>
        scf.if %111 {
          linalg.fill ins(%cst_4 : f32) outs(%alloc_12 : memref<32xf32>)
        } {hivm.unlikely_condition}
        %subview_13 = memref.subview %reinterpret_cast_11[0] [%110] [1] : memref<32xf32, strided<[32], offset: ?>> to memref<?xf32, strided<[32], offset: ?>>
        %subview_14 = memref.subview %alloc_12[0] [%110] [1] : memref<32xf32> to memref<?xf32, strided<[1]>>
        memref.copy %subview_13, %subview_14 : memref<?xf32, strided<[32], offset: ?>> to memref<?xf32, strided<[1]>>
        %114 = bufferization.to_tensor %alloc_12 restrict writable : memref<32xf32>
        %115 = arith.divsi %arg22, %c32_i32 : i32
        %116 = arith.remsi %arg22, %c32_i32 : i32
        %117 = arith.divsi %arg20, %c2_i32 : i32
        %118 = arith.remsi %arg20, %c2_i32 : i32
        %119 = arith.muli %115, %arg16 : i32
        %120 = arith.muli %arg21, %c64_i32 : i32
        %121 = arith.muli %118, %c32_i32 : i32
        %122 = arith.addi %120, %121 : i32
        %123 = arith.index_cast %122 : i32 to index
        %124 = arith.muli %117, %c128_i32 : i32
        %125 = arith.index_cast %124 : i32 to index
        %126 = arith.muli %119, %c32_i32 : i32
        %127 = arith.addi %126, %116 : i32
        %128 = arith.muli %127, %c128_i32 : i32
        %129 = arith.index_cast %128 : i32 to index
        %130 = arith.index_cast %arg16 : i32 to index
        %131 = arith.maxsi %122, %c0_i32 : i32
        %132 = arith.index_cast %131 : i32 to index
        %133 = arith.maxsi %124, %c0_i32 : i32
        %134 = arith.index_cast %133 : i32 to index
        %135 = arith.muli %132, %c4096 : index
        %136 = arith.addi %129, %135 : index
        %137 = arith.addi %136, %134 : index
        %138 = arith.cmpi sge, %123, %c0 : index
        %139 = arith.subi %130, %132 : index
        %140 = arith.maxsi %139, %c0 : index
        %141 = arith.minsi %140, %c32 : index
        %142 = arith.select %138, %141, %c0 : index
        %143 = arith.cmpi ult, %125, %c128 : index
        %144 = arith.select %143, %c128, %c0 : index
        %145 = arith.cmpi slt, %142, %c32 : index
        %146 = arith.cmpi slt, %144, %c128 : index
        %147 = arith.ori %145, %146 : i1
        %reinterpret_cast_15 = memref.reinterpret_cast %arg2 to offset: [%137], sizes: [32, 128], strides: [4096, 1] : memref<?xbf16> to memref<32x128xbf16, strided<[4096, 1], offset: ?>>
        %alloc_16 = memref.alloc() : memref<32x128xbf16>
        annotation.mark %alloc_16 : memref<32x128xbf16>
        scf.if %147 {
          linalg.fill ins(%cst_3 : bf16) outs(%alloc_16 : memref<32x128xbf16>)
        } {hivm.unlikely_condition}
        %subview_17 = memref.subview %reinterpret_cast_15[0, 0] [%142, %144] [1, 1] : memref<32x128xbf16, strided<[4096, 1], offset: ?>> to memref<?x?xbf16, strided<[4096, 1], offset: ?>>
        %subview_18 = memref.subview %alloc_16[0, 0] [%142, %144] [1, 1] : memref<32x128xbf16> to memref<?x?xbf16, strided<[128, 1]>>
        memref.copy %subview_17, %subview_18 : memref<?x?xbf16, strided<[4096, 1], offset: ?>> to memref<?x?xbf16, strided<[128, 1]>>
        %148 = bufferization.to_tensor %alloc_16 restrict writable : memref<32x128xbf16>
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 2
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 10
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 3
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 11
        %149:2 = scf.if %85 -> (tensor<32x128xf32>, tensor<32x128xf32>) {
          %571 = arith.muli %29, %c128_i32 : i32
          %572 = arith.index_cast %571 : i32 to index
          %573 = arith.muli %32, %c32_i32 : i32
          %574 = arith.addi %573, %28 : i32
          %575 = arith.muli %574, %c128_i32 : i32
          %576 = arith.index_cast %575 : i32 to index
          %577 = arith.muli %35, %c4096_i32 : i32
          %578 = arith.index_cast %577 : i32 to index
          %579 = arith.addi %576, %578 : index
          %580 = arith.addi %579, %572 : index
          %reinterpret_cast_113 = memref.reinterpret_cast %arg4 to offset: [%580], sizes: [128], strides: [1] : memref<?xf32> to memref<128xf32, strided<[1], offset: ?>>
          %alloc_114 = memref.alloc() : memref<128xf32>
          annotation.mark %alloc_114 : memref<128xf32>
          %581 = arith.addi %572, %c128 : index
          %582 = arith.maxsi %572, %c128 : index
          %583 = arith.minsi %581, %582 : index
          %584 = arith.subi %583, %572 : index
          %585 = arith.cmpi slt, %584, %c128 : index
          scf.if %585 {
            linalg.fill ins(%cst_4 : f32) outs(%alloc_114 : memref<128xf32>)
          } {hivm.unlikely_condition}
          %subview_115 = memref.subview %reinterpret_cast_113[0] [%584] [1] : memref<128xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
          %subview_116 = memref.subview %alloc_114[0] [%584] [1] : memref<128xf32> to memref<?xf32, strided<[1]>>
          memref.copy %subview_115, %subview_116 : memref<?xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1]>>
          %586 = bufferization.to_tensor %alloc_114 restrict writable : memref<128xf32>
          %broadcasted_117 = linalg.broadcast ins(%586 : tensor<128xf32>) outs(%23 : tensor<32x128xf32>) dimensions = [0] 
          %alloc_118 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          %alloc_119 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          annotation.mark %alloc_119 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<20>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          annotation.mark %alloc_118 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          %alloc_120 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          %alloc_121 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          annotation.mark %alloc_121 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<23>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          annotation.mark %alloc_120 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          %587:2 = scf.while (%arg23 = %c0_i32, %arg24 = %c0_i32) : (i32, i32) -> (i32, i32) {
            %600 = arith.cmpi slt, %arg24, %22 : i32
            scf.condition(%600) %arg23, %arg24 : i32, i32
          } do {
          ^bb0(%arg23: i32, %arg24: i32):
            %600 = arith.addi %arg23, %c1_i32 : i32
            %601 = memref.load %21[] : memref<i32, #hivm.address_space<ssbuf>>
            annotation.mark %601 {memref_ext.volatile} : i32
            %602 = memref.load %8[] : memref<i32, #hivm.address_space<ssbuf>>
            annotation.mark %602 {memref_ext.volatile} : i32
            %603 = memref.load %9[] : memref<i32, #hivm.address_space<ssbuf>>
            annotation.mark %603 {memref_ext.volatile} : i32
            %true = arith.constant true
            %c0_i32_126 = arith.constant 0 : i32
            %c1_i32_127 = arith.constant 1 : i32
            %604 = arith.subi %601, %602 : i32
            %c2_i32_128 = arith.constant 2 : i32
            %605 = arith.cmpi slt, %604, %c2_i32_128 : i32
            %606 = arith.subi %601, %603 : i32
            %c2_i32_129 = arith.constant 2 : i32
            %607 = arith.cmpi slt, %606, %c2_i32_129 : i32
            %608 = arith.andi %605, %607 : i1
            %609 = arith.cmpi slt, %arg24, %22 : i32
            %610 = arith.andi %608, %609 : i1
            %611 = scf.if %610 -> (i32) {
              %612 = arith.divsi %arg24, %c1_i32 : i32
              %c2_i32_130 = arith.constant 2 : i32
              %613 = arith.remsi %612, %c2_i32_130 : i32
              %c0_i32_131 = arith.constant 0 : i32
              %614 = arith.cmpi eq, %613, %c0_i32_131 : i32
              %615 = arith.muli %arg24, %c32_i32 : i32
              %616 = arith.addi %33, %615 : i32
              %617 = arith.index_cast %616 : i32 to index
              %618 = arith.maxsi %616, %c0_i32 : i32
              %619 = arith.index_cast %618 : i32 to index
              %620 = arith.muli %619, %c4096 : index
              %621 = arith.addi %43, %620 : index
              %622 = arith.addi %621, %47 : index
              %reinterpret_cast_132 = memref.reinterpret_cast %arg3 to offset: [%622], sizes: [32, 128], strides: [4096, 1] : memref<?xbf16> to memref<32x128xbf16, strided<[4096, 1], offset: ?>>
              %alloc_133 = memref.alloc() : memref<32x128xbf16>
              annotation.mark %alloc_133 : memref<32x128xbf16>
              %623 = arith.cmpi sge, %617, %c0 : index
              %624 = arith.subi %45, %619 : index
              %625 = arith.maxsi %624, %c0 : index
              %626 = arith.minsi %625, %c32 : index
              %627 = arith.select %623, %626, %c0 : index
              %628 = arith.cmpi slt, %627, %c32 : index
              %629 = arith.ori %628, %50 : i1
              scf.if %629 {
                linalg.fill ins(%cst_3 : bf16) outs(%alloc_133 : memref<32x128xbf16>)
              } {hivm.unlikely_condition}
              %subview_134 = memref.subview %reinterpret_cast_132[0, 0] [%627, %49] [1, 1] : memref<32x128xbf16, strided<[4096, 1], offset: ?>> to memref<?x?xbf16, strided<[4096, 1], offset: ?>>
              %subview_135 = memref.subview %alloc_133[0, 0] [%627, %49] [1, 1] : memref<32x128xbf16> to memref<?x?xbf16, strided<[128, 1]>>
              memref.copy %subview_134, %subview_135 : memref<?x?xbf16, strided<[4096, 1], offset: ?>> to memref<?x?xbf16, strided<[128, 1]>>
              %630 = bufferization.to_tensor %alloc_133 restrict writable : memref<32x128xbf16>
              %631 = arith.muli %arg24, %c32_i32 : i32
              %632 = arith.addi %33, %631 : i32
              %633 = arith.index_cast %632 : i32 to index
              %634 = arith.maxsi %632, %c0_i32 : i32
              %635 = arith.index_cast %634 : i32 to index
              %636 = arith.muli %635, %c4096 : index
              %637 = arith.addi %43, %636 : index
              %638 = arith.addi %637, %47 : index
              %reinterpret_cast_136 = memref.reinterpret_cast %arg4 to offset: [%638], sizes: [32, 128], strides: [4096, 1] : memref<?xf32> to memref<32x128xf32, strided<[4096, 1], offset: ?>>
              %639 = arith.cmpi sge, %633, %c0 : index
              %640 = arith.subi %45, %635 : index
              %641 = arith.maxsi %640, %c0 : index
              %642 = arith.minsi %641, %c32 : index
              %643 = arith.select %639, %642, %c0 : index
              %644 = arith.cmpi slt, %643, %c32 : index
              %645 = arith.ori %644, %50 : i1
              %alloc_137 = memref.alloc() : memref<32x128xf32>
              annotation.mark %alloc_137 : memref<32x128xf32>
              scf.if %645 {
                linalg.fill ins(%cst_4 : f32) outs(%alloc_137 : memref<32x128xf32>)
              } {hivm.unlikely_condition}
              %subview_138 = memref.subview %reinterpret_cast_136[0, 0] [%643, %49] [1, 1] : memref<32x128xf32, strided<[4096, 1], offset: ?>> to memref<?x?xf32, strided<[4096, 1], offset: ?>>
              %subview_139 = memref.subview %alloc_137[0, 0] [%643, %49] [1, 1] : memref<32x128xf32> to memref<?x?xf32, strided<[128, 1]>>
              memref.copy %subview_138, %subview_139 : memref<?x?xf32, strided<[4096, 1], offset: ?>> to memref<?x?xf32, strided<[128, 1]>>
              %646 = bufferization.to_tensor %alloc_137 restrict writable : memref<32x128xf32>
              %647 = arith.subf %broadcasted_117, %646 : tensor<32x128xf32>
              %648 = math.exp2 %647 : tensor<32x128xf32>
              %649 = arith.extf %630 : tensor<32x128xbf16> to tensor<32x128xf32>
              %650 = arith.mulf %649, %648 : tensor<32x128xf32>
              %reshape_140 = tensor.reshape %650(%cst_2) : (tensor<32x128xf32>, tensor<3xi64>) -> tensor<32x16x8xf32>
              %651 = tensor.empty() : tensor<16x32x8xf32>
              %transposed_141 = linalg.transpose ins(%reshape_140 : tensor<32x16x8xf32>) outs(%651 : tensor<16x32x8xf32>) permutation = [1, 0, 2] 
              %reshape_142 = tensor.reshape %transposed_141(%cst_1) : (tensor<16x32x8xf32>, tensor<4xi64>) -> tensor<16x2x16x8xf32>
              scf.if %614 {
                hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 0
              } else {
                hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 8
              } {ssbuffer.cross_buffer = 1 : i32}
              scf.if %614 {
                hivm.hir.copy ins(%reshape_142 : tensor<16x2x16x8xf32>) outs(%alloc_118 : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>)
              } else {
                hivm.hir.copy ins(%reshape_142 : tensor<16x2x16x8xf32>) outs(%alloc_119 : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>)
              } {ssbuffer.cross_buffer = 1 : i32}
              scf.if %614 {
                hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 0
              } else {
                hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 8
              } {ssbuffer.cross_buffer = 1 : i32}
              scf.if %614 {
                hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 1
              } else {
                hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 9
              } {ssbuffer.cross_buffer = 1 : i32}
              scf.if %614 {
                hivm.hir.copy ins(%reshape_142 : tensor<16x2x16x8xf32>) outs(%alloc_120 : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>)
              } else {
                hivm.hir.copy ins(%reshape_142 : tensor<16x2x16x8xf32>) outs(%alloc_121 : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>)
              } {ssbuffer.cross_buffer = 1 : i32}
              scf.if %614 {
                hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 1
              } else {
                hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 9
              } {ssbuffer.cross_buffer = 1 : i32}
              %652 = arith.addi %601, %c1_i32_127 : i32
              memref.store %652, %21[] : memref<i32, #hivm.address_space<ssbuf>>
              %653 = arith.addi %arg24, %c1_i32 : i32
              scf.yield %653 : i32
            } else {
              scf.yield %arg24 : i32
            } {hivm.matmul_limited_in_cube, ssbuffer.if = 31 : i32}
            scf.yield %600, %611 : i32, i32
          } attributes {hivm.matmul_limited_in_cube}
          %alloc_122 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
          annotation.mark %alloc_122 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<12>} : memref<32x128xf32, #hivm.address_space<ub>>
          %alloc_123 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
          annotation.mark %alloc_123 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<13>} : memref<32x128xf32, #hivm.address_space<ub>>
          hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 5
          %memspacecast_124 = memref.memory_space_cast %alloc_123 : memref<32x128xf32, #hivm.address_space<ub>> to memref<32x128xf32>
          %588 = bufferization.to_tensor %memspacecast_124 restrict writable : memref<32x128xf32>
          hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 4
          %memspacecast_125 = memref.memory_space_cast %alloc_122 : memref<32x128xf32, #hivm.address_space<ub>> to memref<32x128xf32>
          %589 = bufferization.to_tensor %memspacecast_125 restrict writable : memref<32x128xf32>
          %590 = arith.cmpi sgt, %30, %c0_i32 : i32
          %591 = linalg.fill ins(%cst_4 : f32) outs(%589 : tensor<32x128xf32>) -> tensor<32x128xf32>
          %592 = arith.select %590, %589, %591 : tensor<32x128xf32>
          %593 = arith.cmpi sgt, %30, %c0_i32 : i32
          %594 = linalg.fill ins(%cst_4 : f32) outs(%588 : tensor<32x128xf32>) -> tensor<32x128xf32>
          %595 = arith.select %593, %588, %594 : tensor<32x128xf32>
          %596 = arith.subf %84, %broadcasted_117 : tensor<32x128xf32>
          %597 = math.exp2 %596 : tensor<32x128xf32>
          %598 = arith.mulf %592, %597 : tensor<32x128xf32>
          %599 = arith.mulf %595, %597 : tensor<32x128xf32>
          scf.yield %598, %599 : tensor<32x128xf32>, tensor<32x128xf32>
        } else {
          scf.yield %24, %24 : tensor<32x128xf32>, tensor<32x128xf32>
        }
        %150 = scf.if %91 -> (tensor<32x128xf32>) {
          %571 = arith.muli %29, %c128_i32 : i32
          %572 = arith.index_cast %571 : i32 to index
          %573 = arith.muli %32, %c32_i32 : i32
          %574 = arith.addi %573, %28 : i32
          %575 = arith.muli %574, %c128_i32 : i32
          %576 = arith.index_cast %575 : i32 to index
          %577 = arith.addi %35, %c32_i32 : i32
          %578 = arith.minsi %577, %arg16 : i32
          %579 = arith.subi %578, %c1_i32 : i32
          %580 = arith.muli %579, %c4096_i32 : i32
          %581 = arith.index_cast %580 : i32 to index
          %582 = arith.addi %576, %581 : index
          %583 = arith.addi %582, %572 : index
          %reinterpret_cast_113 = memref.reinterpret_cast %arg4 to offset: [%583], sizes: [128], strides: [1] : memref<?xf32> to memref<128xf32, strided<[1], offset: ?>>
          %alloc_114 = memref.alloc() : memref<128xf32>
          annotation.mark %alloc_114 : memref<128xf32>
          %584 = arith.addi %572, %c128 : index
          %585 = arith.maxsi %572, %c128 : index
          %586 = arith.minsi %584, %585 : index
          %587 = arith.subi %586, %572 : index
          %588 = arith.cmpi slt, %587, %c128 : index
          scf.if %588 {
            linalg.fill ins(%cst_4 : f32) outs(%alloc_114 : memref<128xf32>)
          } {hivm.unlikely_condition}
          %subview_115 = memref.subview %reinterpret_cast_113[0] [%587] [1] : memref<128xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
          %subview_116 = memref.subview %alloc_114[0] [%587] [1] : memref<128xf32> to memref<?xf32, strided<[1]>>
          memref.copy %subview_115, %subview_116 : memref<?xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1]>>
          %589 = bufferization.to_tensor %alloc_114 restrict writable : memref<128xf32>
          %590 = arith.addi %30, %c1_i32 : i32
          %broadcasted_117 = linalg.broadcast ins(%589 : tensor<128xf32>) outs(%23 : tensor<32x128xf32>) dimensions = [0] 
          %591 = arith.subf %broadcasted_117, %84 : tensor<32x128xf32>
          %592 = math.exp2 %591 : tensor<32x128xf32>
          %alloc_118 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          %alloc_119 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          annotation.mark %alloc_119 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<22>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          annotation.mark %alloc_118 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<2>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          %alloc_120 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          %alloc_121 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          annotation.mark %alloc_121 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<25>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          annotation.mark %alloc_120 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          %alloc_122 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
          %alloc_123 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
          annotation.mark %alloc_123 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<21>} : memref<32x128xf32, #hivm.address_space<ub>>
          annotation.mark %alloc_122 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<14>} : memref<32x128xf32, #hivm.address_space<ub>>
          %alloc_124 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
          %alloc_125 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
          annotation.mark %alloc_125 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<24>} : memref<32x128xf32, #hivm.address_space<ub>>
          annotation.mark %alloc_124 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<15>} : memref<32x128xf32, #hivm.address_space<ub>>
          %alloc_126 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
          %memspacecast_127 = memref.memory_space_cast %alloc_126 : memref<32x128xf32, #hivm.address_space<ub>> to memref<32x128xf32>
          %alloc_128 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
          %memspacecast_129 = memref.memory_space_cast %alloc_128 : memref<32x128xf32, #hivm.address_space<ub>> to memref<32x128xf32>
          %alloc_130 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
          %memspacecast_131 = memref.memory_space_cast %alloc_130 : memref<32x128xf32, #hivm.address_space<ub>> to memref<32x128xf32>
          %c0_i32_132 = arith.constant 0 : i32
          %593:6 = scf.while (%arg23 = %590, %arg24 = %24, %arg25 = %590, %arg26 = %590, %arg27 = %590, %arg28 = %c0_i32_132) : (i32, tensor<32x128xf32>, i32, i32, i32, i32) -> (i32, tensor<32x128xf32>, i32, i32, i32, i32) {
            %595 = arith.cmpi slt, %arg25, %89 : i32
            %596 = arith.cmpi slt, %arg26, %89 : i32
            %597 = arith.ori %595, %596 : i1
            %598 = arith.cmpi slt, %arg27, %89 : i32
            %599 = arith.ori %597, %598 : i1
            scf.condition(%599) %arg23, %arg24, %arg25, %arg26, %arg27, %arg28 : i32, tensor<32x128xf32>, i32, i32, i32, i32
          } do {
          ^bb0(%arg23: i32, %arg24: tensor<32x128xf32>, %arg25: i32, %arg26: i32, %arg27: i32, %arg28: i32):
            %595 = arith.addi %arg23, %c1_i32 : i32
            %596 = memref.load %17[] : memref<i32, #hivm.address_space<ssbuf>>
            annotation.mark %596 {memref_ext.volatile} : i32
            %597 = memref.load %10[] : memref<i32, #hivm.address_space<ssbuf>>
            annotation.mark %597 {memref_ext.volatile} : i32
            %598 = memref.load %19[] : memref<i32, #hivm.address_space<ssbuf>>
            annotation.mark %598 {memref_ext.volatile} : i32
            %599 = memref.load %15[] : memref<i32, #hivm.address_space<ssbuf>>
            annotation.mark %599 {memref_ext.volatile} : i32
            %600 = memref.load %11[] : memref<i32, #hivm.address_space<ssbuf>>
            annotation.mark %600 {memref_ext.volatile} : i32
            %true = arith.constant true
            %c0_i32_133 = arith.constant 0 : i32
            %c1_i32_134 = arith.constant 1 : i32
            %601 = arith.subi %596, %597 : i32
            %c2_i32_135 = arith.constant 2 : i32
            %602 = arith.cmpi slt, %601, %c2_i32_135 : i32
            %603 = arith.subi %596, %598 : i32
            %c2_i32_136 = arith.constant 2 : i32
            %604 = arith.cmpi sle, %603, %c2_i32_136 : i32
            %c3_i32 = arith.constant 3 : i32
            %605 = arith.cmpi slt, %arg28, %c3_i32 : i32
            %606 = arith.cmpi slt, %arg25, %89 : i32
            %607 = arith.andi %602, %604 : i1
            %608 = arith.andi %607, %605 : i1
            %609 = arith.andi %608, %606 : i1
            %610:2 = scf.if %609 -> (i32, i32) {
              %635 = arith.divsi %arg25, %c1_i32 : i32
              %c2_i32_147 = arith.constant 2 : i32
              %636 = arith.remsi %635, %c2_i32_147 : i32
              %c0_i32_148 = arith.constant 0 : i32
              %637 = arith.cmpi eq, %636, %c0_i32_148 : i32
              %638 = arith.muli %arg25, %c32_i32 : i32
              %639 = arith.addi %33, %638 : i32
              %640 = arith.index_cast %639 : i32 to index
              %641 = arith.muli %arg25, %c32_i32 : i32
              %642 = arith.addi %33, %641 : i32
              %643 = arith.index_cast %642 : i32 to index
              %644 = arith.maxsi %642, %c0_i32 : i32
              %645 = arith.index_cast %644 : i32 to index
              %646 = arith.muli %645, %c4096 : index
              %647 = arith.addi %43, %646 : index
              %648 = arith.addi %647, %47 : index
              %reinterpret_cast_149 = memref.reinterpret_cast %arg2 to offset: [%648], sizes: [32, 128], strides: [4096, 1] : memref<?xbf16> to memref<32x128xbf16, strided<[4096, 1], offset: ?>>
              %649 = arith.cmpi sge, %643, %c0 : index
              %650 = arith.subi %45, %645 : index
              %651 = arith.maxsi %650, %c0 : index
              %652 = arith.minsi %651, %c32 : index
              %653 = arith.select %649, %652, %c0 : index
              %654 = arith.cmpi slt, %653, %c32 : index
              %alloc_150 = memref.alloc() : memref<32x128xbf16>
              annotation.mark %alloc_150 : memref<32x128xbf16>
              %655 = arith.ori %654, %50 : i1
              scf.if %655 {
                linalg.fill ins(%cst_3 : bf16) outs(%alloc_150 : memref<32x128xbf16>)
              } {hivm.unlikely_condition}
              %subview_151 = memref.subview %reinterpret_cast_149[0, 0] [%653, %49] [1, 1] : memref<32x128xbf16, strided<[4096, 1], offset: ?>> to memref<?x?xbf16, strided<[4096, 1], offset: ?>>
              %subview_152 = memref.subview %alloc_150[0, 0] [%653, %49] [1, 1] : memref<32x128xbf16> to memref<?x?xbf16, strided<[128, 1]>>
              memref.copy %subview_151, %subview_152 : memref<?x?xbf16, strided<[4096, 1], offset: ?>> to memref<?x?xbf16, strided<[128, 1]>>
              %656 = bufferization.to_tensor %alloc_150 restrict writable : memref<32x128xbf16>
              %657 = arith.muli %arg25, %c32_i32 : i32
              %658 = arith.addi %33, %657 : i32
              %659 = arith.index_cast %658 : i32 to index
              %660 = arith.maxsi %658, %c0_i32 : i32
              %661 = arith.index_cast %660 : i32 to index
              %662 = arith.muli %661, %c4096 : index
              %663 = arith.addi %43, %662 : index
              %664 = arith.addi %663, %47 : index
              %reinterpret_cast_153 = memref.reinterpret_cast %arg4 to offset: [%664], sizes: [32, 128], strides: [4096, 1] : memref<?xf32> to memref<32x128xf32, strided<[4096, 1], offset: ?>>
              %665 = arith.cmpi sge, %659, %c0 : index
              %666 = arith.subi %45, %661 : index
              %667 = arith.maxsi %666, %c0 : index
              %668 = arith.minsi %667, %c32 : index
              %669 = arith.select %665, %668, %c0 : index
              %670 = arith.cmpi slt, %669, %c32 : index
              %671 = arith.ori %670, %50 : i1
              %alloc_154 = memref.alloc() : memref<32x128xf32>
              annotation.mark %alloc_154 : memref<32x128xf32>
              scf.if %671 {
                linalg.fill ins(%cst_4 : f32) outs(%alloc_154 : memref<32x128xf32>)
              } {hivm.unlikely_condition}
              %subview_155 = memref.subview %reinterpret_cast_153[0, 0] [%669, %49] [1, 1] : memref<32x128xf32, strided<[4096, 1], offset: ?>> to memref<?x?xf32, strided<[4096, 1], offset: ?>>
              %subview_156 = memref.subview %alloc_154[0, 0] [%669, %49] [1, 1] : memref<32x128xf32> to memref<?x?xf32, strided<[128, 1]>>
              memref.copy %subview_155, %subview_156 : memref<?x?xf32, strided<[4096, 1], offset: ?>> to memref<?x?xf32, strided<[128, 1]>>
              %672 = bufferization.to_tensor %alloc_154 restrict writable : memref<32x128xf32>
              %673 = arith.subf %672, %broadcasted_117 : tensor<32x128xf32>
              %674 = math.exp2 %673 : tensor<32x128xf32>
              %675 = arith.addi %640, %c32 : index
              %676 = arith.maxsi %640, %45 : index
              %677 = arith.minsi %675, %676 : index
              %678 = arith.subi %677, %640 : index
              %679 = arith.subi %c32, %678 : index
              %extracted_slice_157 = tensor.extract_slice %24[%678, 0] [%679, 128] [1, 1] : tensor<32x128xf32> to tensor<?x128xf32>
              %680 = arith.subi %arg25, %590 : i32
              %681 = arith.divui %680, %c1_i32 : i32
              %c3_i32_158 = arith.constant 3 : i32
              %682 = arith.remsi %681, %c3_i32_158 : i32
              %c1_i32_159 = arith.constant 1 : i32
              %683 = arith.cmpi eq, %682, %c1_i32_159 : i32
              %684 = arith.select %683, %memspacecast_129, %memspacecast_127 : memref<32x128xf32>
              %c2_i32_160 = arith.constant 2 : i32
              %685 = arith.cmpi eq, %682, %c2_i32_160 : i32
              %686 = arith.select %685, %memspacecast_131, %684 : memref<32x128xf32>
              %inserted_slice_161 = tensor.insert_slice %extracted_slice_157 into %674[%678, 0] [%679, 128] [1, 1] : tensor<?x128xf32> into tensor<32x128xf32>
              %687 = arith.extf %656 : tensor<32x128xbf16> to tensor<32x128xf32>
              %688 = arith.mulf %687, %inserted_slice_161 : tensor<32x128xf32>
              %reshape_162 = tensor.reshape %688(%cst_2) : (tensor<32x128xf32>, tensor<3xi64>) -> tensor<32x16x8xf32>
              %689 = tensor.empty() : tensor<16x32x8xf32>
              %transposed_163 = linalg.transpose ins(%reshape_162 : tensor<32x16x8xf32>) outs(%689 : tensor<16x32x8xf32>) permutation = [1, 0, 2] 
              %reshape_164 = tensor.reshape %transposed_163(%cst_1) : (tensor<16x32x8xf32>, tensor<4xi64>) -> tensor<16x2x16x8xf32>
              scf.if %637 {
                hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 0
              } else {
                hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 8
              } {ssbuffer.cross_buffer = 1 : i32}
              scf.if %637 {
                hivm.hir.copy ins(%reshape_164 : tensor<16x2x16x8xf32>) outs(%alloc_118 : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>)
              } else {
                hivm.hir.copy ins(%reshape_164 : tensor<16x2x16x8xf32>) outs(%alloc_119 : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>)
              } {ssbuffer.cross_buffer = 1 : i32}
              scf.if %637 {
                hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 0
              } else {
                hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 8
              } {ssbuffer.cross_buffer = 1 : i32}
              bufferization.materialize_in_destination %inserted_slice_161 in restrict writable %686 : (tensor<32x128xf32>, memref<32x128xf32>) -> ()
              %690 = arith.addi %596, %c1_i32_134 : i32
              memref.store %690, %17[] : memref<i32, #hivm.address_space<ssbuf>>
              %c1_i32_165 = arith.constant 1 : i32
              %691 = arith.addi %arg28, %c1_i32_165 : i32
              %692 = arith.addi %arg25, %c1_i32 : i32
              scf.yield %691, %692 : i32, i32
            } else {
              scf.yield %arg28, %arg25 : i32, i32
            } {hivm.matmul_limited_in_cube, ssbuffer.if = 35 : i32}
            %true_137 = arith.constant true
            %c0_i32_138 = arith.constant 0 : i32
            %c1_i32_139 = arith.constant 1 : i32
            %611 = arith.subi %599, %600 : i32
            %c2_i32_140 = arith.constant 2 : i32
            %612 = arith.cmpi slt, %611, %c2_i32_140 : i32
            %613 = arith.subi %599, %598 : i32
            %c2_i32_141 = arith.constant 2 : i32
            %614 = arith.cmpi sle, %613, %c2_i32_141 : i32
            %c0_i32_142 = arith.constant 0 : i32
            %615 = arith.cmpi sgt, %610#0, %c0_i32_142 : i32
            %616 = arith.cmpi slt, %arg26, %89 : i32
            %617 = arith.andi %612, %614 : i1
            %618 = arith.andi %617, %615 : i1
            %619 = arith.andi %618, %616 : i1
            %620:2 = scf.if %619 -> (i32, i32) {
              %635 = arith.divsi %arg26, %c1_i32 : i32
              %c2_i32_147 = arith.constant 2 : i32
              %636 = arith.remsi %635, %c2_i32_147 : i32
              %c0_i32_148 = arith.constant 0 : i32
              %637 = arith.cmpi eq, %636, %c0_i32_148 : i32
              %638 = arith.subi %arg26, %590 : i32
              %639 = arith.divui %638, %c1_i32 : i32
              %c3_i32_149 = arith.constant 3 : i32
              %640 = arith.remsi %639, %c3_i32_149 : i32
              %c0_i32_150 = arith.constant 0 : i32
              %641 = arith.cmpi eq, %640, %c0_i32_150 : i32
              %642 = scf.if %641 -> (tensor<32x128xf32>) {
                %680 = bufferization.to_tensor %memspacecast_127 restrict writable : memref<32x128xf32>
                scf.yield %680 : tensor<32x128xf32>
              } else {
                %c1_i32_164 = arith.constant 1 : i32
                %680 = arith.cmpi eq, %640, %c1_i32_164 : i32
                %681 = scf.if %680 -> (tensor<32x128xf32>) {
                  %682 = bufferization.to_tensor %memspacecast_129 restrict writable : memref<32x128xf32>
                  scf.yield %682 : tensor<32x128xf32>
                } else {
                  %682 = bufferization.to_tensor %memspacecast_131 restrict writable : memref<32x128xf32>
                  scf.yield %682 : tensor<32x128xf32>
                }
                scf.yield %681 : tensor<32x128xf32>
              }
              %643 = arith.muli %arg26, %c32_i32 : i32
              %644 = arith.addi %33, %643 : i32
              %645 = arith.index_cast %644 : i32 to index
              %646 = arith.maxsi %644, %c0_i32 : i32
              %647 = arith.index_cast %646 : i32 to index
              %648 = arith.muli %647, %c32 : index
              %649 = arith.addi %44, %648 : index
              %reinterpret_cast_151 = memref.reinterpret_cast %arg5 to offset: [%649], sizes: [32], strides: [32] : memref<?xf32> to memref<32xf32, strided<[32], offset: ?>>
              %alloc_152 = memref.alloc() : memref<32xf32>
              annotation.mark %alloc_152 : memref<32xf32>
              %650 = arith.cmpi sge, %645, %c0 : index
              %651 = arith.subi %45, %647 : index
              %652 = arith.maxsi %651, %c0 : index
              %653 = arith.minsi %652, %c32 : index
              %654 = arith.select %650, %653, %c0 : index
              %655 = arith.cmpi slt, %654, %c32 : index
              scf.if %655 {
                linalg.fill ins(%cst_4 : f32) outs(%alloc_152 : memref<32xf32>)
              } {hivm.unlikely_condition}
              %subview_153 = memref.subview %reinterpret_cast_151[0] [%654] [1] : memref<32xf32, strided<[32], offset: ?>> to memref<?xf32, strided<[32], offset: ?>>
              %subview_154 = memref.subview %alloc_152[0] [%654] [1] : memref<32xf32> to memref<?xf32, strided<[1]>>
              memref.copy %subview_153, %subview_154 : memref<?xf32, strided<[32], offset: ?>> to memref<?xf32, strided<[1]>>
              %656 = bufferization.to_tensor %alloc_152 restrict writable : memref<32xf32>
              %657 = arith.muli %arg26, %c32_i32 : i32
              %658 = arith.addi %33, %657 : i32
              %659 = arith.index_cast %658 : i32 to index
              %660 = arith.maxsi %658, %c0_i32 : i32
              %661 = arith.index_cast %660 : i32 to index
              %662 = arith.muli %661, %c4096 : index
              %663 = arith.addi %43, %662 : index
              %664 = arith.addi %663, %47 : index
              %reinterpret_cast_155 = memref.reinterpret_cast %arg3 to offset: [%664], sizes: [32, 128], strides: [4096, 1] : memref<?xbf16> to memref<32x128xbf16, strided<[4096, 1], offset: ?>>
              %665 = arith.cmpi sge, %659, %c0 : index
              %666 = arith.subi %45, %661 : index
              %667 = arith.maxsi %666, %c0 : index
              %668 = arith.minsi %667, %c32 : index
              %669 = arith.select %665, %668, %c0 : index
              %670 = arith.cmpi slt, %669, %c32 : index
              %671 = arith.ori %670, %50 : i1
              %alloc_156 = memref.alloc() : memref<32x128xbf16>
              annotation.mark %alloc_156 : memref<32x128xbf16>
              scf.if %671 {
                linalg.fill ins(%cst_3 : bf16) outs(%alloc_156 : memref<32x128xbf16>)
              } {hivm.unlikely_condition}
              %subview_157 = memref.subview %reinterpret_cast_155[0, 0] [%669, %49] [1, 1] : memref<32x128xbf16, strided<[4096, 1], offset: ?>> to memref<?x?xbf16, strided<[4096, 1], offset: ?>>
              %subview_158 = memref.subview %alloc_156[0, 0] [%669, %49] [1, 1] : memref<32x128xbf16> to memref<?x?xbf16, strided<[128, 1]>>
              memref.copy %subview_157, %subview_158 : memref<?x?xbf16, strided<[4096, 1], offset: ?>> to memref<?x?xbf16, strided<[128, 1]>>
              %672 = bufferization.to_tensor %alloc_156 restrict writable : memref<32x128xbf16>
              %673 = arith.extf %672 : tensor<32x128xbf16> to tensor<32x128xf32>
              %broadcasted_159 = linalg.broadcast ins(%656 : tensor<32xf32>) outs(%23 : tensor<32x128xf32>) dimensions = [1] 
              %674 = arith.mulf %673, %broadcasted_159 : tensor<32x128xf32>
              %675 = arith.mulf %674, %642 : tensor<32x128xf32>
              %reshape_160 = tensor.reshape %675(%cst_2) : (tensor<32x128xf32>, tensor<3xi64>) -> tensor<32x16x8xf32>
              %676 = tensor.empty() : tensor<16x32x8xf32>
              %transposed_161 = linalg.transpose ins(%reshape_160 : tensor<32x16x8xf32>) outs(%676 : tensor<16x32x8xf32>) permutation = [1, 0, 2] 
              %reshape_162 = tensor.reshape %transposed_161(%cst_1) : (tensor<16x32x8xf32>, tensor<4xi64>) -> tensor<16x2x16x8xf32>
              scf.if %637 {
                hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 1
              } else {
                hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 9
              } {ssbuffer.cross_buffer = 1 : i32}
              scf.if %637 {
                hivm.hir.copy ins(%reshape_162 : tensor<16x2x16x8xf32>) outs(%alloc_120 : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>)
              } else {
                hivm.hir.copy ins(%reshape_162 : tensor<16x2x16x8xf32>) outs(%alloc_121 : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>)
              } {ssbuffer.cross_buffer = 1 : i32}
              scf.if %637 {
                hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 1
              } else {
                hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 9
              } {ssbuffer.cross_buffer = 1 : i32}
              %677 = arith.addi %599, %c1_i32_139 : i32
              memref.store %677, %15[] : memref<i32, #hivm.address_space<ssbuf>>
              %c1_i32_163 = arith.constant 1 : i32
              %678 = arith.subi %610#0, %c1_i32_163 : i32
              %679 = arith.addi %arg26, %c1_i32 : i32
              scf.yield %678, %679 : i32, i32
            } else {
              scf.yield %610#0, %arg26 : i32, i32
            } {hivm.matmul_limited_in_cube, ssbuffer.if = 36 : i32}
            %true_143 = arith.constant true
            %c0_i32_144 = arith.constant 0 : i32
            %c1_i32_145 = arith.constant 1 : i32
            %621 = arith.subi %597, %598 : i32
            %622 = arith.cmpi sgt, %621, %c0_i32_144 : i32
            %623 = arith.subi %600, %598 : i32
            %624 = arith.cmpi sgt, %623, %c0_i32_144 : i32
            %625 = arith.andi %622, %624 : i1
            %626 = arith.cmpi sge, %arg25, %89 : i32
            %c2_i32_146 = arith.constant 2 : i32
            %627 = arith.muli %c1_i32, %c2_i32_146 : i32
            %628 = arith.addi %590, %627 : i32
            %629 = arith.cmpi sge, %arg25, %628 : i32
            %630 = arith.ori %626, %629 : i1
            %631 = arith.cmpi slt, %arg27, %89 : i32
            %632 = arith.andi %625, %630 : i1
            %633 = arith.andi %632, %631 : i1
            %634:2 = scf.if %633 -> (tensor<32x128xf32>, i32) {
              %635 = arith.divsi %arg27, %c1_i32 : i32
              %c2_i32_147 = arith.constant 2 : i32
              %636 = arith.remsi %635, %c2_i32_147 : i32
              %c0_i32_148 = arith.constant 0 : i32
              %637 = arith.cmpi eq, %636, %c0_i32_148 : i32
              scf.if %637 {
                hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 3
              } else {
                hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 11
              } {ssbuffer.cross_buffer = 1 : i32}
              %638 = scf.if %637 -> (tensor<32x128xf32>) {
                %memspacecast_149 = memref.memory_space_cast %alloc_124 : memref<32x128xf32, #hivm.address_space<ub>> to memref<32x128xf32>
                %644 = bufferization.to_tensor %memspacecast_149 restrict writable : memref<32x128xf32>
                scf.yield %644 : tensor<32x128xf32>
              } else {
                %memspacecast_149 = memref.memory_space_cast %alloc_125 : memref<32x128xf32, #hivm.address_space<ub>> to memref<32x128xf32>
                %644 = bufferization.to_tensor %memspacecast_149 restrict writable : memref<32x128xf32>
                scf.yield %644 : tensor<32x128xf32>
              } {ssbuffer.cross_buffer = 1 : i32}
              scf.if %637 {
                hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 2
              } else {
                hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 10
              } {ssbuffer.cross_buffer = 1 : i32}
              %639 = scf.if %637 -> (tensor<32x128xf32>) {
                %memspacecast_149 = memref.memory_space_cast %alloc_122 : memref<32x128xf32, #hivm.address_space<ub>> to memref<32x128xf32>
                %644 = bufferization.to_tensor %memspacecast_149 restrict writable : memref<32x128xf32>
                scf.yield %644 : tensor<32x128xf32>
              } else {
                %memspacecast_149 = memref.memory_space_cast %alloc_123 : memref<32x128xf32, #hivm.address_space<ub>> to memref<32x128xf32>
                %644 = bufferization.to_tensor %memspacecast_149 restrict writable : memref<32x128xf32>
                scf.yield %644 : tensor<32x128xf32>
              } {ssbuffer.cross_buffer = 1 : i32}
              %640 = arith.addf %639, %arg24 : tensor<32x128xf32>
              %641 = arith.addf %638, %640 : tensor<32x128xf32>
              scf.if %637 {
                hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 2
              } else {
                hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 10
              } {ssbuffer.cross_buffer = 1 : i32}
              scf.if %637 {
                hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 3
              } else {
                hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 11
              } {ssbuffer.cross_buffer = 1 : i32}
              %642 = arith.addi %598, %c1_i32_145 : i32
              memref.store %642, %19[] : memref<i32, #hivm.address_space<ssbuf>>
              %643 = arith.addi %arg27, %c1_i32 : i32
              scf.yield %641, %643 : tensor<32x128xf32>, i32
            } else {
              scf.yield %arg24, %arg27 : tensor<32x128xf32>, i32
            } {hivm.matmul_limited_in_cube, ssbuffer.if = 37 : i32}
            scf.yield %595, %634#0, %610#1, %620#1, %634#1, %620#0 : i32, tensor<32x128xf32>, i32, i32, i32, i32
          }
          %594 = arith.mulf %593#1, %592 : tensor<32x128xf32>
          scf.yield %594 : tensor<32x128xf32>
        } else {
          scf.yield %24 : tensor<32x128xf32>
        }
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 1
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 9
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 0
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 8
        %151 = tensor.empty() : tensor<32xi32>
        %152 = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%151 : tensor<32xi32>) attrs =  {tt.from_make_range, tt.make_range_offset = 0 : index, tt.make_range_size = 32 : index} {
        ^bb0(%out: i32):
          %571 = linalg.index 0 : index
          %572 = arith.index_cast %571 : index to i32
          linalg.yield %572 : i32
        } -> tensor<32xi32>
        %153 = arith.divsi %arg22, %c32_i32 : i32
        %154 = arith.remsi %arg22, %c32_i32 : i32
        %155 = arith.divsi %arg20, %c2_i32 : i32
        %156 = arith.remsi %arg20, %c2_i32 : i32
        %157 = arith.muli %153, %arg16 : i32
        %158 = arith.muli %arg21, %c64_i32 : i32
        %159 = arith.muli %156, %c32_i32 : i32
        %160 = arith.addi %158, %159 : i32
        %161 = arith.index_cast %160 : i32 to index
        %162 = arith.muli %155, %c128_i32 : i32
        %163 = arith.index_cast %162 : i32 to index
        %164 = arith.muli %157, %c32_i32 : i32
        %165 = arith.addi %164, %154 : i32
        %166 = arith.muli %165, %c128_i32 : i32
        %167 = arith.index_cast %166 : i32 to index
        %168 = arith.index_cast %arg16 : i32 to index
        %169 = arith.maxsi %160, %c0_i32 : i32
        %170 = arith.index_cast %169 : i32 to index
        %171 = arith.maxsi %162, %c0_i32 : i32
        %172 = arith.index_cast %171 : i32 to index
        %173 = arith.muli %170, %c4096 : index
        %174 = arith.addi %167, %173 : index
        %175 = arith.addi %174, %172 : index
        %176 = arith.cmpi sge, %161, %c0 : index
        %177 = arith.subi %168, %170 : index
        %178 = arith.maxsi %177, %c0 : index
        %179 = arith.minsi %178, %c32 : index
        %180 = arith.select %176, %179, %c0 : index
        %181 = arith.cmpi ult, %163, %c128 : index
        %182 = arith.select %181, %c128, %c0 : index
        %183 = arith.cmpi slt, %180, %c32 : index
        %184 = arith.cmpi slt, %182, %c128 : index
        %185 = arith.ori %183, %184 : i1
        %reinterpret_cast_19 = memref.reinterpret_cast %arg3 to offset: [%175], sizes: [32, 128], strides: [4096, 1] : memref<?xbf16> to memref<32x128xbf16, strided<[4096, 1], offset: ?>>
        %alloc_20 = memref.alloc() : memref<32x128xbf16>
        annotation.mark %alloc_20 : memref<32x128xbf16>
        scf.if %185 {
          linalg.fill ins(%cst_3 : bf16) outs(%alloc_20 : memref<32x128xbf16>)
        } {hivm.unlikely_condition}
        %subview_21 = memref.subview %reinterpret_cast_19[0, 0] [%180, %182] [1, 1] : memref<32x128xbf16, strided<[4096, 1], offset: ?>> to memref<?x?xbf16, strided<[4096, 1], offset: ?>>
        %subview_22 = memref.subview %alloc_20[0, 0] [%180, %182] [1, 1] : memref<32x128xbf16> to memref<?x?xbf16, strided<[128, 1]>>
        memref.copy %subview_21, %subview_22 : memref<?x?xbf16, strided<[4096, 1], offset: ?>> to memref<?x?xbf16, strided<[128, 1]>>
        %186 = bufferization.to_tensor %alloc_20 restrict writable : memref<32x128xbf16>
        %187 = arith.subi %arg16, %35 : i32
        %188 = arith.subi %187, %c1_i32 : i32
        %189 = arith.minsi %188, %c16_i32 : i32
        %190 = arith.trunci %189 : i32 to i16
        %191 = tensor.empty() : tensor<1x128xi16>
        %192 = linalg.fill ins(%190 : i16) outs(%191 : tensor<1x128xi16>) -> tensor<1x128xi16>
        %193 = func.call @triton_gather(%84, %192, %c0_i32) : (tensor<32x128xf32>, tensor<1x128xi16>, i32) -> tensor<1x128xf32>
        %194 = arith.divsi %arg22, %c32_i32 : i32
        %195 = arith.remsi %arg22, %c32_i32 : i32
        %196 = arith.remsi %arg20, %c2_i32 : i32
        %197 = arith.muli %194, %arg16 : i32
        %198 = arith.muli %arg21, %c64_i32 : i32
        %199 = arith.muli %196, %c32_i32 : i32
        %200 = arith.index_cast %199 : i32 to index
        %201 = arith.addi %198, %199 : i32
        %202 = arith.index_cast %201 : i32 to index
        %203 = arith.muli %197, %c32_i32 : i32
        %204 = arith.addi %203, %195 : i32
        %205 = arith.muli %204, %c64_i32 : i32
        %206 = arith.index_cast %205 : i32 to index
        %207 = arith.index_cast %arg16 : i32 to index
        %208 = arith.maxsi %201, %c0_i32 : i32
        %209 = arith.index_cast %208 : i32 to index
        %210 = arith.cmpi sge, %202, %c0 : index
        %211 = arith.subi %207, %209 : index
        %212 = arith.maxsi %211, %c0 : index
        %213 = arith.minsi %212, %c32 : index
        %214 = arith.select %210, %213, %c0 : index
        %215 = arith.cmpi slt, %214, %c32 : index
        %216 = arith.maxsi %199, %c0_i32 : i32
        %217 = arith.index_cast %216 : i32 to index
        %218 = arith.muli %209, %c2048 : index
        %219 = arith.addi %206, %218 : index
        %220 = arith.addi %219, %217 : index
        %reinterpret_cast_23 = memref.reinterpret_cast %arg6 to offset: [%220], sizes: [32, 32], strides: [2048, 1] : memref<?xf32> to memref<32x32xf32, strided<[2048, 1], offset: ?>>
        %alloc_24 = memref.alloc() : memref<32x32xf32>
        annotation.mark %alloc_24 : memref<32x32xf32>
        %221 = arith.cmpi ult, %200, %c64 : index
        %222 = arith.select %221, %c32, %c0 : index
        %223 = arith.cmpi slt, %222, %c32 : index
        %224 = arith.ori %215, %223 : i1
        scf.if %224 {
          linalg.fill ins(%cst_4 : f32) outs(%alloc_24 : memref<32x32xf32>)
        } {hivm.unlikely_condition}
        %subview_25 = memref.subview %reinterpret_cast_23[0, 0] [%214, %222] [1, 1] : memref<32x32xf32, strided<[2048, 1], offset: ?>> to memref<?x?xf32, strided<[2048, 1], offset: ?>>
        %subview_26 = memref.subview %alloc_24[0, 0] [%214, %222] [1, 1] : memref<32x32xf32> to memref<?x?xf32, strided<[32, 1]>>
        memref.copy %subview_25, %subview_26 : memref<?x?xf32, strided<[2048, 1], offset: ?>> to memref<?x?xf32, strided<[32, 1]>>
        %225 = bufferization.to_tensor %alloc_24 restrict writable : memref<32x32xf32>
        %expanded = tensor.expand_shape %152 [[0, 1]] output_shape [1, 32] : tensor<32xi32> into tensor<1x32xi32>
        %226 = tensor.empty() : tensor<32x32xi32>
        %broadcasted = linalg.broadcast ins(%152 : tensor<32xi32>) outs(%226 : tensor<32x32xi32>) dimensions = [1] 
        %broadcasted_27 = linalg.broadcast ins(%152 : tensor<32xi32>) outs(%226 : tensor<32x32xi32>) dimensions = [0] 
        %227 = arith.cmpi sge, %broadcasted, %broadcasted_27 : tensor<32x32xi32>
        %228 = tensor.empty() : tensor<1x32xi32>
        %229 = linalg.fill ins(%35 : i32) outs(%228 : tensor<1x32xi32>) -> tensor<1x32xi32>
        %230 = arith.addi %229, %expanded : tensor<1x32xi32>
        %231 = linalg.fill ins(%arg16 : i32) outs(%228 : tensor<1x32xi32>) -> tensor<1x32xi32>
        %232 = arith.cmpi slt, %230, %231 : tensor<1x32xi32>
        %233 = tensor.empty() : tensor<32x32xi1>
        %collapsed = tensor.collapse_shape %232 [[0, 1]] : tensor<1x32xi1> into tensor<32xi1>
        %broadcasted_28 = linalg.broadcast ins(%collapsed : tensor<32xi1>) outs(%233 : tensor<32x32xi1>) dimensions = [0] 
        %234 = arith.andi %227, %broadcasted_28 : tensor<32x32xi1>
        %235 = arith.select %234, %225, %26 : tensor<32x32xi1>, tensor<32x32xf32>
        %collapsed_29 = tensor.collapse_shape %193 [[0, 1]] : tensor<1x128xf32> into tensor<128xf32>
        %broadcasted_30 = linalg.broadcast ins(%collapsed_29 : tensor<128xf32>) outs(%23 : tensor<32x128xf32>) dimensions = [0] 
        %236 = arith.subf %84, %broadcasted_30 : tensor<32x128xf32>
        %237 = arith.addi %36, %c32 : index
        %238 = arith.maxsi %36, %45 : index
        %239 = arith.minsi %237, %238 : index
        %240 = arith.subi %239, %36 : index
        %241 = arith.subi %c32, %240 : index
        %extracted_slice = tensor.extract_slice %24[%240, 0] [%241, 128] [1, 1] : tensor<32x128xf32> to tensor<?x128xf32>
        %inserted_slice = tensor.insert_slice %extracted_slice into %236[%240, 0] [%241, 128] [1, 1] : tensor<?x128xf32> into tensor<32x128xf32>
        %242 = arith.subf %24, %inserted_slice : tensor<32x128xf32>
        %243 = math.exp2 %242 : tensor<32x128xf32>
        %244 = arith.extf %186 : tensor<32x128xbf16> to tensor<32x128xf32>
        %245 = arith.mulf %244, %243 : tensor<32x128xf32>
        %reshape = tensor.reshape %235(%cst_0) : (tensor<32x32xf32>, tensor<3xi64>) -> tensor<32x4x8xf32>
        %246 = tensor.empty() : tensor<4x32x8xf32>
        %transposed = linalg.transpose ins(%reshape : tensor<32x4x8xf32>) outs(%246 : tensor<4x32x8xf32>) permutation = [1, 0, 2] 
        %reshape_31 = tensor.reshape %transposed(%cst) : (tensor<4x32x8xf32>, tensor<4xi64>) -> tensor<4x2x16x8xf32>
        %reshape_32 = tensor.reshape %245(%cst_2) : (tensor<32x128xf32>, tensor<3xi64>) -> tensor<32x16x8xf32>
        %247 = tensor.empty() : tensor<16x32x8xf32>
        %transposed_33 = linalg.transpose ins(%reshape_32 : tensor<32x16x8xf32>) outs(%247 : tensor<16x32x8xf32>) permutation = [1, 0, 2] 
        %reshape_34 = tensor.reshape %transposed_33(%cst_1) : (tensor<16x32x8xf32>, tensor<4xi64>) -> tensor<16x2x16x8xf32>
        %alloc_35 = memref.alloc() : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc_35 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>} : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>
        hivm.hir.copy ins(%reshape_31 : tensor<4x2x16x8xf32>) outs(%alloc_35 : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>)
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 1
        %alloc_36 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc_36 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<5>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
        hivm.hir.copy ins(%reshape_34 : tensor<16x2x16x8xf32>) outs(%alloc_36 : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>)
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 6
        %alloc_37 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc_37 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<6>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
        hivm.hir.copy ins(%reshape_34 : tensor<16x2x16x8xf32>) outs(%alloc_37 : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>)
        %248 = arith.divsi %arg22, %c32_i32 : i32
        %249 = arith.remsi %arg22, %c32_i32 : i32
        %250 = arith.remsi %arg20, %c2_i32 : i32
        %251 = arith.muli %248, %arg16 : i32
        %252 = arith.muli %arg21, %c64_i32 : i32
        %253 = arith.muli %250, %c32_i32 : i32
        %254 = arith.index_cast %253 : i32 to index
        %255 = arith.addi %252, %253 : i32
        %256 = arith.index_cast %255 : i32 to index
        %257 = arith.muli %251, %c32_i32 : i32
        %258 = arith.addi %257, %249 : i32
        %259 = arith.muli %258, %c64_i32 : i32
        %260 = arith.index_cast %259 : i32 to index
        %261 = arith.index_cast %arg16 : i32 to index
        %262 = arith.maxsi %255, %c0_i32 : i32
        %263 = arith.index_cast %262 : i32 to index
        %264 = arith.cmpi sge, %256, %c0 : index
        %265 = arith.subi %261, %263 : index
        %266 = arith.maxsi %265, %c0 : index
        %267 = arith.minsi %266, %c32 : index
        %268 = arith.select %264, %267, %c0 : index
        %269 = arith.cmpi slt, %268, %c32 : index
        %270 = arith.maxsi %253, %c0_i32 : i32
        %271 = arith.index_cast %270 : i32 to index
        %272 = arith.muli %263, %c2048 : index
        %273 = arith.addi %260, %272 : index
        %274 = arith.addi %273, %271 : index
        %reinterpret_cast_38 = memref.reinterpret_cast %arg7 to offset: [%274], sizes: [32, 32], strides: [2048, 1] : memref<?xf32> to memref<32x32xf32, strided<[2048, 1], offset: ?>>
        %alloc_39 = memref.alloc() : memref<32x32xf32>
        annotation.mark %alloc_39 : memref<32x32xf32>
        %275 = arith.cmpi ult, %254, %c64 : index
        %276 = arith.select %275, %c32, %c0 : index
        %277 = arith.cmpi slt, %276, %c32 : index
        %278 = arith.ori %269, %277 : i1
        scf.if %278 {
          linalg.fill ins(%cst_4 : f32) outs(%alloc_39 : memref<32x32xf32>)
        } {hivm.unlikely_condition}
        %subview_40 = memref.subview %reinterpret_cast_38[0, 0] [%268, %276] [1, 1] : memref<32x32xf32, strided<[2048, 1], offset: ?>> to memref<?x?xf32, strided<[2048, 1], offset: ?>>
        %subview_41 = memref.subview %alloc_39[0, 0] [%268, %276] [1, 1] : memref<32x32xf32> to memref<?x?xf32, strided<[32, 1]>>
        memref.copy %subview_40, %subview_41 : memref<?x?xf32, strided<[2048, 1], offset: ?>> to memref<?x?xf32, strided<[32, 1]>>
        %279 = bufferization.to_tensor %alloc_39 restrict writable : memref<32x32xf32>
        %280 = arith.select %234, %279, %26 : tensor<32x32xi1>, tensor<32x32xf32>
        %reshape_42 = tensor.reshape %280(%cst_0) : (tensor<32x32xf32>, tensor<3xi64>) -> tensor<32x4x8xf32>
        %281 = tensor.empty() : tensor<4x32x8xf32>
        %transposed_43 = linalg.transpose ins(%reshape_42 : tensor<32x4x8xf32>) outs(%281 : tensor<4x32x8xf32>) permutation = [1, 0, 2] 
        %reshape_44 = tensor.reshape %transposed_43(%cst) : (tensor<4x32x8xf32>, tensor<4xi64>) -> tensor<4x2x16x8xf32>
        %alloc_45 = memref.alloc() : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc_45 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<7>} : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>
        hivm.hir.copy ins(%reshape_44 : tensor<4x2x16x8xf32>) outs(%alloc_45 : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>)
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 0
        %alloc_46 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_46 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<16>} : memref<32x128xf32, #hivm.address_space<ub>>
        %282 = math.exp2 %inserted_slice : tensor<32x128xf32>
        %283 = arith.divsi %arg22, %c32_i32 : i32
        %284 = arith.remsi %arg22, %c32_i32 : i32
        %285 = arith.divsi %arg20, %c2_i32 : i32
        %286 = arith.remsi %arg20, %c2_i32 : i32
        %287 = arith.muli %283, %arg16 : i32
        %288 = arith.muli %arg21, %c64_i32 : i32
        %289 = arith.muli %286, %c32_i32 : i32
        %290 = arith.addi %288, %289 : i32
        %291 = arith.index_cast %290 : i32 to index
        %292 = arith.muli %285, %c128_i32 : i32
        %293 = arith.index_cast %292 : i32 to index
        %294 = arith.muli %287, %c32_i32 : i32
        %295 = arith.addi %294, %284 : i32
        %296 = arith.muli %295, %c128_i32 : i32
        %297 = arith.index_cast %296 : i32 to index
        %298 = arith.index_cast %arg16 : i32 to index
        %299 = arith.maxsi %290, %c0_i32 : i32
        %300 = arith.index_cast %299 : i32 to index
        %301 = arith.maxsi %292, %c0_i32 : i32
        %302 = arith.index_cast %301 : i32 to index
        %303 = arith.muli %300, %c4096 : index
        %304 = arith.addi %297, %303 : index
        %305 = arith.addi %304, %302 : index
        %306 = arith.cmpi sge, %291, %c0 : index
        %307 = arith.subi %298, %300 : index
        %308 = arith.maxsi %307, %c0 : index
        %309 = arith.minsi %308, %c32 : index
        %310 = arith.select %306, %309, %c0 : index
        %311 = arith.cmpi ult, %293, %c128 : index
        %312 = arith.select %311, %c128, %c0 : index
        %313 = arith.cmpi slt, %310, %c32 : index
        %314 = arith.cmpi slt, %312, %c128 : index
        %315 = arith.ori %313, %314 : i1
        %reinterpret_cast_47 = memref.reinterpret_cast %arg2 to offset: [%305], sizes: [32, 128], strides: [4096, 1] : memref<?xbf16> to memref<32x128xbf16, strided<[4096, 1], offset: ?>>
        %subview_48 = memref.subview %reinterpret_cast_47[0, 0] [%310, %312] [1, 1] : memref<32x128xbf16, strided<[4096, 1], offset: ?>> to memref<?x?xbf16, strided<[4096, 1], offset: ?>>
        %alloc_49 = memref.alloc() : memref<32x128xbf16>
        annotation.mark %alloc_49 : memref<32x128xbf16>
        scf.if %315 {
          linalg.fill ins(%cst_3 : bf16) outs(%alloc_49 : memref<32x128xbf16>)
        } {hivm.unlikely_condition}
        %subview_50 = memref.subview %alloc_49[0, 0] [%310, %312] [1, 1] : memref<32x128xbf16> to memref<?x?xbf16, strided<[128, 1]>>
        memref.copy %subview_48, %subview_50 : memref<?x?xbf16, strided<[4096, 1], offset: ?>> to memref<?x?xbf16, strided<[128, 1]>>
        %316 = bufferization.to_tensor %alloc_49 restrict writable : memref<32x128xbf16>
        %317 = arith.divsi %arg22, %c32_i32 : i32
        %318 = arith.remsi %arg22, %c32_i32 : i32
        %319 = arith.remsi %arg20, %c2_i32 : i32
        %320 = arith.muli %317, %arg16 : i32
        %321 = arith.muli %arg21, %c64_i32 : i32
        %322 = arith.muli %319, %c32_i32 : i32
        %323 = arith.index_cast %322 : i32 to index
        %324 = arith.addi %321, %322 : i32
        %325 = arith.index_cast %324 : i32 to index
        %326 = arith.muli %320, %c32_i32 : i32
        %327 = arith.addi %326, %318 : i32
        %328 = arith.muli %327, %c64_i32 : i32
        %329 = arith.index_cast %328 : i32 to index
        %330 = arith.index_cast %arg16 : i32 to index
        %331 = arith.maxsi %324, %c0_i32 : i32
        %332 = arith.index_cast %331 : i32 to index
        %333 = arith.cmpi sge, %325, %c0 : index
        %334 = arith.subi %330, %332 : index
        %335 = arith.maxsi %334, %c0 : index
        %336 = arith.minsi %335, %c32 : index
        %337 = arith.select %333, %336, %c0 : index
        %338 = arith.cmpi slt, %337, %c32 : index
        %339 = arith.maxsi %322, %c0_i32 : i32
        %340 = arith.index_cast %339 : i32 to index
        %341 = arith.muli %332, %c2048 : index
        %342 = arith.addi %329, %341 : index
        %343 = arith.addi %342, %340 : index
        %reinterpret_cast_51 = memref.reinterpret_cast %arg6 to offset: [%343], sizes: [32, 32], strides: [2048, 1] : memref<?xf32> to memref<32x32xf32, strided<[2048, 1], offset: ?>>
        %344 = arith.cmpi ult, %323, %c64 : index
        %345 = arith.select %344, %c32, %c0 : index
        %346 = arith.cmpi slt, %345, %c32 : index
        %347 = arith.ori %338, %346 : i1
        %subview_52 = memref.subview %reinterpret_cast_51[0, 0] [%337, %345] [1, 1] : memref<32x32xf32, strided<[2048, 1], offset: ?>> to memref<?x?xf32, strided<[2048, 1], offset: ?>>
        %alloc_53 = memref.alloc() : memref<32x32xf32>
        annotation.mark %alloc_53 : memref<32x32xf32>
        scf.if %347 {
          linalg.fill ins(%cst_4 : f32) outs(%alloc_53 : memref<32x32xf32>)
        } {hivm.unlikely_condition}
        %subview_54 = memref.subview %alloc_53[0, 0] [%337, %345] [1, 1] : memref<32x32xf32> to memref<?x?xf32, strided<[32, 1]>>
        memref.copy %subview_52, %subview_54 : memref<?x?xf32, strided<[2048, 1], offset: ?>> to memref<?x?xf32, strided<[32, 1]>>
        %348 = bufferization.to_tensor %alloc_53 restrict writable : memref<32x32xf32>
        %transposed_55 = linalg.transpose ins(%348 : tensor<32x32xf32>) outs(%25 : tensor<32x32xf32>) permutation = [1, 0]  {implicit_load_permute}
        %349 = arith.cmpi sle, %broadcasted, %broadcasted_27 : tensor<32x32xi32>
        %350 = arith.select %349, %transposed_55, %26 : tensor<32x32xi1>, tensor<32x32xf32>
        %351 = arith.extf %316 : tensor<32x128xbf16> to tensor<32x128xf32>
        %352 = arith.mulf %351, %282 : tensor<32x128xf32>
        %reshape_56 = tensor.reshape %350(%cst_0) : (tensor<32x32xf32>, tensor<3xi64>) -> tensor<32x4x8xf32>
        %353 = tensor.empty() : tensor<4x32x8xf32>
        %transposed_57 = linalg.transpose ins(%reshape_56 : tensor<32x4x8xf32>) outs(%353 : tensor<4x32x8xf32>) permutation = [1, 0, 2] 
        %reshape_58 = tensor.reshape %transposed_57(%cst) : (tensor<4x32x8xf32>, tensor<4xi64>) -> tensor<4x2x16x8xf32>
        %reshape_59 = tensor.reshape %352(%cst_2) : (tensor<32x128xf32>, tensor<3xi64>) -> tensor<32x16x8xf32>
        %354 = tensor.empty() : tensor<16x32x8xf32>
        %transposed_60 = linalg.transpose ins(%reshape_59 : tensor<32x16x8xf32>) outs(%354 : tensor<16x32x8xf32>) permutation = [1, 0, 2] 
        %reshape_61 = tensor.reshape %transposed_60(%cst_1) : (tensor<16x32x8xf32>, tensor<4xi64>) -> tensor<16x2x16x8xf32>
        %alloc_62 = memref.alloc() : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc_62 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<8>} : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>
        hivm.hir.copy ins(%reshape_58 : tensor<4x2x16x8xf32>) outs(%alloc_62 : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>)
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 1
        %alloc_63 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc_63 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<9>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
        hivm.hir.copy ins(%reshape_61 : tensor<16x2x16x8xf32>) outs(%alloc_63 : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>)
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 6
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 2
        %memspacecast = memref.memory_space_cast %alloc_46 : memref<32x128xf32, #hivm.address_space<ub>> to memref<32x128xf32>
        %355 = bufferization.to_tensor %memspacecast restrict writable : memref<32x128xf32>
        %356 = arith.mulf %355, %282 : tensor<32x128xf32>
        %357 = arith.addf %149#0, %356 : tensor<32x128xf32>
        %alloc_64 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_64 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<17>} : memref<32x128xf32, #hivm.address_space<ub>>
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 2
        %memspacecast_65 = memref.memory_space_cast %alloc_64 : memref<32x128xf32, #hivm.address_space<ub>> to memref<32x128xf32>
        %358 = bufferization.to_tensor %memspacecast_65 restrict writable : memref<32x128xf32>
        %359 = arith.mulf %358, %282 : tensor<32x128xf32>
        %360 = arith.addf %149#1, %359 : tensor<32x128xf32>
        %361 = arith.mulf %360, %244 : tensor<32x128xf32>
        %362 = tensor.empty() : tensor<32xf32>
        %363 = linalg.fill ins(%cst_4 : f32) outs(%362 : tensor<32xf32>) -> tensor<32xf32>
        %reduced = linalg.reduce ins(%361 : tensor<32x128xf32>) outs(%363 : tensor<32xf32>) dimensions = [1] 
          (%in: f32, %init: f32) {
            %571 = arith.addf %in, %init : f32
            linalg.yield %571 : f32
          }
        %broadcasted_66 = linalg.broadcast ins(%114 : tensor<32xf32>) outs(%23 : tensor<32x128xf32>) dimensions = [1] 
        %364 = arith.mulf %360, %broadcasted_66 : tensor<32x128xf32>
        %365 = arith.muli %29, %c128_i32 : i32
        %366 = arith.index_cast %365 : i32 to index
        %367 = arith.muli %32, %c32_i32 : i32
        %368 = arith.addi %367, %28 : i32
        %369 = arith.muli %368, %c128_i32 : i32
        %370 = arith.index_cast %369 : i32 to index
        %371 = arith.index_cast %arg16 : i32 to index
        %372 = arith.maxsi %35, %c0_i32 : i32
        %373 = arith.index_cast %372 : i32 to index
        %374 = arith.maxsi %365, %c0_i32 : i32
        %375 = arith.index_cast %374 : i32 to index
        %376 = arith.cmpi sge, %36, %c0 : index
        %377 = arith.subi %371, %373 : index
        %378 = arith.maxsi %377, %c0 : index
        %379 = arith.minsi %378, %c32 : index
        %380 = arith.select %376, %379, %c0 : index
        %381 = arith.cmpi ult, %366, %c128 : index
        %382 = arith.select %381, %c128, %c0 : index
        %383 = arith.muli %29, %31 : i32
        %384 = arith.addi %383, %32 : i32
        %385 = arith.muli %384, %c32_i32 : i32
        %386 = arith.addi %385, %28 : i32
        %387 = arith.index_cast %386 : i32 to index
        %388 = arith.muli %373, %c4096 : index
        %389 = arith.addi %370, %388 : index
        %390 = arith.addi %389, %375 : index
        %391 = arith.muli %373, %c32 : index
        %392 = arith.divsi %arg22, %c32_i32 : i32
        %393 = arith.remsi %arg22, %c32_i32 : i32
        %394 = arith.divsi %arg20, %c2_i32 : i32
        %395 = arith.remsi %arg20, %c2_i32 : i32
        %396 = arith.muli %392, %arg16 : i32
        %397 = arith.muli %arg21, %c64_i32 : i32
        %398 = arith.muli %395, %c32_i32 : i32
        %399 = arith.addi %397, %398 : i32
        %400 = arith.index_cast %399 : i32 to index
        %401 = arith.muli %394, %c128_i32 : i32
        %402 = arith.index_cast %401 : i32 to index
        %403 = arith.muli %396, %c32_i32 : i32
        %404 = arith.addi %403, %393 : i32
        %405 = arith.muli %404, %c128_i32 : i32
        %406 = arith.index_cast %405 : i32 to index
        %407 = arith.index_cast %arg16 : i32 to index
        %408 = arith.maxsi %399, %c0_i32 : i32
        %409 = arith.index_cast %408 : i32 to index
        %410 = arith.maxsi %401, %c0_i32 : i32
        %411 = arith.index_cast %410 : i32 to index
        %412 = arith.muli %409, %c4096 : index
        %413 = arith.addi %406, %412 : index
        %414 = arith.addi %413, %411 : index
        %415 = arith.cmpi sge, %400, %c0 : index
        %416 = arith.subi %407, %409 : index
        %417 = arith.maxsi %416, %c0 : index
        %418 = arith.minsi %417, %c32 : index
        %419 = arith.select %415, %418, %c0 : index
        %420 = arith.cmpi ult, %402, %c128 : index
        %421 = arith.select %420, %c128, %c0 : index
        %422 = arith.cmpi slt, %419, %c32 : index
        %423 = arith.cmpi slt, %421, %c128 : index
        %424 = arith.ori %422, %423 : i1
        %reinterpret_cast_67 = memref.reinterpret_cast %arg8 to offset: [%414], sizes: [32, 128], strides: [4096, 1] : memref<?xf32> to memref<32x128xf32, strided<[4096, 1], offset: ?>>
        %reinterpret_cast_68 = memref.reinterpret_cast %arg9 to offset: [%390], sizes: [32, 128], strides: [4096, 1] : memref<?xf32> to memref<32x128xf32, strided<[4096, 1], offset: ?>>
        %425 = arith.addi %387, %391 : index
        %reinterpret_cast_69 = memref.reinterpret_cast %arg14 to offset: [%425], sizes: [32], strides: [32] : memref<?xf32> to memref<32xf32, strided<[32], offset: ?>>
        %426 = arith.extf %148 : tensor<32x128xbf16> to tensor<32x128xf32>
        %427 = arith.mulf %426, %357 : tensor<32x128xf32>
        %alloc_70 = memref.alloc() : memref<32x128xf32>
        annotation.mark %alloc_70 : memref<32x128xf32>
        scf.if %424 {
          linalg.fill ins(%cst_4 : f32) outs(%alloc_70 : memref<32x128xf32>)
        } {hivm.unlikely_condition}
        %subview_71 = memref.subview %reinterpret_cast_67[0, 0] [%419, %421] [1, 1] : memref<32x128xf32, strided<[4096, 1], offset: ?>> to memref<?x?xf32, strided<[4096, 1], offset: ?>>
        %subview_72 = memref.subview %alloc_70[0, 0] [%419, %421] [1, 1] : memref<32x128xf32> to memref<?x?xf32, strided<[128, 1]>>
        memref.copy %subview_71, %subview_72 : memref<?x?xf32, strided<[4096, 1], offset: ?>> to memref<?x?xf32, strided<[128, 1]>>
        %428 = bufferization.to_tensor %alloc_70 restrict writable : memref<32x128xf32>
        %429 = arith.addf %357, %428 : tensor<32x128xf32>
        %extracted_slice_73 = tensor.extract_slice %429[0, 0] [%380, %382] [1, 1] : tensor<32x128xf32> to tensor<?x?xf32>
        %subview_74 = memref.subview %reinterpret_cast_68[0, 0] [%380, %382] [1, 1] : memref<32x128xf32, strided<[4096, 1], offset: ?>> to memref<?x?xf32, strided<[4096, 1], offset: ?>>
        bufferization.materialize_in_destination %extracted_slice_73 in writable %subview_74 : (tensor<?x?xf32>, memref<?x?xf32, strided<[4096, 1], offset: ?>>) -> ()
        %extracted_slice_75 = tensor.extract_slice %reduced[0] [%380] [1] : tensor<32xf32> to tensor<?xf32>
        %subview_76 = memref.subview %reinterpret_cast_69[0] [%380] [1] : memref<32xf32, strided<[32], offset: ?>> to memref<?xf32, strided<[32], offset: ?>>
        bufferization.materialize_in_destination %extracted_slice_75 in writable %subview_76 : (tensor<?xf32>, memref<?xf32, strided<[32], offset: ?>>) -> ()
        %430 = arith.divsi %arg22, %c32_i32 : i32
        %431 = arith.remsi %arg22, %c32_i32 : i32
        %432 = arith.remsi %arg20, %c2_i32 : i32
        %433 = arith.muli %430, %arg16 : i32
        %434 = arith.muli %arg21, %c64_i32 : i32
        %435 = arith.muli %432, %c32_i32 : i32
        %436 = arith.addi %434, %435 : i32
        %437 = arith.index_cast %436 : i32 to index
        %438 = arith.muli %433, %c32_i32 : i32
        %439 = arith.addi %438, %431 : i32
        %440 = arith.index_cast %439 : i32 to index
        %441 = arith.index_cast %arg16 : i32 to index
        %442 = arith.maxsi %436, %c0_i32 : i32
        %443 = arith.index_cast %442 : i32 to index
        %444 = arith.cmpi sge, %437, %c0 : index
        %445 = arith.subi %441, %443 : index
        %446 = arith.maxsi %445, %c0 : index
        %447 = arith.minsi %446, %c32 : index
        %448 = arith.select %444, %447, %c0 : index
        %449 = arith.cmpi slt, %448, %c32 : index
        %450 = arith.muli %443, %c32 : index
        %451 = arith.addi %440, %450 : index
        %reinterpret_cast_77 = memref.reinterpret_cast %arg5 to offset: [%451], sizes: [32], strides: [32] : memref<?xf32> to memref<32xf32, strided<[32], offset: ?>>
        %subview_78 = memref.subview %reinterpret_cast_77[0] [%448] [1] : memref<32xf32, strided<[32], offset: ?>> to memref<?xf32, strided<[32], offset: ?>>
        %alloc_79 = memref.alloc() : memref<32xf32>
        annotation.mark %alloc_79 : memref<32xf32>
        scf.if %449 {
          linalg.fill ins(%cst_4 : f32) outs(%alloc_79 : memref<32xf32>)
        } {hivm.unlikely_condition}
        %subview_80 = memref.subview %alloc_79[0] [%448] [1] : memref<32xf32> to memref<?xf32, strided<[1]>>
        memref.copy %subview_78, %subview_80 : memref<?xf32, strided<[32], offset: ?>> to memref<?xf32, strided<[1]>>
        %452 = bufferization.to_tensor %alloc_79 restrict writable : memref<32xf32>
        %453 = arith.divsi %arg22, %c32_i32 : i32
        %454 = arith.remsi %arg22, %c32_i32 : i32
        %455 = arith.remsi %arg20, %c2_i32 : i32
        %456 = arith.muli %453, %arg16 : i32
        %457 = arith.muli %arg21, %c64_i32 : i32
        %458 = arith.muli %455, %c32_i32 : i32
        %459 = arith.index_cast %458 : i32 to index
        %460 = arith.addi %457, %458 : i32
        %461 = arith.index_cast %460 : i32 to index
        %462 = arith.muli %456, %c32_i32 : i32
        %463 = arith.addi %462, %454 : i32
        %464 = arith.muli %463, %c64_i32 : i32
        %465 = arith.index_cast %464 : i32 to index
        %466 = arith.index_cast %arg16 : i32 to index
        %467 = arith.maxsi %460, %c0_i32 : i32
        %468 = arith.index_cast %467 : i32 to index
        %469 = arith.cmpi sge, %461, %c0 : index
        %470 = arith.subi %466, %468 : index
        %471 = arith.maxsi %470, %c0 : index
        %472 = arith.minsi %471, %c32 : index
        %473 = arith.select %469, %472, %c0 : index
        %474 = arith.cmpi slt, %473, %c32 : index
        %475 = arith.maxsi %458, %c0_i32 : i32
        %476 = arith.index_cast %475 : i32 to index
        %477 = arith.muli %468, %c2048 : index
        %478 = arith.addi %465, %477 : index
        %479 = arith.addi %478, %476 : index
        %reinterpret_cast_81 = memref.reinterpret_cast %arg7 to offset: [%479], sizes: [32, 32], strides: [2048, 1] : memref<?xf32> to memref<32x32xf32, strided<[2048, 1], offset: ?>>
        %480 = arith.cmpi ult, %459, %c64 : index
        %481 = arith.select %480, %c32, %c0 : index
        %482 = arith.cmpi slt, %481, %c32 : index
        %483 = arith.ori %474, %482 : i1
        %subview_82 = memref.subview %reinterpret_cast_81[0, 0] [%473, %481] [1, 1] : memref<32x32xf32, strided<[2048, 1], offset: ?>> to memref<?x?xf32, strided<[2048, 1], offset: ?>>
        %alloc_83 = memref.alloc() : memref<32x32xf32>
        annotation.mark %alloc_83 : memref<32x32xf32>
        scf.if %483 {
          linalg.fill ins(%cst_4 : f32) outs(%alloc_83 : memref<32x32xf32>)
        } {hivm.unlikely_condition}
        %subview_84 = memref.subview %alloc_83[0, 0] [%473, %481] [1, 1] : memref<32x32xf32> to memref<?x?xf32, strided<[32, 1]>>
        memref.copy %subview_82, %subview_84 : memref<?x?xf32, strided<[2048, 1], offset: ?>> to memref<?x?xf32, strided<[32, 1]>>
        %484 = bufferization.to_tensor %alloc_83 restrict writable : memref<32x32xf32>
        %transposed_85 = linalg.transpose ins(%484 : tensor<32x32xf32>) outs(%25 : tensor<32x32xf32>) permutation = [1, 0]  {implicit_load_permute}
        %485 = arith.cmpi sle, %broadcasted, %broadcasted_27 : tensor<32x32xi32>
        %486 = arith.select %485, %transposed_85, %26 : tensor<32x32xi1>, tensor<32x32xf32>
        %broadcasted_86 = linalg.broadcast ins(%452 : tensor<32xf32>) outs(%23 : tensor<32x128xf32>) dimensions = [1] 
        %487 = arith.mulf %244, %broadcasted_86 : tensor<32x128xf32>
        %488 = arith.mulf %487, %282 : tensor<32x128xf32>
        %reshape_87 = tensor.reshape %486(%cst_0) : (tensor<32x32xf32>, tensor<3xi64>) -> tensor<32x4x8xf32>
        %489 = tensor.empty() : tensor<4x32x8xf32>
        %transposed_88 = linalg.transpose ins(%reshape_87 : tensor<32x4x8xf32>) outs(%489 : tensor<4x32x8xf32>) permutation = [1, 0, 2] 
        %reshape_89 = tensor.reshape %transposed_88(%cst) : (tensor<4x32x8xf32>, tensor<4xi64>) -> tensor<4x2x16x8xf32>
        %reshape_90 = tensor.reshape %488(%cst_2) : (tensor<32x128xf32>, tensor<3xi64>) -> tensor<32x16x8xf32>
        %490 = tensor.empty() : tensor<16x32x8xf32>
        %transposed_91 = linalg.transpose ins(%reshape_90 : tensor<32x16x8xf32>) outs(%490 : tensor<16x32x8xf32>) permutation = [1, 0, 2] 
        %reshape_92 = tensor.reshape %transposed_91(%cst_1) : (tensor<16x32x8xf32>, tensor<4xi64>) -> tensor<16x2x16x8xf32>
        %alloc_93 = memref.alloc() : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc_93 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<10>} : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>
        hivm.hir.copy ins(%reshape_89 : tensor<4x2x16x8xf32>) outs(%alloc_93 : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>)
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 0
        %alloc_94 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc_94 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<11>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
        hivm.hir.copy ins(%reshape_92 : tensor<16x2x16x8xf32>) outs(%alloc_94 : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>)
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 7
        %alloc_95 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_95 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<18>} : memref<32x128xf32, #hivm.address_space<ub>>
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 2
        %memspacecast_96 = memref.memory_space_cast %alloc_95 : memref<32x128xf32, #hivm.address_space<ub>> to memref<32x128xf32>
        %491 = bufferization.to_tensor %memspacecast_96 restrict writable : memref<32x128xf32>
        %492 = arith.mulf %491, %243 : tensor<32x128xf32>
        %493 = arith.addf %150, %492 : tensor<32x128xf32>
        %alloc_97 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_97 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<19>} : memref<32x128xf32, #hivm.address_space<ub>>
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 2
        %memspacecast_98 = memref.memory_space_cast %alloc_97 : memref<32x128xf32, #hivm.address_space<ub>> to memref<32x128xf32>
        %494 = bufferization.to_tensor %memspacecast_98 restrict writable : memref<32x128xf32>
        %495 = arith.mulf %494, %243 : tensor<32x128xf32>
        %496 = arith.addf %493, %495 : tensor<32x128xf32>
        %497 = arith.divsi %arg22, %c32_i32 : i32
        %498 = arith.remsi %arg22, %c32_i32 : i32
        %499 = arith.divsi %arg20, %c2_i32 : i32
        %500 = arith.remsi %arg20, %c2_i32 : i32
        %501 = arith.muli %497, %arg16 : i32
        %502 = arith.muli %arg21, %c64_i32 : i32
        %503 = arith.muli %500, %c32_i32 : i32
        %504 = arith.addi %502, %503 : i32
        %505 = arith.index_cast %504 : i32 to index
        %506 = arith.muli %499, %c128_i32 : i32
        %507 = arith.index_cast %506 : i32 to index
        %508 = arith.muli %501, %c32_i32 : i32
        %509 = arith.addi %508, %498 : i32
        %510 = arith.muli %509, %c128_i32 : i32
        %511 = arith.index_cast %510 : i32 to index
        %512 = arith.index_cast %arg16 : i32 to index
        %513 = arith.maxsi %504, %c0_i32 : i32
        %514 = arith.index_cast %513 : i32 to index
        %515 = arith.maxsi %506, %c0_i32 : i32
        %516 = arith.index_cast %515 : i32 to index
        %517 = arith.muli %514, %c4096 : index
        %518 = arith.addi %511, %517 : index
        %519 = arith.addi %518, %516 : index
        %520 = arith.cmpi sge, %505, %c0 : index
        %521 = arith.subi %512, %514 : index
        %522 = arith.maxsi %521, %c0 : index
        %523 = arith.minsi %522, %c32 : index
        %524 = arith.select %520, %523, %c0 : index
        %525 = arith.cmpi ult, %507, %c128 : index
        %526 = arith.select %525, %c128, %c0 : index
        %527 = arith.cmpi slt, %524, %c32 : index
        %528 = arith.cmpi slt, %526, %c128 : index
        %529 = arith.ori %527, %528 : i1
        %reinterpret_cast_99 = memref.reinterpret_cast %arg10 to offset: [%519], sizes: [32, 128], strides: [4096, 1] : memref<?xf32> to memref<32x128xf32, strided<[4096, 1], offset: ?>>
        %reinterpret_cast_100 = memref.reinterpret_cast %arg11 to offset: [%390], sizes: [32, 128], strides: [4096, 1] : memref<?xf32> to memref<32x128xf32, strided<[4096, 1], offset: ?>>
        %530 = arith.divsi %arg22, %c32_i32 : i32
        %531 = arith.remsi %arg22, %c32_i32 : i32
        %532 = arith.divsi %arg20, %c2_i32 : i32
        %533 = arith.remsi %arg20, %c2_i32 : i32
        %534 = arith.muli %530, %arg16 : i32
        %535 = arith.muli %arg21, %c64_i32 : i32
        %536 = arith.muli %533, %c32_i32 : i32
        %537 = arith.addi %535, %536 : i32
        %538 = arith.index_cast %537 : i32 to index
        %539 = arith.muli %532, %c128_i32 : i32
        %540 = arith.index_cast %539 : i32 to index
        %541 = arith.muli %534, %c32_i32 : i32
        %542 = arith.addi %541, %531 : i32
        %543 = arith.muli %542, %c128_i32 : i32
        %544 = arith.index_cast %543 : i32 to index
        %545 = arith.index_cast %arg16 : i32 to index
        %546 = arith.maxsi %537, %c0_i32 : i32
        %547 = arith.index_cast %546 : i32 to index
        %548 = arith.maxsi %539, %c0_i32 : i32
        %549 = arith.index_cast %548 : i32 to index
        %550 = arith.muli %547, %c4096 : index
        %551 = arith.addi %544, %550 : index
        %552 = arith.addi %551, %549 : index
        %553 = arith.cmpi sge, %538, %c0 : index
        %554 = arith.subi %545, %547 : index
        %555 = arith.maxsi %554, %c0 : index
        %556 = arith.minsi %555, %c32 : index
        %557 = arith.select %553, %556, %c0 : index
        %558 = arith.cmpi ult, %540, %c128 : index
        %559 = arith.select %558, %c128, %c0 : index
        %560 = arith.cmpi slt, %557, %c32 : index
        %561 = arith.cmpi slt, %559, %c128 : index
        %562 = arith.ori %560, %561 : i1
        %reinterpret_cast_101 = memref.reinterpret_cast %arg12 to offset: [%552], sizes: [32, 128], strides: [4096, 1] : memref<?xf32> to memref<32x128xf32, strided<[4096, 1], offset: ?>>
        %reinterpret_cast_102 = memref.reinterpret_cast %arg13 to offset: [%390], sizes: [32, 128], strides: [4096, 1] : memref<?xf32> to memref<32x128xf32, strided<[4096, 1], offset: ?>>
        %563 = arith.subf %364, %496 : tensor<32x128xf32>
        %564 = arith.mulf %563, %244 : tensor<32x128xf32>
        %alloc_103 = memref.alloc() : memref<32x128xf32>
        annotation.mark %alloc_103 : memref<32x128xf32>
        scf.if %562 {
          linalg.fill ins(%cst_4 : f32) outs(%alloc_103 : memref<32x128xf32>)
        } {hivm.unlikely_condition}
        %subview_104 = memref.subview %reinterpret_cast_101[0, 0] [%557, %559] [1, 1] : memref<32x128xf32, strided<[4096, 1], offset: ?>> to memref<?x?xf32, strided<[4096, 1], offset: ?>>
        %subview_105 = memref.subview %alloc_103[0, 0] [%557, %559] [1, 1] : memref<32x128xf32> to memref<?x?xf32, strided<[128, 1]>>
        memref.copy %subview_104, %subview_105 : memref<?x?xf32, strided<[4096, 1], offset: ?>> to memref<?x?xf32, strided<[128, 1]>>
        %565 = bufferization.to_tensor %alloc_103 restrict writable : memref<32x128xf32>
        %566 = arith.addf %564, %565 : tensor<32x128xf32>
        %567 = arith.addf %427, %566 : tensor<32x128xf32>
        %alloc_106 = memref.alloc() : memref<32x128xf32>
        annotation.mark %alloc_106 : memref<32x128xf32>
        scf.if %529 {
          linalg.fill ins(%cst_4 : f32) outs(%alloc_106 : memref<32x128xf32>)
        } {hivm.unlikely_condition}
        %subview_107 = memref.subview %reinterpret_cast_99[0, 0] [%524, %526] [1, 1] : memref<32x128xf32, strided<[4096, 1], offset: ?>> to memref<?x?xf32, strided<[4096, 1], offset: ?>>
        %subview_108 = memref.subview %alloc_106[0, 0] [%524, %526] [1, 1] : memref<32x128xf32> to memref<?x?xf32, strided<[128, 1]>>
        memref.copy %subview_107, %subview_108 : memref<?x?xf32, strided<[4096, 1], offset: ?>> to memref<?x?xf32, strided<[128, 1]>>
        %568 = bufferization.to_tensor %alloc_106 restrict writable : memref<32x128xf32>
        %569 = arith.addf %364, %568 : tensor<32x128xf32>
        %570 = arith.addf %569, %496 : tensor<32x128xf32>
        %extracted_slice_109 = tensor.extract_slice %570[0, 0] [%380, %382] [1, 1] : tensor<32x128xf32> to tensor<?x?xf32>
        %subview_110 = memref.subview %reinterpret_cast_100[0, 0] [%380, %382] [1, 1] : memref<32x128xf32, strided<[4096, 1], offset: ?>> to memref<?x?xf32, strided<[4096, 1], offset: ?>>
        bufferization.materialize_in_destination %extracted_slice_109 in writable %subview_110 : (tensor<?x?xf32>, memref<?x?xf32, strided<[4096, 1], offset: ?>>) -> ()
        %extracted_slice_111 = tensor.extract_slice %567[0, 0] [%380, %382] [1, 1] : tensor<32x128xf32> to tensor<?x?xf32>
        %subview_112 = memref.subview %reinterpret_cast_102[0, 0] [%380, %382] [1, 1] : memref<32x128xf32, strided<[4096, 1], offset: ?>> to memref<?x?xf32, strided<[4096, 1], offset: ?>>
        bufferization.materialize_in_destination %extracted_slice_111 in writable %subview_112 : (tensor<?x?xf32>, memref<?x?xf32, strided<[4096, 1], offset: ?>>) -> ()
      }
      scope.return
    } {hivm.matmul_limited_in_cube, hivm.tcore_type = #hivm.tcore_type<VECTOR>}
    scope.scope : () -> () {
      %12 = tensor.empty() : tensor<32x128xf32>
      %13 = linalg.fill ins(%cst_4 : f32) outs(%12 : tensor<32x128xf32>) -> tensor<32x128xf32>
      %14 = tensor.empty() : tensor<32x32xf32>
      %15 = arith.divsi %arg22, %c32_i32 : i32
      %16 = arith.remsi %arg22, %c32_i32 : i32
      %17 = arith.remsi %arg20, %c2_i32 : i32
      %18 = arith.muli %15, %arg16 : i32
      %19 = arith.muli %arg21, %c64_i32 : i32
      %20 = arith.muli %17, %c32_i32 : i32
      %21 = arith.index_cast %20 : i32 to index
      %22 = arith.addi %19, %20 : i32
      %23 = arith.index_cast %22 : i32 to index
      %24 = arith.remsi %arg20, %c2_i32 : i32
      %25 = arith.muli %arg21, %c64_i32 : i32
      %26 = arith.muli %24, %c32_i32 : i32
      %27 = arith.addi %25, %26 : i32
      %28 = arith.index_cast %27 : i32 to index
      %29 = arith.cmpi sge, %27, %arg16 : i32
      scf.if %29 {
      } else {
        %30 = arith.muli %18, %c32_i32 : i32
        %31 = arith.addi %30, %16 : i32
        %32 = arith.muli %31, %c64_i32 : i32
        %33 = arith.index_cast %32 : i32 to index
        %34 = arith.index_cast %arg16 : i32 to index
        %35 = arith.maxsi %22, %c0_i32 : i32
        %36 = arith.index_cast %35 : i32 to index
        %37 = arith.cmpi sge, %23, %c0 : index
        %38 = arith.subi %34, %36 : index
        %39 = arith.maxsi %38, %c0 : index
        %40 = arith.minsi %39, %c32 : index
        %41 = arith.select %37, %40, %c0 : index
        %42 = arith.cmpi slt, %41, %c32 : index
        %43 = arith.maxsi %20, %c0_i32 : i32
        %44 = arith.index_cast %43 : i32 to index
        %45 = arith.cmpi ult, %21, %c64 : index
        %46 = arith.select %45, %c32, %c0 : index
        %47 = arith.cmpi slt, %46, %c32 : index
        %48 = arith.index_cast %arg16 : i32 to index
        %49 = arith.maxsi %27, %c0_i32 : i32
        %50 = arith.index_cast %49 : i32 to index
        %51 = arith.cmpi sge, %28, %c0 : index
        %52 = arith.subi %48, %50 : index
        %53 = arith.maxsi %52, %c0 : index
        %54 = arith.minsi %53, %c32 : index
        %55 = arith.select %51, %54, %c0 : index
        %56 = arith.cmpi sgt, %24, %c0_i32 : i32
        %57 = arith.subi %arg16, %25 : i32
        %58 = arith.addi %57, %c31_i32 : i32
        %59 = arith.divsi %58, %c32_i32 : i32
        %60 = arith.minsi %59, %c2_i32 : i32
        %61 = arith.subi %60, %c1_i32 : i32
        %62 = arith.cmpi slt, %24, %61 : i32
        hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 0
        hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 8
        hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 1
        hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 9
        scf.if %56 {
          %83 = tensor.empty() : tensor<32x128xf32>
          %84 = linalg.fill ins(%cst_4 : f32) outs(%83 : tensor<32x128xf32>) -> tensor<32x128xf32>
          %alloc_24 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          %alloc_25 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          annotation.mark %alloc_25 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<20>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          annotation.mark %alloc_24 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          %alloc_26 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          %alloc_27 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          annotation.mark %alloc_27 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<23>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          annotation.mark %alloc_26 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          %85:5 = scf.while (%arg23 = %c0_i32, %arg24 = %84, %arg25 = %84, %arg26 = %c0_i32, %arg27 = %c0_i32) : (i32, tensor<32x128xf32>, tensor<32x128xf32>, i32, i32) -> (i32, tensor<32x128xf32>, tensor<32x128xf32>, i32, i32) {
            %86 = arith.cmpi slt, %arg26, %17 : i32
            %87 = arith.cmpi slt, %arg27, %17 : i32
            %88 = arith.ori %86, %87 : i1
            scf.condition(%88) %arg23, %arg24, %arg25, %arg26, %arg27 : i32, tensor<32x128xf32>, tensor<32x128xf32>, i32, i32
          } do {
          ^bb0(%arg23: i32, %arg24: tensor<32x128xf32>, %arg25: tensor<32x128xf32>, %arg26: i32, %arg27: i32):
            %86 = arith.addi %arg23, %c1_i32 : i32
            %87 = memref.load %0[] : memref<i32, #hivm.address_space<ssbuf>>
            annotation.mark %87 {memref_ext.volatile} : i32
            %88 = memref.load %8[] : memref<i32, #hivm.address_space<ssbuf>>
            annotation.mark %88 {memref_ext.volatile} : i32
            %89 = memref.load %1[] : memref<i32, #hivm.address_space<ssbuf>>
            annotation.mark %89 {memref_ext.volatile} : i32
            %90 = memref.load %9[] : memref<i32, #hivm.address_space<ssbuf>>
            annotation.mark %90 {memref_ext.volatile} : i32
            %true = arith.constant true
            %c0_i32_30 = arith.constant 0 : i32
            %c1_i32_31 = arith.constant 1 : i32
            %91 = arith.subi %87, %88 : i32
            %92 = arith.cmpi sgt, %91, %c0_i32_30 : i32
            %93 = arith.subi %89, %88 : i32
            %94 = arith.cmpi sgt, %93, %c0_i32_30 : i32
            %95 = arith.andi %92, %94 : i1
            %96 = arith.cmpi eq, %87, %89 : i32
            %97 = arith.andi %95, %96 : i1
            %98 = arith.cmpi slt, %arg26, %17 : i32
            %99 = arith.andi %97, %98 : i1
            %100:2 = scf.if %99 -> (tensor<32x128xf32>, i32) {
              %111 = arith.divsi %arg26, %c1_i32 : i32
              %c2_i32_35 = arith.constant 2 : i32
              %112 = arith.remsi %111, %c2_i32_35 : i32
              %c0_i32_36 = arith.constant 0 : i32
              %113 = arith.cmpi eq, %112, %c0_i32_36 : i32
              %114 = arith.muli %arg26, %c32_i32 : i32
              %115 = arith.index_cast %114 : i32 to index
              %116 = arith.maxsi %114, %c0_i32 : i32
              %117 = arith.index_cast %116 : i32 to index
              %118 = arith.muli %50, %c2048 : index
              %119 = arith.addi %33, %118 : index
              %120 = arith.addi %119, %117 : index
              %reinterpret_cast = memref.reinterpret_cast %arg6 to offset: [%120], sizes: [32, 32], strides: [2048, 1] : memref<?xf32> to memref<32x32xf32, strided<[2048, 1], offset: ?>>
              %alloc_37 = memref.alloc() : memref<32x32xf32>
              %121 = arith.cmpi ult, %115, %c64 : index
              %122 = arith.select %121, %c32, %c0 : index
              %123 = arith.cmpi slt, %122, %c32 : index
              %124 = arith.ori %42, %123 : i1
              scf.if %124 {
                linalg.fill ins(%cst_4 : f32) outs(%alloc_37 : memref<32x32xf32>)
              } {hivm.unlikely_condition}
              %subview = memref.subview %reinterpret_cast[0, 0] [%55, %122] [1, 1] : memref<32x32xf32, strided<[2048, 1], offset: ?>> to memref<?x?xf32, strided<[2048, 1], offset: ?>>
              %subview_38 = memref.subview %alloc_37[0, 0] [%55, %122] [1, 1] : memref<32x32xf32> to memref<?x?xf32, strided<[32, 1]>>
              memref.copy %subview, %subview_38 : memref<?x?xf32, strided<[2048, 1], offset: ?>> to memref<?x?xf32, strided<[32, 1]>>
              %125 = bufferization.to_tensor %alloc_37 restrict writable : memref<32x32xf32>
              scf.if %113 {
                hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 0
              } else {
                hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 8
              } {ssbuffer.cross_buffer = 1 : i32}
              %126 = scf.if %113 -> (tensor<32x128xf32>) {
                %130 = hivm.hir.convert_layout %alloc_24 output_shape [32, 128] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>} : (memref<16x2x16x8xf32, #hivm.address_space<cbuf>>) -> memref<32x128xf32, #hivm.address_space<cbuf>>
                %memspacecast_39 = memref.memory_space_cast %130 : memref<32x128xf32, #hivm.address_space<cbuf>> to memref<32x128xf32>
                %131 = bufferization.to_tensor %memspacecast_39 restrict writable : memref<32x128xf32>
                scf.yield %131 : tensor<32x128xf32>
              } else {
                %130 = hivm.hir.convert_layout %alloc_25 output_shape [32, 128] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>} : (memref<16x2x16x8xf32, #hivm.address_space<cbuf>>) -> memref<32x128xf32, #hivm.address_space<cbuf>>
                %memspacecast_39 = memref.memory_space_cast %130 : memref<32x128xf32, #hivm.address_space<cbuf>> to memref<32x128xf32>
                %131 = bufferization.to_tensor %memspacecast_39 restrict writable : memref<32x128xf32>
                scf.yield %131 : tensor<32x128xf32>
              } {ssbuffer.cross_buffer = 1 : i32}
              %127 = linalg.matmul {indexing_maps = [#map1, #map2, #map3], input_precision = "ieee"} ins(%125, %126 : tensor<32x32xf32>, tensor<32x128xf32>) outs(%arg24 : tensor<32x128xf32>) -> tensor<32x128xf32>
              scf.if %113 {
                hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 0
              } else {
                hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 8
              } {ssbuffer.cross_buffer = 1 : i32}
              %128 = arith.addi %88, %c1_i32_31 : i32
              memref.store %128, %8[] : memref<i32, #hivm.address_space<ssbuf>>
              %129 = arith.addi %arg26, %c1_i32 : i32
              scf.yield %127, %129 : tensor<32x128xf32>, i32
            } else {
              scf.yield %arg24, %arg26 : tensor<32x128xf32>, i32
            } {hivm.matmul_limited_in_cube, ssbuffer.if = 13 : i32}
            %true_32 = arith.constant true
            %c0_i32_33 = arith.constant 0 : i32
            %c1_i32_34 = arith.constant 1 : i32
            %101 = arith.subi %87, %90 : i32
            %102 = arith.cmpi sgt, %101, %c0_i32_33 : i32
            %103 = arith.subi %89, %90 : i32
            %104 = arith.cmpi sgt, %103, %c0_i32_33 : i32
            %105 = arith.andi %102, %104 : i1
            %106 = arith.cmpi eq, %87, %89 : i32
            %107 = arith.andi %105, %106 : i1
            %108 = arith.cmpi slt, %arg27, %17 : i32
            %109 = arith.andi %107, %108 : i1
            %110:2 = scf.if %109 -> (tensor<32x128xf32>, i32) {
              %111 = arith.divsi %arg27, %c1_i32 : i32
              %c2_i32_35 = arith.constant 2 : i32
              %112 = arith.remsi %111, %c2_i32_35 : i32
              %c0_i32_36 = arith.constant 0 : i32
              %113 = arith.cmpi eq, %112, %c0_i32_36 : i32
              %114 = arith.muli %arg27, %c32_i32 : i32
              %115 = arith.index_cast %114 : i32 to index
              %116 = arith.maxsi %114, %c0_i32 : i32
              %117 = arith.index_cast %116 : i32 to index
              %118 = arith.muli %50, %c2048 : index
              %119 = arith.addi %33, %118 : index
              %120 = arith.addi %119, %117 : index
              %reinterpret_cast = memref.reinterpret_cast %arg7 to offset: [%120], sizes: [32, 32], strides: [2048, 1] : memref<?xf32> to memref<32x32xf32, strided<[2048, 1], offset: ?>>
              %121 = arith.cmpi ult, %115, %c64 : index
              %122 = arith.select %121, %c32, %c0 : index
              %123 = arith.cmpi slt, %122, %c32 : index
              %124 = arith.ori %42, %123 : i1
              %alloc_37 = memref.alloc() : memref<32x32xf32>
              scf.if %124 {
                linalg.fill ins(%cst_4 : f32) outs(%alloc_37 : memref<32x32xf32>)
              } {hivm.unlikely_condition}
              %subview = memref.subview %reinterpret_cast[0, 0] [%55, %122] [1, 1] : memref<32x32xf32, strided<[2048, 1], offset: ?>> to memref<?x?xf32, strided<[2048, 1], offset: ?>>
              %subview_38 = memref.subview %alloc_37[0, 0] [%55, %122] [1, 1] : memref<32x32xf32> to memref<?x?xf32, strided<[32, 1]>>
              memref.copy %subview, %subview_38 : memref<?x?xf32, strided<[2048, 1], offset: ?>> to memref<?x?xf32, strided<[32, 1]>>
              %125 = bufferization.to_tensor %alloc_37 restrict writable : memref<32x32xf32>
              scf.if %113 {
                hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 1
              } else {
                hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 9
              } {ssbuffer.cross_buffer = 1 : i32}
              %126 = scf.if %113 -> (tensor<32x128xf32>) {
                %130 = hivm.hir.convert_layout %alloc_26 output_shape [32, 128] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>} : (memref<16x2x16x8xf32, #hivm.address_space<cbuf>>) -> memref<32x128xf32, #hivm.address_space<cbuf>>
                %memspacecast_39 = memref.memory_space_cast %130 : memref<32x128xf32, #hivm.address_space<cbuf>> to memref<32x128xf32>
                %131 = bufferization.to_tensor %memspacecast_39 restrict writable : memref<32x128xf32>
                scf.yield %131 : tensor<32x128xf32>
              } else {
                %130 = hivm.hir.convert_layout %alloc_27 output_shape [32, 128] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>} : (memref<16x2x16x8xf32, #hivm.address_space<cbuf>>) -> memref<32x128xf32, #hivm.address_space<cbuf>>
                %memspacecast_39 = memref.memory_space_cast %130 : memref<32x128xf32, #hivm.address_space<cbuf>> to memref<32x128xf32>
                %131 = bufferization.to_tensor %memspacecast_39 restrict writable : memref<32x128xf32>
                scf.yield %131 : tensor<32x128xf32>
              } {ssbuffer.cross_buffer = 1 : i32}
              %127 = linalg.matmul {indexing_maps = [#map1, #map2, #map3], input_precision = "ieee"} ins(%125, %126 : tensor<32x32xf32>, tensor<32x128xf32>) outs(%arg25 : tensor<32x128xf32>) -> tensor<32x128xf32>
              scf.if %113 {
                hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 1
              } else {
                hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 9
              } {ssbuffer.cross_buffer = 1 : i32}
              %128 = arith.addi %90, %c1_i32_34 : i32
              memref.store %128, %9[] : memref<i32, #hivm.address_space<ssbuf>>
              %129 = arith.addi %arg27, %c1_i32 : i32
              scf.yield %127, %129 : tensor<32x128xf32>, i32
            } else {
              scf.yield %arg25, %arg27 : tensor<32x128xf32>, i32
            } {hivm.matmul_limited_in_cube, ssbuffer.if = 15 : i32}
            scf.yield %86, %100#0, %110#0, %100#1, %110#1 : i32, tensor<32x128xf32>, tensor<32x128xf32>, i32, i32
          } attributes {hivm.matmul_limited_in_cube}
          %alloc_28 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
          annotation.mark %alloc_28 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<12>} : memref<32x128xf32, #hivm.address_space<ub>>
          hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%85#1 : tensor<32x128xf32>) outs(%alloc_28 : memref<32x128xf32, #hivm.address_space<ub>>)
          hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 4
          %alloc_29 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
          annotation.mark %alloc_29 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<13>} : memref<32x128xf32, #hivm.address_space<ub>>
          hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%85#2 : tensor<32x128xf32>) outs(%alloc_29 : memref<32x128xf32, #hivm.address_space<ub>>)
          hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 5
        }
        scf.if %62 {
          %83 = arith.addi %24, %c1_i32 : i32
          %alloc_24 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          %alloc_25 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          annotation.mark %alloc_25 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<22>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          annotation.mark %alloc_24 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<2>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          %alloc_26 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          %alloc_27 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          annotation.mark %alloc_27 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<25>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          annotation.mark %alloc_26 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          %alloc_28 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
          %alloc_29 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
          annotation.mark %alloc_29 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<21>} : memref<32x128xf32, #hivm.address_space<ub>>
          annotation.mark %alloc_28 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<14>} : memref<32x128xf32, #hivm.address_space<ub>>
          %alloc_30 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
          %alloc_31 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
          annotation.mark %alloc_31 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<24>} : memref<32x128xf32, #hivm.address_space<ub>>
          annotation.mark %alloc_30 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<15>} : memref<32x128xf32, #hivm.address_space<ub>>
          %84:3 = scf.while (%arg23 = %83, %arg24 = %83, %arg25 = %83) : (i32, i32, i32) -> (i32, i32, i32) {
            %85 = arith.cmpi slt, %arg24, %60 : i32
            %86 = arith.cmpi slt, %arg25, %60 : i32
            %87 = arith.ori %85, %86 : i1
            scf.condition(%87) %arg23, %arg24, %arg25 : i32, i32, i32
          } do {
          ^bb0(%arg23: i32, %arg24: i32, %arg25: i32):
            %85 = arith.addi %arg23, %c1_i32 : i32
            %86 = memref.load %10[] : memref<i32, #hivm.address_space<ssbuf>>
            annotation.mark %86 {memref_ext.volatile} : i32
            %87 = memref.load %6[] : memref<i32, #hivm.address_space<ssbuf>>
            annotation.mark %87 {memref_ext.volatile} : i32
            %88 = memref.load %7[] : memref<i32, #hivm.address_space<ssbuf>>
            annotation.mark %88 {memref_ext.volatile} : i32
            %89 = memref.load %2[] : memref<i32, #hivm.address_space<ssbuf>>
            annotation.mark %89 {memref_ext.volatile} : i32
            %90 = memref.load %3[] : memref<i32, #hivm.address_space<ssbuf>>
            annotation.mark %90 {memref_ext.volatile} : i32
            %91 = memref.load %11[] : memref<i32, #hivm.address_space<ssbuf>>
            annotation.mark %91 {memref_ext.volatile} : i32
            %92 = memref.load %4[] : memref<i32, #hivm.address_space<ssbuf>>
            annotation.mark %92 {memref_ext.volatile} : i32
            %93 = memref.load %5[] : memref<i32, #hivm.address_space<ssbuf>>
            annotation.mark %93 {memref_ext.volatile} : i32
            %true = arith.constant true
            %c0_i32_32 = arith.constant 0 : i32
            %c1_i32_33 = arith.constant 1 : i32
            %94 = arith.subi %86, %87 : i32
            %c2_i32_34 = arith.constant 2 : i32
            %95 = arith.cmpi slt, %94, %c2_i32_34 : i32
            %96 = arith.subi %86, %88 : i32
            %c2_i32_35 = arith.constant 2 : i32
            %97 = arith.cmpi slt, %96, %c2_i32_35 : i32
            %98 = arith.andi %95, %97 : i1
            %99 = arith.subi %89, %86 : i32
            %100 = arith.cmpi sgt, %99, %c0_i32_32 : i32
            %101 = arith.andi %98, %100 : i1
            %102 = arith.subi %90, %86 : i32
            %103 = arith.cmpi sgt, %102, %c0_i32_32 : i32
            %104 = arith.andi %101, %103 : i1
            %105 = arith.cmpi eq, %89, %90 : i32
            %106 = arith.andi %104, %105 : i1
            %107 = arith.cmpi slt, %arg24, %60 : i32
            %108 = arith.andi %106, %107 : i1
            %109 = scf.if %108 -> (i32) {
              %126 = arith.divsi %arg24, %c1_i32 : i32
              %c2_i32_41 = arith.constant 2 : i32
              %127 = arith.remsi %126, %c2_i32_41 : i32
              %c0_i32_42 = arith.constant 0 : i32
              %128 = arith.cmpi eq, %127, %c0_i32_42 : i32
              %129 = arith.muli %arg24, %c32_i32 : i32
              %130 = arith.addi %25, %129 : i32
              %131 = arith.index_cast %130 : i32 to index
              %132 = arith.maxsi %130, %c0_i32 : i32
              %133 = arith.index_cast %132 : i32 to index
              %134 = arith.cmpi sge, %131, %c0 : index
              %135 = arith.subi %48, %133 : index
              %136 = arith.maxsi %135, %c0 : index
              %137 = arith.minsi %136, %c32 : index
              %138 = arith.select %134, %137, %c0 : index
              %139 = arith.cmpi slt, %138, %c32 : index
              %140 = arith.muli %133, %c2048 : index
              %141 = arith.addi %33, %140 : index
              %142 = arith.addi %141, %44 : index
              %reinterpret_cast = memref.reinterpret_cast %arg6 to offset: [%142], sizes: [32, 32], strides: [2048, 1] : memref<?xf32> to memref<32x32xf32, strided<[2048, 1], offset: ?>>
              %alloc_43 = memref.alloc() : memref<32x32xf32>
              %143 = arith.ori %139, %47 : i1
              scf.if %143 {
                linalg.fill ins(%cst_4 : f32) outs(%alloc_43 : memref<32x32xf32>)
              } {hivm.unlikely_condition}
              %subview = memref.subview %reinterpret_cast[0, 0] [%138, %46] [1, 1] : memref<32x32xf32, strided<[2048, 1], offset: ?>> to memref<?x?xf32, strided<[2048, 1], offset: ?>>
              %subview_44 = memref.subview %alloc_43[0, 0] [%138, %46] [1, 1] : memref<32x32xf32> to memref<?x?xf32, strided<[32, 1]>>
              memref.copy %subview, %subview_44 : memref<?x?xf32, strided<[2048, 1], offset: ?>> to memref<?x?xf32, strided<[32, 1]>>
              %144 = bufferization.to_tensor %alloc_43 restrict writable : memref<32x32xf32>
              %transposed = linalg.transpose ins(%144 : tensor<32x32xf32>) outs(%14 : tensor<32x32xf32>) permutation = [1, 0]  {implicit_load_permute}
              %145 = tensor.empty() : tensor<32x128xf32>
              %146 = linalg.fill ins(%cst_4 : f32) outs(%145 : tensor<32x128xf32>) -> tensor<32x128xf32>
              scf.if %128 {
                hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 0
              } else {
                hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 8
              } {ssbuffer.cross_buffer = 1 : i32}
              %147 = scf.if %128 -> (tensor<32x128xf32>) {
                %151 = hivm.hir.convert_layout %alloc_24 output_shape [32, 128] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>} : (memref<16x2x16x8xf32, #hivm.address_space<cbuf>>) -> memref<32x128xf32, #hivm.address_space<cbuf>>
                %memspacecast_45 = memref.memory_space_cast %151 : memref<32x128xf32, #hivm.address_space<cbuf>> to memref<32x128xf32>
                %152 = bufferization.to_tensor %memspacecast_45 restrict writable : memref<32x128xf32>
                scf.yield %152 : tensor<32x128xf32>
              } else {
                %151 = hivm.hir.convert_layout %alloc_25 output_shape [32, 128] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>} : (memref<16x2x16x8xf32, #hivm.address_space<cbuf>>) -> memref<32x128xf32, #hivm.address_space<cbuf>>
                %memspacecast_45 = memref.memory_space_cast %151 : memref<32x128xf32, #hivm.address_space<cbuf>> to memref<32x128xf32>
                %152 = bufferization.to_tensor %memspacecast_45 restrict writable : memref<32x128xf32>
                scf.yield %152 : tensor<32x128xf32>
              } {ssbuffer.cross_buffer = 1 : i32}
              %148 = linalg.matmul {indexing_maps = [#map1, #map2, #map3], input_precision = "ieee"} ins(%transposed, %147 : tensor<32x32xf32>, tensor<32x128xf32>) outs(%146 : tensor<32x128xf32>) -> tensor<32x128xf32>
              scf.if %128 {
                hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 2
              } else {
                hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 10
              } {ssbuffer.cross_buffer = 1 : i32}
              scf.if %128 {
                hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%148 : tensor<32x128xf32>) outs(%alloc_28 : memref<32x128xf32, #hivm.address_space<ub>>)
              } else {
                hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%148 : tensor<32x128xf32>) outs(%alloc_29 : memref<32x128xf32, #hivm.address_space<ub>>)
              } {ssbuffer.cross_buffer = 1 : i32}
              scf.if %128 {
                hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 2
              } else {
                hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 10
              } {ssbuffer.cross_buffer = 1 : i32}
              scf.if %128 {
                hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 0
              } else {
                hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 8
              } {ssbuffer.cross_buffer = 1 : i32}
              %149 = arith.addi %86, %c1_i32_33 : i32
              memref.store %149, %10[] : memref<i32, #hivm.address_space<ssbuf>>
              %150 = arith.addi %arg24, %c1_i32 : i32
              scf.yield %150 : i32
            } else {
              scf.yield %arg24 : i32
            } {hivm.matmul_limited_in_cube, ssbuffer.if = 17 : i32}
            %true_36 = arith.constant true
            %c0_i32_37 = arith.constant 0 : i32
            %c1_i32_38 = arith.constant 1 : i32
            %110 = arith.subi %91, %87 : i32
            %c2_i32_39 = arith.constant 2 : i32
            %111 = arith.cmpi slt, %110, %c2_i32_39 : i32
            %112 = arith.subi %91, %88 : i32
            %c2_i32_40 = arith.constant 2 : i32
            %113 = arith.cmpi slt, %112, %c2_i32_40 : i32
            %114 = arith.andi %111, %113 : i1
            %115 = arith.subi %92, %91 : i32
            %116 = arith.cmpi sgt, %115, %c0_i32_37 : i32
            %117 = arith.andi %114, %116 : i1
            %118 = arith.subi %93, %91 : i32
            %119 = arith.cmpi sgt, %118, %c0_i32_37 : i32
            %120 = arith.andi %117, %119 : i1
            %121 = arith.cmpi eq, %92, %93 : i32
            %122 = arith.andi %120, %121 : i1
            %123 = arith.cmpi slt, %arg25, %60 : i32
            %124 = arith.andi %122, %123 : i1
            %125 = scf.if %124 -> (i32) {
              %126 = arith.divsi %arg25, %c1_i32 : i32
              %c2_i32_41 = arith.constant 2 : i32
              %127 = arith.remsi %126, %c2_i32_41 : i32
              %c0_i32_42 = arith.constant 0 : i32
              %128 = arith.cmpi eq, %127, %c0_i32_42 : i32
              %129 = arith.muli %arg25, %c32_i32 : i32
              %130 = arith.addi %25, %129 : i32
              %131 = arith.index_cast %130 : i32 to index
              %132 = arith.maxsi %130, %c0_i32 : i32
              %133 = arith.index_cast %132 : i32 to index
              %134 = arith.cmpi sge, %131, %c0 : index
              %135 = arith.subi %48, %133 : index
              %136 = arith.maxsi %135, %c0 : index
              %137 = arith.minsi %136, %c32 : index
              %138 = arith.select %134, %137, %c0 : index
              %139 = arith.cmpi slt, %138, %c32 : index
              %140 = arith.muli %133, %c2048 : index
              %141 = arith.addi %33, %140 : index
              %142 = arith.addi %141, %44 : index
              %143 = arith.ori %139, %47 : i1
              %reinterpret_cast = memref.reinterpret_cast %arg7 to offset: [%142], sizes: [32, 32], strides: [2048, 1] : memref<?xf32> to memref<32x32xf32, strided<[2048, 1], offset: ?>>
              %alloc_43 = memref.alloc() : memref<32x32xf32>
              scf.if %143 {
                linalg.fill ins(%cst_4 : f32) outs(%alloc_43 : memref<32x32xf32>)
              } {hivm.unlikely_condition}
              %subview = memref.subview %reinterpret_cast[0, 0] [%138, %46] [1, 1] : memref<32x32xf32, strided<[2048, 1], offset: ?>> to memref<?x?xf32, strided<[2048, 1], offset: ?>>
              %subview_44 = memref.subview %alloc_43[0, 0] [%138, %46] [1, 1] : memref<32x32xf32> to memref<?x?xf32, strided<[32, 1]>>
              memref.copy %subview, %subview_44 : memref<?x?xf32, strided<[2048, 1], offset: ?>> to memref<?x?xf32, strided<[32, 1]>>
              %144 = bufferization.to_tensor %alloc_43 restrict writable : memref<32x32xf32>
              %transposed = linalg.transpose ins(%144 : tensor<32x32xf32>) outs(%14 : tensor<32x32xf32>) permutation = [1, 0]  {implicit_load_permute}
              %145 = tensor.empty() : tensor<32x128xf32>
              %146 = linalg.fill ins(%cst_4 : f32) outs(%145 : tensor<32x128xf32>) -> tensor<32x128xf32>
              scf.if %128 {
                hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 1
              } else {
                hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 9
              } {ssbuffer.cross_buffer = 1 : i32}
              %147 = scf.if %128 -> (tensor<32x128xf32>) {
                %151 = hivm.hir.convert_layout %alloc_26 output_shape [32, 128] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>} : (memref<16x2x16x8xf32, #hivm.address_space<cbuf>>) -> memref<32x128xf32, #hivm.address_space<cbuf>>
                %memspacecast_45 = memref.memory_space_cast %151 : memref<32x128xf32, #hivm.address_space<cbuf>> to memref<32x128xf32>
                %152 = bufferization.to_tensor %memspacecast_45 restrict writable : memref<32x128xf32>
                scf.yield %152 : tensor<32x128xf32>
              } else {
                %151 = hivm.hir.convert_layout %alloc_27 output_shape [32, 128] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>} : (memref<16x2x16x8xf32, #hivm.address_space<cbuf>>) -> memref<32x128xf32, #hivm.address_space<cbuf>>
                %memspacecast_45 = memref.memory_space_cast %151 : memref<32x128xf32, #hivm.address_space<cbuf>> to memref<32x128xf32>
                %152 = bufferization.to_tensor %memspacecast_45 restrict writable : memref<32x128xf32>
                scf.yield %152 : tensor<32x128xf32>
              } {ssbuffer.cross_buffer = 1 : i32}
              %148 = linalg.matmul {indexing_maps = [#map1, #map2, #map3], input_precision = "ieee"} ins(%transposed, %147 : tensor<32x32xf32>, tensor<32x128xf32>) outs(%146 : tensor<32x128xf32>) -> tensor<32x128xf32>
              scf.if %128 {
                hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 3
              } else {
                hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 11
              } {ssbuffer.cross_buffer = 1 : i32}
              scf.if %128 {
                hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%148 : tensor<32x128xf32>) outs(%alloc_30 : memref<32x128xf32, #hivm.address_space<ub>>)
              } else {
                hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%148 : tensor<32x128xf32>) outs(%alloc_31 : memref<32x128xf32, #hivm.address_space<ub>>)
              } {ssbuffer.cross_buffer = 1 : i32}
              scf.if %128 {
                hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 3
              } else {
                hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 11
              } {ssbuffer.cross_buffer = 1 : i32}
              scf.if %128 {
                hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 1
              } else {
                hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 9
              } {ssbuffer.cross_buffer = 1 : i32}
              %149 = arith.addi %91, %c1_i32_38 : i32
              memref.store %149, %11[] : memref<i32, #hivm.address_space<ssbuf>>
              %150 = arith.addi %arg25, %c1_i32 : i32
              scf.yield %150 : i32
            } else {
              scf.yield %arg25 : i32
            } {hivm.matmul_limited_in_cube, ssbuffer.if = 19 : i32}
            scf.yield %85, %109, %125 : i32, i32, i32
          }
        }
        hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 3
        hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 11
        hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 2
        hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 10
        %alloc = memref.alloc() : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>} : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>
        %alloc_6 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc_6 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<5>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
        %alloc_7 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc_7 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<6>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
        %alloc_8 = memref.alloc() : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc_8 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<7>} : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>
        hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 1
        %63 = hivm.hir.convert_layout %alloc output_shape [32, 32] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>} : (memref<4x2x16x8xf32, #hivm.address_space<cbuf>>) -> memref<32x32xf32, #hivm.address_space<cbuf>>
        %memspacecast = memref.memory_space_cast %63 : memref<32x32xf32, #hivm.address_space<cbuf>> to memref<32x32xf32>
        %64 = bufferization.to_tensor %memspacecast restrict writable : memref<32x32xf32>
        hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 6
        %65 = hivm.hir.convert_layout %alloc_6 output_shape [32, 128] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>} : (memref<16x2x16x8xf32, #hivm.address_space<cbuf>>) -> memref<32x128xf32, #hivm.address_space<cbuf>>
        %memspacecast_9 = memref.memory_space_cast %65 : memref<32x128xf32, #hivm.address_space<cbuf>> to memref<32x128xf32>
        %66 = bufferization.to_tensor %memspacecast_9 restrict writable : memref<32x128xf32>
        %67 = linalg.matmul {indexing_maps = [#map1, #map2, #map3], input_precision = "ieee"} ins(%64, %66 : tensor<32x32xf32>, tensor<32x128xf32>) outs(%13 : tensor<32x128xf32>) -> tensor<32x128xf32>
        %alloc_10 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_10 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<16>} : memref<32x128xf32, #hivm.address_space<ub>>
        hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%67 : tensor<32x128xf32>) outs(%alloc_10 : memref<32x128xf32, #hivm.address_space<ub>>)
        hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 2
        %alloc_11 = memref.alloc() : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc_11 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<8>} : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>
        %alloc_12 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc_12 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<9>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
        %68 = hivm.hir.convert_layout %alloc_7 output_shape [32, 128] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>} : (memref<16x2x16x8xf32, #hivm.address_space<cbuf>>) -> memref<32x128xf32, #hivm.address_space<cbuf>>
        %memspacecast_13 = memref.memory_space_cast %68 : memref<32x128xf32, #hivm.address_space<cbuf>> to memref<32x128xf32>
        %69 = bufferization.to_tensor %memspacecast_13 restrict writable : memref<32x128xf32>
        hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 0
        %70 = hivm.hir.convert_layout %alloc_8 output_shape [32, 32] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>} : (memref<4x2x16x8xf32, #hivm.address_space<cbuf>>) -> memref<32x32xf32, #hivm.address_space<cbuf>>
        %memspacecast_14 = memref.memory_space_cast %70 : memref<32x32xf32, #hivm.address_space<cbuf>> to memref<32x32xf32>
        %71 = bufferization.to_tensor %memspacecast_14 restrict writable : memref<32x32xf32>
        %72 = linalg.matmul {indexing_maps = [#map1, #map2, #map3], input_precision = "ieee"} ins(%71, %69 : tensor<32x32xf32>, tensor<32x128xf32>) outs(%13 : tensor<32x128xf32>) -> tensor<32x128xf32>
        %alloc_15 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_15 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<17>} : memref<32x128xf32, #hivm.address_space<ub>>
        hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%72 : tensor<32x128xf32>) outs(%alloc_15 : memref<32x128xf32, #hivm.address_space<ub>>)
        hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 2
        %alloc_16 = memref.alloc() : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc_16 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<10>} : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>
        %alloc_17 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc_17 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<11>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
        hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 1
        %73 = hivm.hir.convert_layout %alloc_11 output_shape [32, 32] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>} : (memref<4x2x16x8xf32, #hivm.address_space<cbuf>>) -> memref<32x32xf32, #hivm.address_space<cbuf>>
        %memspacecast_18 = memref.memory_space_cast %73 : memref<32x32xf32, #hivm.address_space<cbuf>> to memref<32x32xf32>
        %74 = bufferization.to_tensor %memspacecast_18 restrict writable : memref<32x32xf32>
        hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 6
        %75 = hivm.hir.convert_layout %alloc_12 output_shape [32, 128] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>} : (memref<16x2x16x8xf32, #hivm.address_space<cbuf>>) -> memref<32x128xf32, #hivm.address_space<cbuf>>
        %memspacecast_19 = memref.memory_space_cast %75 : memref<32x128xf32, #hivm.address_space<cbuf>> to memref<32x128xf32>
        %76 = bufferization.to_tensor %memspacecast_19 restrict writable : memref<32x128xf32>
        %77 = linalg.matmul {indexing_maps = [#map1, #map2, #map3], input_precision = "ieee"} ins(%74, %76 : tensor<32x32xf32>, tensor<32x128xf32>) outs(%13 : tensor<32x128xf32>) -> tensor<32x128xf32>
        %alloc_20 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_20 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<18>} : memref<32x128xf32, #hivm.address_space<ub>>
        hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%77 : tensor<32x128xf32>) outs(%alloc_20 : memref<32x128xf32, #hivm.address_space<ub>>)
        hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 2
        hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 0
        %78 = hivm.hir.convert_layout %alloc_16 output_shape [32, 32] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>} : (memref<4x2x16x8xf32, #hivm.address_space<cbuf>>) -> memref<32x32xf32, #hivm.address_space<cbuf>>
        %memspacecast_21 = memref.memory_space_cast %78 : memref<32x32xf32, #hivm.address_space<cbuf>> to memref<32x32xf32>
        %79 = bufferization.to_tensor %memspacecast_21 restrict writable : memref<32x32xf32>
        hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 7
        %80 = hivm.hir.convert_layout %alloc_17 output_shape [32, 128] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>} : (memref<16x2x16x8xf32, #hivm.address_space<cbuf>>) -> memref<32x128xf32, #hivm.address_space<cbuf>>
        %memspacecast_22 = memref.memory_space_cast %80 : memref<32x128xf32, #hivm.address_space<cbuf>> to memref<32x128xf32>
        %81 = bufferization.to_tensor %memspacecast_22 restrict writable : memref<32x128xf32>
        %82 = linalg.matmul {indexing_maps = [#map1, #map2, #map3], input_precision = "ieee"} ins(%79, %81 : tensor<32x32xf32>, tensor<32x128xf32>) outs(%13 : tensor<32x128xf32>) -> tensor<32x128xf32>
        %alloc_23 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_23 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<19>} : memref<32x128xf32, #hivm.address_space<ub>>
        hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%82 : tensor<32x128xf32>) outs(%alloc_23 : memref<32x128xf32, #hivm.address_space<ub>>)
        hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 2
      }
      scope.return
    } {hivm.matmul_limited_in_cube, hivm.tcore_type = #hivm.tcore_type<CUBE>}
    return
  }
}

