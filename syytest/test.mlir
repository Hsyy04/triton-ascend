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
        %92 = arith.subi %arg16, %35 : i32
        %93 = arith.subi %92, %c1_i32 : i32
        %94 = arith.minsi %93, %c16_i32 : i32
        %95 = arith.trunci %94 : i32 to i16
        %96 = tensor.empty() : tensor<1x128xi16>
        %97 = linalg.fill ins(%95 : i16) outs(%96 : tensor<1x128xi16>) -> tensor<1x128xi16>
        %98 = func.call @triton_gather(%84, %97, %c0_i32) : (tensor<32x128xf32>, tensor<1x128xi16>, i32) -> tensor<1x128xf32>
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 2
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 11
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 3
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 12
        %99:2 = scf.if %85 -> (tensor<32x128xf32>, tensor<32x128xf32>) {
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
          annotation.mark %alloc_121 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<24>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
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
                hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 9
              } {ssbuffer.cross_buffer = 1 : i32}
              scf.if %614 {
                hivm.hir.copy ins(%reshape_142 : tensor<16x2x16x8xf32>) outs(%alloc_118 : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>)
              } else {
                hivm.hir.copy ins(%reshape_142 : tensor<16x2x16x8xf32>) outs(%alloc_119 : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>)
              } {ssbuffer.cross_buffer = 1 : i32}
              scf.if %614 {
                hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 0
              } else {
                hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 9
              } {ssbuffer.cross_buffer = 1 : i32}
              scf.if %614 {
                hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 1
              } else {
                hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 10
              } {ssbuffer.cross_buffer = 1 : i32}
              scf.if %614 {
                hivm.hir.copy ins(%reshape_142 : tensor<16x2x16x8xf32>) outs(%alloc_120 : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>)
              } else {
                hivm.hir.copy ins(%reshape_142 : tensor<16x2x16x8xf32>) outs(%alloc_121 : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>)
              } {ssbuffer.cross_buffer = 1 : i32}
              scf.if %614 {
                hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 1
              } else {
                hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 10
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
          %c96_i64 = arith.constant 96 : i64
          %c104_i64 = arith.constant 104 : i64
          %counter_dq_addr = arith.addi %c96_i64, %13 : i64
          %counter_dq = hivm.hir.pointer_cast(%counter_dq_addr) : memref<i32, #hivm.address_space<ssbuf>>
          %counter_dk_addr = arith.addi %c104_i64, %13 : i64
          %counter_dk = hivm.hir.pointer_cast(%counter_dk_addr) : memref<i32, #hivm.address_space<ssbuf>>
          hivm.hir.sync_block_wait[<VECTOR>, <PIPE_S>, <PIPE_S>] flag = 14
          %counter_dq_value = memref.load %counter_dq[] : memref<i32, #hivm.address_space<ssbuf>>
          annotation.mark %counter_dq_value {memref_ext.volatile} : i32
          %counter_dk_value = memref.load %counter_dk[] : memref<i32, #hivm.address_space<ssbuf>>
          annotation.mark %counter_dk_value {memref_ext.volatile} : i32
          %has_dq_matmul = arith.cmpi sgt, %counter_dq_value, %c0_i32 : i32
          %has_dk_matmul = arith.cmpi sgt, %counter_dk_value, %c0_i32 : i32
          %588 = scf.if %has_dq_matmul -> (tensor<32x128xf32>) {
            hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 5
            %memspacecast_124 = memref.memory_space_cast %alloc_123 : memref<32x128xf32, #hivm.address_space<ub>> to memref<32x128xf32>
            %dq_result = bufferization.to_tensor %memspacecast_124 restrict writable : memref<32x128xf32>
            scf.yield %dq_result : tensor<32x128xf32>
          } else {
            scf.yield %24 : tensor<32x128xf32>
          }
          %589 = scf.if %has_dk_matmul -> (tensor<32x128xf32>) {
            hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 4
            %memspacecast_125 = memref.memory_space_cast %alloc_122 : memref<32x128xf32, #hivm.address_space<ub>> to memref<32x128xf32>
            %dk_result = bufferization.to_tensor %memspacecast_125 restrict writable : memref<32x128xf32>
            scf.yield %dk_result : tensor<32x128xf32>
          } else {
            scf.yield %24 : tensor<32x128xf32>
          }
          %590 = arith.cmpi sgt, %30, %c0_i32 : i32
          %591 = arith.cmpi sgt, %30, %c0_i32 : i32
          %592 = arith.subf %84, %broadcasted_117 : tensor<32x128xf32>
          %593 = math.exp2 %592 : tensor<32x128xf32>
          %594 = linalg.fill ins(%cst_4 : f32) outs(%589 : tensor<32x128xf32>) -> tensor<32x128xf32>
          %595 = arith.select %590, %589, %594 : tensor<32x128xf32>
          %596 = linalg.fill ins(%cst_4 : f32) outs(%588 : tensor<32x128xf32>) -> tensor<32x128xf32>
          %597 = arith.select %591, %588, %596 : tensor<32x128xf32>
          %598 = arith.mulf %597, %593 : tensor<32x128xf32>
          %599 = arith.mulf %595, %593 : tensor<32x128xf32>
          scf.yield %598, %599 : tensor<32x128xf32>, tensor<32x128xf32>
        } else {
          scf.yield %24, %24 : tensor<32x128xf32>, tensor<32x128xf32>
        }
        %100 = tensor.empty() : tensor<32xi32>
        %101 = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%100 : tensor<32xi32>) attrs =  {tt.from_make_range, tt.make_range_offset = 0 : index, tt.make_range_size = 32 : index} {
        ^bb0(%out: i32):
          %571 = linalg.index 0 : index
          %572 = arith.index_cast %571 : index to i32
          linalg.yield %572 : i32
        } -> tensor<32xi32>
        %102 = arith.divsi %arg22, %c32_i32 : i32
        %103 = arith.remsi %arg22, %c32_i32 : i32
        %104 = arith.divsi %arg20, %c2_i32 : i32
        %105 = arith.remsi %arg20, %c2_i32 : i32
        %106 = arith.muli %102, %arg16 : i32
        %107 = arith.muli %arg21, %c64_i32 : i32
        %108 = arith.muli %105, %c32_i32 : i32
        %109 = arith.addi %107, %108 : i32
        %110 = arith.index_cast %109 : i32 to index
        %111 = arith.muli %104, %c128_i32 : i32
        %112 = arith.index_cast %111 : i32 to index
        %113 = arith.muli %106, %c32_i32 : i32
        %114 = arith.addi %113, %103 : i32
        %115 = arith.muli %114, %c128_i32 : i32
        %116 = arith.index_cast %115 : i32 to index
        %117 = arith.index_cast %arg16 : i32 to index
        %118 = arith.maxsi %109, %c0_i32 : i32
        %119 = arith.index_cast %118 : i32 to index
        %120 = arith.maxsi %111, %c0_i32 : i32
        %121 = arith.index_cast %120 : i32 to index
        %122 = arith.muli %119, %c4096 : index
        %123 = arith.addi %116, %122 : index
        %124 = arith.addi %123, %121 : index
        %125 = arith.cmpi sge, %110, %c0 : index
        %126 = arith.subi %117, %119 : index
        %127 = arith.maxsi %126, %c0 : index
        %128 = arith.minsi %127, %c32 : index
        %129 = arith.select %125, %128, %c0 : index
        %130 = arith.cmpi ult, %112, %c128 : index
        %131 = arith.select %130, %c128, %c0 : index
        %132 = arith.cmpi slt, %129, %c32 : index
        %133 = arith.cmpi slt, %131, %c128 : index
        %134 = arith.ori %132, %133 : i1
        %reinterpret_cast_11 = memref.reinterpret_cast %arg3 to offset: [%124], sizes: [32, 128], strides: [4096, 1] : memref<?xbf16> to memref<32x128xbf16, strided<[4096, 1], offset: ?>>
        %alloc_12 = memref.alloc() : memref<32x128xbf16>
        annotation.mark %alloc_12 : memref<32x128xbf16>
        scf.if %134 {
          linalg.fill ins(%cst_3 : bf16) outs(%alloc_12 : memref<32x128xbf16>)
        } {hivm.unlikely_condition}
        %subview_13 = memref.subview %reinterpret_cast_11[0, 0] [%129, %131] [1, 1] : memref<32x128xbf16, strided<[4096, 1], offset: ?>> to memref<?x?xbf16, strided<[4096, 1], offset: ?>>
        %subview_14 = memref.subview %alloc_12[0, 0] [%129, %131] [1, 1] : memref<32x128xbf16> to memref<?x?xbf16, strided<[128, 1]>>
        memref.copy %subview_13, %subview_14 : memref<?x?xbf16, strided<[4096, 1], offset: ?>> to memref<?x?xbf16, strided<[128, 1]>>
        %135 = bufferization.to_tensor %alloc_12 restrict writable : memref<32x128xbf16>
        %136 = arith.divsi %arg22, %c32_i32 : i32
        %137 = arith.remsi %arg22, %c32_i32 : i32
        %138 = arith.remsi %arg20, %c2_i32 : i32
        %139 = arith.muli %136, %arg16 : i32
        %140 = arith.muli %arg21, %c64_i32 : i32
        %141 = arith.muli %138, %c32_i32 : i32
        %142 = arith.index_cast %141 : i32 to index
        %143 = arith.addi %140, %141 : i32
        %144 = arith.index_cast %143 : i32 to index
        %145 = arith.muli %139, %c32_i32 : i32
        %146 = arith.addi %145, %137 : i32
        %147 = arith.muli %146, %c64_i32 : i32
        %148 = arith.index_cast %147 : i32 to index
        %149 = arith.index_cast %arg16 : i32 to index
        %150 = arith.maxsi %143, %c0_i32 : i32
        %151 = arith.index_cast %150 : i32 to index
        %152 = arith.cmpi sge, %144, %c0 : index
        %153 = arith.subi %149, %151 : index
        %154 = arith.maxsi %153, %c0 : index
        %155 = arith.minsi %154, %c32 : index
        %156 = arith.select %152, %155, %c0 : index
        %157 = arith.cmpi slt, %156, %c32 : index
        %158 = arith.maxsi %141, %c0_i32 : i32
        %159 = arith.index_cast %158 : i32 to index
        %160 = arith.muli %151, %c2048 : index
        %161 = arith.addi %148, %160 : index
        %162 = arith.addi %161, %159 : index
        %reinterpret_cast_15 = memref.reinterpret_cast %arg6 to offset: [%162], sizes: [32, 32], strides: [2048, 1] : memref<?xf32> to memref<32x32xf32, strided<[2048, 1], offset: ?>>
        %alloc_16 = memref.alloc() : memref<32x32xf32>
        annotation.mark %alloc_16 : memref<32x32xf32>
        %163 = arith.cmpi ult, %142, %c64 : index
        %164 = arith.select %163, %c32, %c0 : index
        %165 = arith.cmpi slt, %164, %c32 : index
        %166 = arith.ori %157, %165 : i1
        scf.if %166 {
          linalg.fill ins(%cst_4 : f32) outs(%alloc_16 : memref<32x32xf32>)
        } {hivm.unlikely_condition}
        %subview_17 = memref.subview %reinterpret_cast_15[0, 0] [%156, %164] [1, 1] : memref<32x32xf32, strided<[2048, 1], offset: ?>> to memref<?x?xf32, strided<[2048, 1], offset: ?>>
        %subview_18 = memref.subview %alloc_16[0, 0] [%156, %164] [1, 1] : memref<32x32xf32> to memref<?x?xf32, strided<[32, 1]>>
        memref.copy %subview_17, %subview_18 : memref<?x?xf32, strided<[2048, 1], offset: ?>> to memref<?x?xf32, strided<[32, 1]>>
        %167 = bufferization.to_tensor %alloc_16 restrict writable : memref<32x32xf32>
        %expanded = tensor.expand_shape %101 [[0, 1]] output_shape [1, 32] : tensor<32xi32> into tensor<1x32xi32>
        %168 = tensor.empty() : tensor<32x32xi32>
        %broadcasted = linalg.broadcast ins(%101 : tensor<32xi32>) outs(%168 : tensor<32x32xi32>) dimensions = [1] 
        %broadcasted_19 = linalg.broadcast ins(%101 : tensor<32xi32>) outs(%168 : tensor<32x32xi32>) dimensions = [0] 
        %169 = arith.cmpi sge, %broadcasted, %broadcasted_19 : tensor<32x32xi32>
        %170 = tensor.empty() : tensor<1x32xi32>
        %171 = linalg.fill ins(%35 : i32) outs(%170 : tensor<1x32xi32>) -> tensor<1x32xi32>
        %172 = arith.addi %171, %expanded : tensor<1x32xi32>
        %173 = linalg.fill ins(%arg16 : i32) outs(%170 : tensor<1x32xi32>) -> tensor<1x32xi32>
        %174 = arith.cmpi slt, %172, %173 : tensor<1x32xi32>
        %175 = tensor.empty() : tensor<32x32xi1>
        %collapsed = tensor.collapse_shape %174 [[0, 1]] : tensor<1x32xi1> into tensor<32xi1>
        %broadcasted_20 = linalg.broadcast ins(%collapsed : tensor<32xi1>) outs(%175 : tensor<32x32xi1>) dimensions = [0] 
        %176 = arith.andi %169, %broadcasted_20 : tensor<32x32xi1>
        %177 = arith.select %176, %167, %26 : tensor<32x32xi1>, tensor<32x32xf32>
        %collapsed_21 = tensor.collapse_shape %98 [[0, 1]] : tensor<1x128xf32> into tensor<128xf32>
        %broadcasted_22 = linalg.broadcast ins(%collapsed_21 : tensor<128xf32>) outs(%23 : tensor<32x128xf32>) dimensions = [0] 
        %178 = arith.subf %84, %broadcasted_22 : tensor<32x128xf32>
        %179 = arith.addi %36, %c32 : index
        %180 = arith.maxsi %36, %45 : index
        %181 = arith.minsi %179, %180 : index
        %182 = arith.subi %181, %36 : index
        %183 = arith.subi %c32, %182 : index
        %extracted_slice = tensor.extract_slice %24[%182, 0] [%183, 128] [1, 1] : tensor<32x128xf32> to tensor<?x128xf32>
        %inserted_slice = tensor.insert_slice %extracted_slice into %178[%182, 0] [%183, 128] [1, 1] : tensor<?x128xf32> into tensor<32x128xf32>
        %184 = arith.subf %24, %inserted_slice : tensor<32x128xf32>
        %185 = math.exp2 %184 : tensor<32x128xf32>
        %186 = arith.extf %135 : tensor<32x128xbf16> to tensor<32x128xf32>
        %187 = arith.mulf %186, %185 : tensor<32x128xf32>
        %188 = arith.divsi %arg22, %c32_i32 : i32
        %189 = arith.remsi %arg22, %c32_i32 : i32
        %190 = arith.remsi %arg20, %c2_i32 : i32
        %191 = arith.muli %188, %arg16 : i32
        %192 = arith.muli %arg21, %c64_i32 : i32
        %193 = arith.muli %190, %c32_i32 : i32
        %194 = arith.index_cast %193 : i32 to index
        %195 = arith.addi %192, %193 : i32
        %196 = arith.index_cast %195 : i32 to index
        %197 = arith.muli %191, %c32_i32 : i32
        %198 = arith.addi %197, %189 : i32
        %199 = arith.muli %198, %c64_i32 : i32
        %200 = arith.index_cast %199 : i32 to index
        %201 = arith.index_cast %arg16 : i32 to index
        %202 = arith.maxsi %195, %c0_i32 : i32
        %203 = arith.index_cast %202 : i32 to index
        %204 = arith.cmpi sge, %196, %c0 : index
        %205 = arith.subi %201, %203 : index
        %206 = arith.maxsi %205, %c0 : index
        %207 = arith.minsi %206, %c32 : index
        %208 = arith.select %204, %207, %c0 : index
        %209 = arith.cmpi slt, %208, %c32 : index
        %210 = arith.maxsi %193, %c0_i32 : i32
        %211 = arith.index_cast %210 : i32 to index
        %212 = arith.muli %203, %c2048 : index
        %213 = arith.addi %200, %212 : index
        %214 = arith.addi %213, %211 : index
        %reinterpret_cast_23 = memref.reinterpret_cast %arg7 to offset: [%214], sizes: [32, 32], strides: [2048, 1] : memref<?xf32> to memref<32x32xf32, strided<[2048, 1], offset: ?>>
        %215 = arith.cmpi ult, %194, %c64 : index
        %216 = arith.select %215, %c32, %c0 : index
        %217 = arith.cmpi slt, %216, %c32 : index
        %218 = arith.ori %209, %217 : i1
        %alloc_24 = memref.alloc() : memref<32x32xf32>
        annotation.mark %alloc_24 : memref<32x32xf32>
        scf.if %218 {
          linalg.fill ins(%cst_4 : f32) outs(%alloc_24 : memref<32x32xf32>)
        } {hivm.unlikely_condition}
        %subview_25 = memref.subview %reinterpret_cast_23[0, 0] [%208, %216] [1, 1] : memref<32x32xf32, strided<[2048, 1], offset: ?>> to memref<?x?xf32, strided<[2048, 1], offset: ?>>
        %subview_26 = memref.subview %alloc_24[0, 0] [%208, %216] [1, 1] : memref<32x32xf32> to memref<?x?xf32, strided<[32, 1]>>
        memref.copy %subview_25, %subview_26 : memref<?x?xf32, strided<[2048, 1], offset: ?>> to memref<?x?xf32, strided<[32, 1]>>
        %219 = bufferization.to_tensor %alloc_24 restrict writable : memref<32x32xf32>
        %220 = arith.select %176, %219, %26 : tensor<32x32xi1>, tensor<32x32xf32>
        // Diagonal QK: return dq before publishing the second input pair.
        %224 = math.exp2 %inserted_slice : tensor<32x128xf32>
        %reshape_28 = tensor.reshape %187(%cst_2) : (tensor<32x128xf32>, tensor<3xi64>) -> tensor<32x16x8xf32>
        %222 = tensor.empty() : tensor<16x32x8xf32>
        %transposed_29 = linalg.transpose ins(%reshape_28 : tensor<32x16x8xf32>) outs(%222 : tensor<16x32x8xf32>) permutation = [1, 0, 2] 
        %reshape_30 = tensor.reshape %transposed_29(%cst_1) : (tensor<16x32x8xf32>, tensor<4xi64>) -> tensor<16x2x16x8xf32>
        %alloc_35 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc_35 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
        hivm.hir.copy ins(%reshape_30 : tensor<16x2x16x8xf32>) outs(%alloc_35 : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>)
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 7
        %reshape = tensor.reshape %177(%cst_0) : (tensor<32x32xf32>, tensor<3xi64>) -> tensor<32x4x8xf32>
        %221 = tensor.empty() : tensor<4x32x8xf32>
        %transposed = linalg.transpose ins(%reshape : tensor<32x4x8xf32>) outs(%221 : tensor<4x32x8xf32>) permutation = [1, 0, 2] 
        %reshape_27 = tensor.reshape %transposed(%cst) : (tensor<4x32x8xf32>, tensor<4xi64>) -> tensor<4x2x16x8xf32>
        %alloc_34 = memref.alloc() : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc_34 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<2>} : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>
        hivm.hir.copy ins(%reshape_27 : tensor<4x2x16x8xf32>) outs(%alloc_34 : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>)
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 6
        %alloc_55 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_55 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<14>} : memref<32x128xf32, #hivm.address_space<ub>>
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 8
        %memspacecast_57 = memref.memory_space_cast %alloc_55 : memref<32x128xf32, #hivm.address_space<ub>> to memref<32x128xf32>
        %298 = bufferization.to_tensor %memspacecast_57 restrict writable : memref<32x128xf32>
        %489 = arith.mulf %298, %224 : tensor<32x128xf32>
        %490 = arith.addf %99#0, %489 : tensor<32x128xf32>
        // The first FIX wait closes the handshake. Reuse flags 7, 6 and 8 for dk.
        %alloc_36 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc_36 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
        hivm.hir.copy ins(%reshape_30 : tensor<16x2x16x8xf32>) outs(%alloc_36 : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>)
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 7
        %reshape_31 = tensor.reshape %220(%cst_0) : (tensor<32x32xf32>, tensor<3xi64>) -> tensor<32x4x8xf32>
        %223 = tensor.empty() : tensor<4x32x8xf32>
        %transposed_32 = linalg.transpose ins(%reshape_31 : tensor<32x4x8xf32>) outs(%223 : tensor<4x32x8xf32>) permutation = [1, 0, 2] 
        %reshape_33 = tensor.reshape %transposed_32(%cst) : (tensor<4x32x8xf32>, tensor<4xi64>) -> tensor<4x2x16x8xf32>
        %alloc_37 = memref.alloc() : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc_37 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<5>} : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>
        hivm.hir.copy ins(%reshape_33 : tensor<4x2x16x8xf32>) outs(%alloc_37 : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>)
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 6
        %alloc_56 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_56 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<15>} : memref<32x128xf32, #hivm.address_space<ub>>
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 8
        %memspacecast = memref.memory_space_cast %alloc_56 : memref<32x128xf32, #hivm.address_space<ub>> to memref<32x128xf32>
        %297 = bufferization.to_tensor %memspacecast restrict writable : memref<32x128xf32>
        %491 = arith.mulf %297, %224 : tensor<32x128xf32>
        %492 = arith.addf %99#1, %491 : tensor<32x128xf32>
        %299 = arith.muli %29, %c128_i32 : i32
        %300 = arith.index_cast %299 : i32 to index
        %301 = arith.muli %32, %c32_i32 : i32
        %302 = arith.addi %301, %28 : i32
        %303 = arith.muli %302, %c128_i32 : i32
        %304 = arith.index_cast %303 : i32 to index
        %305 = arith.index_cast %arg16 : i32 to index
        %306 = arith.maxsi %35, %c0_i32 : i32
        %307 = arith.index_cast %306 : i32 to index
        %308 = arith.maxsi %299, %c0_i32 : i32
        %309 = arith.index_cast %308 : i32 to index
        %310 = arith.cmpi sge, %36, %c0 : index
        %311 = arith.subi %305, %307 : index
        %312 = arith.maxsi %311, %c0 : index
        %313 = arith.minsi %312, %c32 : index
        %314 = arith.select %310, %313, %c0 : index
        %315 = arith.cmpi ult, %300, %c128 : index
        %316 = arith.select %315, %c128, %c0 : index
        %317 = arith.muli %29, %31 : i32
        %318 = arith.addi %317, %32 : i32
        %319 = arith.muli %318, %c32_i32 : i32
        %320 = arith.addi %319, %28 : i32
        %321 = arith.index_cast %320 : i32 to index
        %322 = arith.muli %307, %c4096 : index
        %323 = arith.addi %304, %322 : index
        %324 = arith.addi %323, %309 : index
        %325 = arith.muli %307, %c32 : index
        %326 = arith.divsi %arg22, %c32_i32 : i32
        %327 = arith.remsi %arg22, %c32_i32 : i32
        %328 = arith.remsi %arg20, %c2_i32 : i32
        %329 = arith.muli %326, %arg16 : i32
        %330 = arith.muli %arg21, %c64_i32 : i32
        %331 = arith.muli %328, %c32_i32 : i32
        %332 = arith.addi %330, %331 : i32
        %333 = arith.index_cast %332 : i32 to index
        %334 = arith.muli %329, %c32_i32 : i32
        %335 = arith.addi %334, %327 : i32
        %336 = arith.index_cast %335 : i32 to index
        %337 = arith.index_cast %arg16 : i32 to index
        %338 = arith.maxsi %332, %c0_i32 : i32
        %339 = arith.index_cast %338 : i32 to index
        %340 = arith.cmpi sge, %333, %c0 : index
        %341 = arith.subi %337, %339 : index
        %342 = arith.maxsi %341, %c0 : index
        %343 = arith.minsi %342, %c32 : index
        %344 = arith.select %340, %343, %c0 : index
        %345 = arith.cmpi slt, %344, %c32 : index
        %346 = arith.muli %339, %c32 : index
        %347 = arith.addi %336, %346 : index
        %reinterpret_cast_58 = memref.reinterpret_cast %arg5 to offset: [%347], sizes: [32], strides: [32] : memref<?xf32> to memref<32xf32, strided<[32], offset: ?>>
        %alloc_59 = memref.alloc() : memref<32xf32>
        annotation.mark %alloc_59 : memref<32xf32>
        scf.if %345 {
          linalg.fill ins(%cst_4 : f32) outs(%alloc_59 : memref<32xf32>)
        } {hivm.unlikely_condition}
        %subview_60 = memref.subview %reinterpret_cast_58[0] [%344] [1] : memref<32xf32, strided<[32], offset: ?>> to memref<?xf32, strided<[32], offset: ?>>
        %subview_61 = memref.subview %alloc_59[0] [%344] [1] : memref<32xf32> to memref<?xf32, strided<[1]>>
        memref.copy %subview_60, %subview_61 : memref<?xf32, strided<[32], offset: ?>> to memref<?xf32, strided<[1]>>
        %348 = bufferization.to_tensor %alloc_59 restrict writable : memref<32xf32>
        %349 = arith.divsi %arg22, %c32_i32 : i32
        %350 = arith.remsi %arg22, %c32_i32 : i32
        %351 = arith.divsi %arg20, %c2_i32 : i32
        %352 = arith.remsi %arg20, %c2_i32 : i32
        %353 = arith.muli %349, %arg16 : i32
        %354 = arith.muli %arg21, %c64_i32 : i32
        %355 = arith.muli %352, %c32_i32 : i32
        %356 = arith.addi %354, %355 : i32
        %357 = arith.index_cast %356 : i32 to index
        %358 = arith.muli %351, %c128_i32 : i32
        %359 = arith.index_cast %358 : i32 to index
        %360 = arith.muli %353, %c32_i32 : i32
        %361 = arith.addi %360, %350 : i32
        %362 = arith.muli %361, %c128_i32 : i32
        %363 = arith.index_cast %362 : i32 to index
        %364 = arith.index_cast %arg16 : i32 to index
        %365 = arith.maxsi %356, %c0_i32 : i32
        %366 = arith.index_cast %365 : i32 to index
        %367 = arith.maxsi %358, %c0_i32 : i32
        %368 = arith.index_cast %367 : i32 to index
        %369 = arith.muli %366, %c4096 : index
        %370 = arith.addi %363, %369 : index
        %371 = arith.addi %370, %368 : index
        %372 = arith.cmpi sge, %357, %c0 : index
        %373 = arith.subi %364, %366 : index
        %374 = arith.maxsi %373, %c0 : index
        %375 = arith.minsi %374, %c32 : index
        %376 = arith.select %372, %375, %c0 : index
        %377 = arith.cmpi ult, %359, %c128 : index
        %378 = arith.select %377, %c128, %c0 : index
        %379 = arith.cmpi slt, %376, %c32 : index
        %380 = arith.cmpi slt, %378, %c128 : index
        %381 = arith.ori %379, %380 : i1
        %reinterpret_cast_62 = memref.reinterpret_cast %arg2 to offset: [%371], sizes: [32, 128], strides: [4096, 1] : memref<?xbf16> to memref<32x128xbf16, strided<[4096, 1], offset: ?>>
        %alloc_63 = memref.alloc() : memref<32x128xbf16>
        annotation.mark %alloc_63 : memref<32x128xbf16>
        scf.if %381 {
          linalg.fill ins(%cst_3 : bf16) outs(%alloc_63 : memref<32x128xbf16>)
        } {hivm.unlikely_condition}
        %subview_64 = memref.subview %reinterpret_cast_62[0, 0] [%376, %378] [1, 1] : memref<32x128xbf16, strided<[4096, 1], offset: ?>> to memref<?x?xbf16, strided<[4096, 1], offset: ?>>
        %subview_65 = memref.subview %alloc_63[0, 0] [%376, %378] [1, 1] : memref<32x128xbf16> to memref<?x?xbf16, strided<[128, 1]>>
        memref.copy %subview_64, %subview_65 : memref<?x?xbf16, strided<[4096, 1], offset: ?>> to memref<?x?xbf16, strided<[128, 1]>>
        %382 = bufferization.to_tensor %alloc_63 restrict writable : memref<32x128xbf16>
        %383 = tensor.empty() : tensor<32xf32>
        %384 = linalg.fill ins(%cst_4 : f32) outs(%383 : tensor<32xf32>) -> tensor<32xf32>
        %broadcasted_66 = linalg.broadcast ins(%348 : tensor<32xf32>) outs(%23 : tensor<32x128xf32>) dimensions = [1] 
        %reinterpret_cast_67 = memref.reinterpret_cast %arg9 to offset: [%324], sizes: [32, 128], strides: [4096, 1] : memref<?xf32> to memref<32x128xf32, strided<[4096, 1], offset: ?>>
        %385 = arith.addi %321, %325 : index
        %reinterpret_cast_68 = memref.reinterpret_cast %arg14 to offset: [%385], sizes: [32], strides: [32] : memref<?xf32> to memref<32xf32, strided<[32], offset: ?>>
        %386 = arith.extf %382 : tensor<32x128xbf16> to tensor<32x128xf32>
        %387 = arith.divsi %arg22, %c32_i32 : i32
        %388 = arith.remsi %arg22, %c32_i32 : i32
        %389 = arith.divsi %arg20, %c2_i32 : i32
        %390 = arith.remsi %arg20, %c2_i32 : i32
        %391 = arith.muli %387, %arg16 : i32
        %392 = arith.muli %arg21, %c64_i32 : i32
        %393 = arith.muli %390, %c32_i32 : i32
        %394 = arith.addi %392, %393 : i32
        %395 = arith.index_cast %394 : i32 to index
        %396 = arith.muli %389, %c128_i32 : i32
        %397 = arith.index_cast %396 : i32 to index
        %398 = arith.muli %391, %c32_i32 : i32
        %399 = arith.addi %398, %388 : i32
        %400 = arith.muli %399, %c128_i32 : i32
        %401 = arith.index_cast %400 : i32 to index
        %402 = arith.index_cast %arg16 : i32 to index
        %403 = arith.maxsi %394, %c0_i32 : i32
        %404 = arith.index_cast %403 : i32 to index
        %405 = arith.maxsi %396, %c0_i32 : i32
        %406 = arith.index_cast %405 : i32 to index
        %407 = arith.muli %404, %c4096 : index
        %408 = arith.addi %401, %407 : index
        %409 = arith.addi %408, %406 : index
        %410 = arith.cmpi sge, %395, %c0 : index
        %411 = arith.subi %402, %404 : index
        %412 = arith.maxsi %411, %c0 : index
        %413 = arith.minsi %412, %c32 : index
        %414 = arith.select %410, %413, %c0 : index
        %415 = arith.cmpi ult, %397, %c128 : index
        %416 = arith.select %415, %c128, %c0 : index
        %417 = arith.cmpi slt, %414, %c32 : index
        %418 = arith.cmpi slt, %416, %c128 : index
        %419 = arith.ori %417, %418 : i1
        %reinterpret_cast_69 = memref.reinterpret_cast %arg8 to offset: [%409], sizes: [32, 128], strides: [4096, 1] : memref<?xf32> to memref<32x128xf32, strided<[4096, 1], offset: ?>>
        %alloc_70 = memref.alloc() : memref<32x128xf32>
        annotation.mark %alloc_70 : memref<32x128xf32>
        scf.if %419 {
          linalg.fill ins(%cst_4 : f32) outs(%alloc_70 : memref<32x128xf32>)
        } {hivm.unlikely_condition}
        %subview_71 = memref.subview %reinterpret_cast_69[0, 0] [%414, %416] [1, 1] : memref<32x128xf32, strided<[4096, 1], offset: ?>> to memref<?x?xf32, strided<[4096, 1], offset: ?>>
        %subview_72 = memref.subview %alloc_70[0, 0] [%414, %416] [1, 1] : memref<32x128xf32> to memref<?x?xf32, strided<[128, 1]>>
        memref.copy %subview_71, %subview_72 : memref<?x?xf32, strided<[4096, 1], offset: ?>> to memref<?x?xf32, strided<[128, 1]>>
        %420 = bufferization.to_tensor %alloc_70 restrict writable : memref<32x128xf32>
        %subview_73 = memref.subview %reinterpret_cast_67[0, 0] [%314, %316] [1, 1] : memref<32x128xf32, strided<[4096, 1], offset: ?>> to memref<?x?xf32, strided<[4096, 1], offset: ?>>
        %subview_74 = memref.subview %reinterpret_cast_68[0] [%314] [1] : memref<32xf32, strided<[32], offset: ?>> to memref<?xf32, strided<[32], offset: ?>>
        %reinterpret_cast_75 = memref.reinterpret_cast %arg11 to offset: [%324], sizes: [32, 128], strides: [4096, 1] : memref<?xf32> to memref<32x128xf32, strided<[4096, 1], offset: ?>>
        %reinterpret_cast_76 = memref.reinterpret_cast %arg13 to offset: [%324], sizes: [32, 128], strides: [4096, 1] : memref<?xf32> to memref<32x128xf32, strided<[4096, 1], offset: ?>>
        %subview_85 = memref.subview %reinterpret_cast_75[0, 0] [%314, %316] [1, 1] : memref<32x128xf32, strided<[4096, 1], offset: ?>> to memref<?x?xf32, strided<[4096, 1], offset: ?>>
        %subview_86 = memref.subview %reinterpret_cast_76[0, 0] [%314, %316] [1, 1] : memref<32x128xf32, strided<[4096, 1], offset: ?>> to memref<?x?xf32, strided<[4096, 1], offset: ?>>
        %493 = arith.mulf %492, %186 : tensor<32x128xf32>
        %reduced = linalg.reduce ins(%493 : tensor<32x128xf32>) outs(%384 : tensor<32xf32>) dimensions = [1] 
          (%in: f32, %init: f32) {
            %571 = arith.addf %in, %init : f32
            linalg.yield %571 : f32
          }
        %494 = arith.mulf %492, %broadcasted_66 : tensor<32x128xf32>
        %495 = arith.mulf %386, %490 : tensor<32x128xf32>
        %496 = arith.addf %490, %420 : tensor<32x128xf32>
        %extracted_slice_87 = tensor.extract_slice %496[0, 0] [%314, %316] [1, 1] : tensor<32x128xf32> to tensor<?x?xf32>
        %extracted_slice_88 = tensor.extract_slice %reduced[0] [%314] [1] : tensor<32xf32> to tensor<?xf32>
        bufferization.materialize_in_destination %extracted_slice_87 in writable %subview_73 : (tensor<?x?xf32>, memref<?x?xf32, strided<[4096, 1], offset: ?>>) -> ()
        bufferization.materialize_in_destination %extracted_slice_88 in writable %subview_74 : (tensor<?xf32>, memref<?xf32, strided<[32], offset: ?>>) -> ()
        %497 = scf.if %91 -> (tensor<32x128xf32>) {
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
          %alloc_118 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          %alloc_119 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          annotation.mark %alloc_119 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<23>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          annotation.mark %alloc_118 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<6>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          %alloc_120 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          %alloc_121 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          annotation.mark %alloc_121 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<21>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          annotation.mark %alloc_120 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<7>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          %alloc_122 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
          %alloc_123 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
          annotation.mark %alloc_123 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<22>} : memref<32x128xf32, #hivm.address_space<ub>>
          annotation.mark %alloc_122 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<16>} : memref<32x128xf32, #hivm.address_space<ub>>
          %alloc_124 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
          %alloc_125 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
          annotation.mark %alloc_125 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<25>} : memref<32x128xf32, #hivm.address_space<ub>>
          annotation.mark %alloc_124 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<17>} : memref<32x128xf32, #hivm.address_space<ub>>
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
                hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 9
              } {ssbuffer.cross_buffer = 1 : i32}
              scf.if %637 {
                hivm.hir.copy ins(%reshape_164 : tensor<16x2x16x8xf32>) outs(%alloc_118 : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>)
              } else {
                hivm.hir.copy ins(%reshape_164 : tensor<16x2x16x8xf32>) outs(%alloc_119 : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>)
              } {ssbuffer.cross_buffer = 1 : i32}
              scf.if %637 {
                hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 0
              } else {
                hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 9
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
                hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 10
              } {ssbuffer.cross_buffer = 1 : i32}
              scf.if %637 {
                hivm.hir.copy ins(%reshape_162 : tensor<16x2x16x8xf32>) outs(%alloc_120 : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>)
              } else {
                hivm.hir.copy ins(%reshape_162 : tensor<16x2x16x8xf32>) outs(%alloc_121 : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>)
              } {ssbuffer.cross_buffer = 1 : i32}
              scf.if %637 {
                hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 1
              } else {
                hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 10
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
                hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 12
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
                hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 11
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
                hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 11
              } {ssbuffer.cross_buffer = 1 : i32}
              scf.if %637 {
                hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 3
              } else {
                hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 12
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
          %591 = arith.subf %broadcasted_117, %84 : tensor<32x128xf32>
          %592 = math.exp2 %591 : tensor<32x128xf32>
          %594 = arith.mulf %593#1, %592 : tensor<32x128xf32>
          scf.yield %594 : tensor<32x128xf32>
        } else {
          scf.yield %24 : tensor<32x128xf32>
        }
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 1
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 10
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 0
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 9
        // Diagonal KK: produce both inputs of the first matmul after Loop2.
        %225 = arith.divsi %arg22, %c32_i32 : i32
        %226 = arith.remsi %arg22, %c32_i32 : i32
        %227 = arith.divsi %arg20, %c2_i32 : i32
        %228 = arith.remsi %arg20, %c2_i32 : i32
        %229 = arith.muli %225, %arg16 : i32
        %230 = arith.muli %arg21, %c64_i32 : i32
        %231 = arith.muli %228, %c32_i32 : i32
        %232 = arith.addi %230, %231 : i32
        %233 = arith.index_cast %232 : i32 to index
        %234 = arith.muli %227, %c128_i32 : i32
        %235 = arith.index_cast %234 : i32 to index
        %236 = arith.muli %229, %c32_i32 : i32
        %237 = arith.addi %236, %226 : i32
        %238 = arith.muli %237, %c128_i32 : i32
        %239 = arith.index_cast %238 : i32 to index
        %240 = arith.index_cast %arg16 : i32 to index
        %241 = arith.maxsi %232, %c0_i32 : i32
        %242 = arith.index_cast %241 : i32 to index
        %243 = arith.maxsi %234, %c0_i32 : i32
        %244 = arith.index_cast %243 : i32 to index
        %245 = arith.muli %242, %c4096 : index
        %246 = arith.addi %239, %245 : index
        %247 = arith.addi %246, %244 : index
        %248 = arith.cmpi sge, %233, %c0 : index
        %249 = arith.subi %240, %242 : index
        %250 = arith.maxsi %249, %c0 : index
        %251 = arith.minsi %250, %c32 : index
        %252 = arith.select %248, %251, %c0 : index
        %253 = arith.cmpi ult, %235, %c128 : index
        %254 = arith.select %253, %c128, %c0 : index
        %255 = arith.cmpi slt, %252, %c32 : index
        %256 = arith.cmpi slt, %254, %c128 : index
        %257 = arith.ori %255, %256 : i1
        %reinterpret_cast_38 = memref.reinterpret_cast %arg2 to offset: [%247], sizes: [32, 128], strides: [4096, 1] : memref<?xbf16> to memref<32x128xbf16, strided<[4096, 1], offset: ?>>
        %subview_39 = memref.subview %reinterpret_cast_38[0, 0] [%252, %254] [1, 1] : memref<32x128xbf16, strided<[4096, 1], offset: ?>> to memref<?x?xbf16, strided<[4096, 1], offset: ?>>
        %alloc_40 = memref.alloc() : memref<32x128xbf16>
        annotation.mark %alloc_40 : memref<32x128xbf16>
        scf.if %257 {
          linalg.fill ins(%cst_3 : bf16) outs(%alloc_40 : memref<32x128xbf16>)
        } {hivm.unlikely_condition}
        %subview_41 = memref.subview %alloc_40[0, 0] [%252, %254] [1, 1] : memref<32x128xbf16> to memref<?x?xbf16, strided<[128, 1]>>
        memref.copy %subview_39, %subview_41 : memref<?x?xbf16, strided<[4096, 1], offset: ?>> to memref<?x?xbf16, strided<[128, 1]>>
        %258 = bufferization.to_tensor %alloc_40 restrict writable : memref<32x128xbf16>
        %259 = arith.divsi %arg22, %c32_i32 : i32
        %260 = arith.remsi %arg22, %c32_i32 : i32
        %261 = arith.remsi %arg20, %c2_i32 : i32
        %262 = arith.muli %259, %arg16 : i32
        %263 = arith.muli %arg21, %c64_i32 : i32
        %264 = arith.muli %261, %c32_i32 : i32
        %265 = arith.index_cast %264 : i32 to index
        %266 = arith.addi %263, %264 : i32
        %267 = arith.index_cast %266 : i32 to index
        %268 = arith.muli %262, %c32_i32 : i32
        %269 = arith.addi %268, %260 : i32
        %270 = arith.muli %269, %c64_i32 : i32
        %271 = arith.index_cast %270 : i32 to index
        %272 = arith.index_cast %arg16 : i32 to index
        %273 = arith.maxsi %266, %c0_i32 : i32
        %274 = arith.index_cast %273 : i32 to index
        %275 = arith.cmpi sge, %267, %c0 : index
        %276 = arith.subi %272, %274 : index
        %277 = arith.maxsi %276, %c0 : index
        %278 = arith.minsi %277, %c32 : index
        %279 = arith.select %275, %278, %c0 : index
        %280 = arith.cmpi slt, %279, %c32 : index
        %281 = arith.maxsi %264, %c0_i32 : i32
        %282 = arith.index_cast %281 : i32 to index
        %283 = arith.muli %274, %c2048 : index
        %284 = arith.addi %271, %283 : index
        %285 = arith.addi %284, %282 : index
        %reinterpret_cast_42 = memref.reinterpret_cast %arg6 to offset: [%285], sizes: [32, 32], strides: [2048, 1] : memref<?xf32> to memref<32x32xf32, strided<[2048, 1], offset: ?>>
        %286 = arith.cmpi ult, %265, %c64 : index
        %287 = arith.select %286, %c32, %c0 : index
        %288 = arith.cmpi slt, %287, %c32 : index
        %289 = arith.ori %280, %288 : i1
        %subview_43 = memref.subview %reinterpret_cast_42[0, 0] [%279, %287] [1, 1] : memref<32x32xf32, strided<[2048, 1], offset: ?>> to memref<?x?xf32, strided<[2048, 1], offset: ?>>
        %alloc_44 = memref.alloc() : memref<32x32xf32>
        annotation.mark %alloc_44 : memref<32x32xf32>
        scf.if %289 {
          linalg.fill ins(%cst_4 : f32) outs(%alloc_44 : memref<32x32xf32>)
        } {hivm.unlikely_condition}
        %subview_45 = memref.subview %alloc_44[0, 0] [%279, %287] [1, 1] : memref<32x32xf32> to memref<?x?xf32, strided<[32, 1]>>
        memref.copy %subview_43, %subview_45 : memref<?x?xf32, strided<[2048, 1], offset: ?>> to memref<?x?xf32, strided<[32, 1]>>
        %290 = bufferization.to_tensor %alloc_44 restrict writable : memref<32x32xf32>
        %transposed_46 = linalg.transpose ins(%290 : tensor<32x32xf32>) outs(%25 : tensor<32x32xf32>) permutation = [1, 0]  {implicit_load_permute}
        %291 = arith.cmpi sle, %broadcasted, %broadcasted_19 : tensor<32x32xi32>
        %292 = arith.select %291, %transposed_46, %26 : tensor<32x32xi1>, tensor<32x32xf32>
        %293 = arith.extf %258 : tensor<32x128xbf16> to tensor<32x128xf32>
        %294 = arith.mulf %293, %224 : tensor<32x128xf32>
        %reshape_47 = tensor.reshape %292(%cst_0) : (tensor<32x32xf32>, tensor<3xi64>) -> tensor<32x4x8xf32>
        %295 = tensor.empty() : tensor<4x32x8xf32>
        %transposed_48 = linalg.transpose ins(%reshape_47 : tensor<32x4x8xf32>) outs(%295 : tensor<4x32x8xf32>) permutation = [1, 0, 2] 
        %reshape_49 = tensor.reshape %transposed_48(%cst) : (tensor<4x32x8xf32>, tensor<4xi64>) -> tensor<4x2x16x8xf32>
        %reshape_50 = tensor.reshape %294(%cst_2) : (tensor<32x128xf32>, tensor<3xi64>) -> tensor<32x16x8xf32>
        %296 = tensor.empty() : tensor<16x32x8xf32>
        %transposed_51 = linalg.transpose ins(%reshape_50 : tensor<32x16x8xf32>) outs(%296 : tensor<16x32x8xf32>) permutation = [1, 0, 2] 
        %reshape_52 = tensor.reshape %transposed_51(%cst_1) : (tensor<16x32x8xf32>, tensor<4xi64>) -> tensor<16x2x16x8xf32>
        %alloc_53 = memref.alloc() : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc_53 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<8>} : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>
        hivm.hir.copy ins(%reshape_49 : tensor<4x2x16x8xf32>) outs(%alloc_53 : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>)
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 6
        %alloc_54 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc_54 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<9>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
        hivm.hir.copy ins(%reshape_52 : tensor<16x2x16x8xf32>) outs(%alloc_54 : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>)
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 7
        %498 = arith.divsi %arg22, %c32_i32 : i32
        %499 = arith.remsi %arg22, %c32_i32 : i32
        %500 = arith.remsi %arg20, %c2_i32 : i32
        %501 = arith.muli %498, %arg16 : i32
        %502 = arith.muli %arg21, %c64_i32 : i32
        %503 = arith.muli %500, %c32_i32 : i32
        %504 = arith.addi %502, %503 : i32
        %505 = arith.index_cast %504 : i32 to index
        %506 = arith.muli %501, %c32_i32 : i32
        %507 = arith.addi %506, %499 : i32
        %508 = arith.index_cast %507 : i32 to index
        %509 = arith.index_cast %arg16 : i32 to index
        %510 = arith.maxsi %504, %c0_i32 : i32
        %511 = arith.index_cast %510 : i32 to index
        %512 = arith.cmpi sge, %505, %c0 : index
        %513 = arith.subi %509, %511 : index
        %514 = arith.maxsi %513, %c0 : index
        %515 = arith.minsi %514, %c32 : index
        %516 = arith.select %512, %515, %c0 : index
        %517 = arith.cmpi slt, %516, %c32 : index
        %518 = arith.muli %511, %c32 : index
        %519 = arith.addi %508, %518 : index
        %reinterpret_cast_89 = memref.reinterpret_cast %arg5 to offset: [%519], sizes: [32], strides: [32] : memref<?xf32> to memref<32xf32, strided<[32], offset: ?>>
        %subview_90 = memref.subview %reinterpret_cast_89[0] [%516] [1] : memref<32xf32, strided<[32], offset: ?>> to memref<?xf32, strided<[32], offset: ?>>
        %alloc_91 = memref.alloc() : memref<32xf32>
        annotation.mark %alloc_91 : memref<32xf32>
        scf.if %517 {
          linalg.fill ins(%cst_4 : f32) outs(%alloc_91 : memref<32xf32>)
        } {hivm.unlikely_condition}
        %subview_92 = memref.subview %alloc_91[0] [%516] [1] : memref<32xf32> to memref<?xf32, strided<[1]>>
        memref.copy %subview_90, %subview_92 : memref<?xf32, strided<[32], offset: ?>> to memref<?xf32, strided<[1]>>
        %520 = bufferization.to_tensor %alloc_91 restrict writable : memref<32xf32>
        %521 = arith.divsi %arg22, %c32_i32 : i32
        %522 = arith.remsi %arg22, %c32_i32 : i32
        %523 = arith.remsi %arg20, %c2_i32 : i32
        %524 = arith.muli %521, %arg16 : i32
        %525 = arith.muli %arg21, %c64_i32 : i32
        %526 = arith.muli %523, %c32_i32 : i32
        %527 = arith.index_cast %526 : i32 to index
        %528 = arith.addi %525, %526 : i32
        %529 = arith.index_cast %528 : i32 to index
        %530 = arith.muli %524, %c32_i32 : i32
        %531 = arith.addi %530, %522 : i32
        %532 = arith.muli %531, %c64_i32 : i32
        %533 = arith.index_cast %532 : i32 to index
        %534 = arith.index_cast %arg16 : i32 to index
        %535 = arith.maxsi %528, %c0_i32 : i32
        %536 = arith.index_cast %535 : i32 to index
        %537 = arith.cmpi sge, %529, %c0 : index
        %538 = arith.subi %534, %536 : index
        %539 = arith.maxsi %538, %c0 : index
        %540 = arith.minsi %539, %c32 : index
        %541 = arith.select %537, %540, %c0 : index
        %542 = arith.cmpi slt, %541, %c32 : index
        %543 = arith.maxsi %526, %c0_i32 : i32
        %544 = arith.index_cast %543 : i32 to index
        %545 = arith.muli %536, %c2048 : index
        %546 = arith.addi %533, %545 : index
        %547 = arith.addi %546, %544 : index
        %reinterpret_cast_93 = memref.reinterpret_cast %arg7 to offset: [%547], sizes: [32, 32], strides: [2048, 1] : memref<?xf32> to memref<32x32xf32, strided<[2048, 1], offset: ?>>
        %548 = arith.cmpi ult, %527, %c64 : index
        %549 = arith.select %548, %c32, %c0 : index
        %550 = arith.cmpi slt, %549, %c32 : index
        %551 = arith.ori %542, %550 : i1
        %subview_94 = memref.subview %reinterpret_cast_93[0, 0] [%541, %549] [1, 1] : memref<32x32xf32, strided<[2048, 1], offset: ?>> to memref<?x?xf32, strided<[2048, 1], offset: ?>>
        %alloc_95 = memref.alloc() : memref<32x32xf32>
        annotation.mark %alloc_95 : memref<32x32xf32>
        scf.if %551 {
          linalg.fill ins(%cst_4 : f32) outs(%alloc_95 : memref<32x32xf32>)
        } {hivm.unlikely_condition}
        %subview_96 = memref.subview %alloc_95[0, 0] [%541, %549] [1, 1] : memref<32x32xf32> to memref<?x?xf32, strided<[32, 1]>>
        memref.copy %subview_94, %subview_96 : memref<?x?xf32, strided<[2048, 1], offset: ?>> to memref<?x?xf32, strided<[32, 1]>>
        %552 = bufferization.to_tensor %alloc_95 restrict writable : memref<32x32xf32>
        %transposed_97 = linalg.transpose ins(%552 : tensor<32x32xf32>) outs(%25 : tensor<32x32xf32>) permutation = [1, 0]  {implicit_load_permute}
        %553 = arith.cmpi sle, %broadcasted, %broadcasted_19 : tensor<32x32xi32>
        %554 = arith.select %553, %transposed_97, %26 : tensor<32x32xi1>, tensor<32x32xf32>
        %broadcasted_98 = linalg.broadcast ins(%520 : tensor<32xf32>) outs(%23 : tensor<32x128xf32>) dimensions = [1] 
        %555 = arith.mulf %186, %broadcasted_98 : tensor<32x128xf32>
        %556 = arith.mulf %555, %224 : tensor<32x128xf32>
        %reshape_99 = tensor.reshape %554(%cst_0) : (tensor<32x32xf32>, tensor<3xi64>) -> tensor<32x4x8xf32>
        %557 = tensor.empty() : tensor<4x32x8xf32>
        %transposed_100 = linalg.transpose ins(%reshape_99 : tensor<32x4x8xf32>) outs(%557 : tensor<4x32x8xf32>) permutation = [1, 0, 2] 
        %reshape_101 = tensor.reshape %transposed_100(%cst) : (tensor<4x32x8xf32>, tensor<4xi64>) -> tensor<4x2x16x8xf32>
        %reshape_102 = tensor.reshape %556(%cst_2) : (tensor<32x128xf32>, tensor<3xi64>) -> tensor<32x16x8xf32>
        %558 = tensor.empty() : tensor<16x32x8xf32>
        %transposed_103 = linalg.transpose ins(%reshape_102 : tensor<32x16x8xf32>) outs(%558 : tensor<16x32x8xf32>) permutation = [1, 0, 2] 
        %reshape_104 = tensor.reshape %transposed_103(%cst_1) : (tensor<16x32x8xf32>, tensor<4xi64>) -> tensor<16x2x16x8xf32>
        %alloc_105 = memref.alloc() : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc_105 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<10>} : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>
        hivm.hir.copy ins(%reshape_101 : tensor<4x2x16x8xf32>) outs(%alloc_105 : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>)
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 0
        %alloc_106 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc_106 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<11>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
        hivm.hir.copy ins(%reshape_104 : tensor<16x2x16x8xf32>) outs(%alloc_106 : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>)
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 1
        %alloc_107 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_107 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<18>} : memref<32x128xf32, #hivm.address_space<ub>>
        %alloc_108 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_108 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<19>} : memref<32x128xf32, #hivm.address_space<ub>>
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 2
        %memspacecast_109 = memref.memory_space_cast %alloc_108 : memref<32x128xf32, #hivm.address_space<ub>> to memref<32x128xf32>
        %559 = bufferization.to_tensor %memspacecast_109 restrict writable : memref<32x128xf32>
        %memspacecast_110 = memref.memory_space_cast %alloc_107 : memref<32x128xf32, #hivm.address_space<ub>> to memref<32x128xf32>
        %560 = bufferization.to_tensor %memspacecast_110 restrict writable : memref<32x128xf32>
        %561 = arith.mulf %560, %185 : tensor<32x128xf32>
        %562 = arith.addf %497, %561 : tensor<32x128xf32>
        %563 = arith.mulf %559, %185 : tensor<32x128xf32>
        %564 = arith.addf %562, %563 : tensor<32x128xf32>
        %565 = arith.subf %494, %564 : tensor<32x128xf32>
        %566 = arith.mulf %565, %186 : tensor<32x128xf32>
        %421 = arith.divsi %arg22, %c32_i32 : i32
        %422 = arith.remsi %arg22, %c32_i32 : i32
        %423 = arith.divsi %arg20, %c2_i32 : i32
        %424 = arith.remsi %arg20, %c2_i32 : i32
        %425 = arith.muli %421, %arg16 : i32
        %426 = arith.muli %arg21, %c64_i32 : i32
        %427 = arith.muli %424, %c32_i32 : i32
        %428 = arith.addi %426, %427 : i32
        %429 = arith.index_cast %428 : i32 to index
        %430 = arith.muli %423, %c128_i32 : i32
        %431 = arith.index_cast %430 : i32 to index
        %432 = arith.muli %425, %c32_i32 : i32
        %433 = arith.addi %432, %422 : i32
        %434 = arith.muli %433, %c128_i32 : i32
        %435 = arith.index_cast %434 : i32 to index
        %436 = arith.index_cast %arg16 : i32 to index
        %437 = arith.maxsi %428, %c0_i32 : i32
        %438 = arith.index_cast %437 : i32 to index
        %439 = arith.maxsi %430, %c0_i32 : i32
        %440 = arith.index_cast %439 : i32 to index
        %441 = arith.muli %438, %c4096 : index
        %442 = arith.addi %435, %441 : index
        %443 = arith.addi %442, %440 : index
        %444 = arith.cmpi sge, %429, %c0 : index
        %445 = arith.subi %436, %438 : index
        %446 = arith.maxsi %445, %c0 : index
        %447 = arith.minsi %446, %c32 : index
        %448 = arith.select %444, %447, %c0 : index
        %449 = arith.cmpi ult, %431, %c128 : index
        %450 = arith.select %449, %c128, %c0 : index
        %451 = arith.cmpi slt, %448, %c32 : index
        %452 = arith.cmpi slt, %450, %c128 : index
        %453 = arith.ori %451, %452 : i1
        %reinterpret_cast_77 = memref.reinterpret_cast %arg12 to offset: [%443], sizes: [32, 128], strides: [4096, 1] : memref<?xf32> to memref<32x128xf32, strided<[4096, 1], offset: ?>>
        %alloc_78 = memref.alloc() : memref<32x128xf32>
        annotation.mark %alloc_78 : memref<32x128xf32>
        scf.if %453 {
          linalg.fill ins(%cst_4 : f32) outs(%alloc_78 : memref<32x128xf32>)
        } {hivm.unlikely_condition}
        %subview_79 = memref.subview %reinterpret_cast_77[0, 0] [%448, %450] [1, 1] : memref<32x128xf32, strided<[4096, 1], offset: ?>> to memref<?x?xf32, strided<[4096, 1], offset: ?>>
        %subview_80 = memref.subview %alloc_78[0, 0] [%448, %450] [1, 1] : memref<32x128xf32> to memref<?x?xf32, strided<[128, 1]>>
        memref.copy %subview_79, %subview_80 : memref<?x?xf32, strided<[4096, 1], offset: ?>> to memref<?x?xf32, strided<[128, 1]>>
        %454 = bufferization.to_tensor %alloc_78 restrict writable : memref<32x128xf32>
        %567 = arith.addf %566, %454 : tensor<32x128xf32>
        %568 = arith.addf %495, %567 : tensor<32x128xf32>
        %455 = arith.divsi %arg22, %c32_i32 : i32
        %456 = arith.remsi %arg22, %c32_i32 : i32
        %457 = arith.divsi %arg20, %c2_i32 : i32
        %458 = arith.remsi %arg20, %c2_i32 : i32
        %459 = arith.muli %455, %arg16 : i32
        %460 = arith.muli %arg21, %c64_i32 : i32
        %461 = arith.muli %458, %c32_i32 : i32
        %462 = arith.addi %460, %461 : i32
        %463 = arith.index_cast %462 : i32 to index
        %464 = arith.muli %457, %c128_i32 : i32
        %465 = arith.index_cast %464 : i32 to index
        %466 = arith.muli %459, %c32_i32 : i32
        %467 = arith.addi %466, %456 : i32
        %468 = arith.muli %467, %c128_i32 : i32
        %469 = arith.index_cast %468 : i32 to index
        %470 = arith.index_cast %arg16 : i32 to index
        %471 = arith.maxsi %462, %c0_i32 : i32
        %472 = arith.index_cast %471 : i32 to index
        %473 = arith.maxsi %464, %c0_i32 : i32
        %474 = arith.index_cast %473 : i32 to index
        %475 = arith.muli %472, %c4096 : index
        %476 = arith.addi %469, %475 : index
        %477 = arith.addi %476, %474 : index
        %478 = arith.cmpi sge, %463, %c0 : index
        %479 = arith.subi %470, %472 : index
        %480 = arith.maxsi %479, %c0 : index
        %481 = arith.minsi %480, %c32 : index
        %482 = arith.select %478, %481, %c0 : index
        %483 = arith.cmpi ult, %465, %c128 : index
        %484 = arith.select %483, %c128, %c0 : index
        %485 = arith.cmpi slt, %482, %c32 : index
        %486 = arith.cmpi slt, %484, %c128 : index
        %487 = arith.ori %485, %486 : i1
        %reinterpret_cast_81 = memref.reinterpret_cast %arg10 to offset: [%477], sizes: [32, 128], strides: [4096, 1] : memref<?xf32> to memref<32x128xf32, strided<[4096, 1], offset: ?>>
        %alloc_82 = memref.alloc() : memref<32x128xf32>
        annotation.mark %alloc_82 : memref<32x128xf32>
        scf.if %487 {
          linalg.fill ins(%cst_4 : f32) outs(%alloc_82 : memref<32x128xf32>)
        } {hivm.unlikely_condition}
        %subview_83 = memref.subview %reinterpret_cast_81[0, 0] [%482, %484] [1, 1] : memref<32x128xf32, strided<[4096, 1], offset: ?>> to memref<?x?xf32, strided<[4096, 1], offset: ?>>
        %subview_84 = memref.subview %alloc_82[0, 0] [%482, %484] [1, 1] : memref<32x128xf32> to memref<?x?xf32, strided<[128, 1]>>
        memref.copy %subview_83, %subview_84 : memref<?x?xf32, strided<[4096, 1], offset: ?>> to memref<?x?xf32, strided<[128, 1]>>
        %488 = bufferization.to_tensor %alloc_82 restrict writable : memref<32x128xf32>
        %569 = arith.addf %494, %488 : tensor<32x128xf32>
        %570 = arith.addf %569, %564 : tensor<32x128xf32>
        %extracted_slice_111 = tensor.extract_slice %570[0, 0] [%314, %316] [1, 1] : tensor<32x128xf32> to tensor<?x?xf32>
        %extracted_slice_112 = tensor.extract_slice %568[0, 0] [%314, %316] [1, 1] : tensor<32x128xf32> to tensor<?x?xf32>
        bufferization.materialize_in_destination %extracted_slice_111 in writable %subview_85 : (tensor<?x?xf32>, memref<?x?xf32, strided<[4096, 1], offset: ?>>) -> ()
        bufferization.materialize_in_destination %extracted_slice_112 in writable %subview_86 : (tensor<?x?xf32>, memref<?x?xf32, strided<[4096, 1], offset: ?>>) -> ()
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
        hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 9
        hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 1
        hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 10
        scf.if %56 {
          %83 = tensor.empty() : tensor<32x128xf32>
          %84 = linalg.fill ins(%cst_4 : f32) outs(%83 : tensor<32x128xf32>) -> tensor<32x128xf32>
          %alloc_24 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          %alloc_25 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          annotation.mark %alloc_25 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<20>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          annotation.mark %alloc_24 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          %alloc_26 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          %alloc_27 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          annotation.mark %alloc_27 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<24>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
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
                hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 9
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
                hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 9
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
                hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 10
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
                hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 10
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
          %alloc_29 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
          annotation.mark %alloc_29 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<13>} : memref<32x128xf32, #hivm.address_space<ub>>
          %c96_i64_cube = arith.constant 96 : i64
          %counter_dq_cube = hivm.hir.pointer_cast(%c96_i64_cube) : memref<i32, #hivm.address_space<ssbuf>>
          memref.store %85#3, %counter_dq_cube[] : memref<i32, #hivm.address_space<ssbuf>>
          %c1120_i64_cube = arith.constant 1120 : i64
          %counter_dq_cube_1 = hivm.hir.pointer_cast(%c1120_i64_cube) : memref<i32, #hivm.address_space<ssbuf>>
          memref.store %85#3, %counter_dq_cube_1[] : memref<i32, #hivm.address_space<ssbuf>>
          %c104_i64_cube = arith.constant 104 : i64
          %counter_dk_cube = hivm.hir.pointer_cast(%c104_i64_cube) : memref<i32, #hivm.address_space<ssbuf>>
          memref.store %85#4, %counter_dk_cube[] : memref<i32, #hivm.address_space<ssbuf>>
          %c1128_i64_cube = arith.constant 1128 : i64
          %counter_dk_cube_1 = hivm.hir.pointer_cast(%c1128_i64_cube) : memref<i32, #hivm.address_space<ssbuf>>
          memref.store %85#4, %counter_dk_cube_1[] : memref<i32, #hivm.address_space<ssbuf>>
          hivm.hir.sync_block_set[<CUBE>, <PIPE_S>, <PIPE_S>] flag = 14
          %dq_matmul_ran = arith.cmpi sgt, %85#3, %c0_i32 : i32
          scf.if %dq_matmul_ran {
            hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%85#1 : tensor<32x128xf32>) outs(%alloc_29 : memref<32x128xf32, #hivm.address_space<ub>>)
            hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 5
          }
          %dk_matmul_ran = arith.cmpi sgt, %85#4, %c0_i32 : i32
          scf.if %dk_matmul_ran {
            hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%85#2 : tensor<32x128xf32>) outs(%alloc_28 : memref<32x128xf32, #hivm.address_space<ub>>)
            hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 4
          }
        }
        %alloc = memref.alloc() : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<2>} : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>
        %alloc_6 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc_6 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
        %alloc_7 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc_7 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
        %alloc_8 = memref.alloc() : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc_8 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<5>} : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>
        hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 7
        %65 = hivm.hir.convert_layout %alloc_6 output_shape [32, 128] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>} : (memref<16x2x16x8xf32, #hivm.address_space<cbuf>>) -> memref<32x128xf32, #hivm.address_space<cbuf>>
        %memspacecast_11 = memref.memory_space_cast %65 : memref<32x128xf32, #hivm.address_space<cbuf>> to memref<32x128xf32>
        %66 = bufferization.to_tensor %memspacecast_11 restrict writable : memref<32x128xf32>
        hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 6
        %63 = hivm.hir.convert_layout %alloc output_shape [32, 32] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>} : (memref<4x2x16x8xf32, #hivm.address_space<cbuf>>) -> memref<32x32xf32, #hivm.address_space<cbuf>>
        %memspacecast = memref.memory_space_cast %63 : memref<32x32xf32, #hivm.address_space<cbuf>> to memref<32x32xf32>
        %64 = bufferization.to_tensor %memspacecast restrict writable : memref<32x32xf32>
        %67 = linalg.matmul {indexing_maps = [#map1, #map2, #map3], input_precision = "ieee"} ins(%64, %66 : tensor<32x32xf32>, tensor<32x128xf32>) outs(%13 : tensor<32x128xf32>) -> tensor<32x128xf32>
        %alloc_12 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_12 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<14>} : memref<32x128xf32, #hivm.address_space<ub>>
        hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%67 : tensor<32x128xf32>) outs(%alloc_12 : memref<32x128xf32, #hivm.address_space<ub>>)
        hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 8
        // Wait for the second K and D copies before reading TCB 4 and 5.
        hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 7
        %68 = hivm.hir.convert_layout %alloc_7 output_shape [32, 128] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>} : (memref<16x2x16x8xf32, #hivm.address_space<cbuf>>) -> memref<32x128xf32, #hivm.address_space<cbuf>>
        %memspacecast_13 = memref.memory_space_cast %68 : memref<32x128xf32, #hivm.address_space<cbuf>> to memref<32x128xf32>
        %69 = bufferization.to_tensor %memspacecast_13 restrict writable : memref<32x128xf32>
        hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 6
        %70 = hivm.hir.convert_layout %alloc_8 output_shape [32, 32] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>} : (memref<4x2x16x8xf32, #hivm.address_space<cbuf>>) -> memref<32x32xf32, #hivm.address_space<cbuf>>
        %memspacecast_14 = memref.memory_space_cast %70 : memref<32x32xf32, #hivm.address_space<cbuf>> to memref<32x32xf32>
        %71 = bufferization.to_tensor %memspacecast_14 restrict writable : memref<32x32xf32>
        %72 = linalg.matmul {indexing_maps = [#map1, #map2, #map3], input_precision = "ieee"} ins(%71, %69 : tensor<32x32xf32>, tensor<32x128xf32>) outs(%13 : tensor<32x128xf32>) -> tensor<32x128xf32>
        %alloc_15 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_15 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<15>} : memref<32x128xf32, #hivm.address_space<ub>>
        hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%72 : tensor<32x128xf32>) outs(%alloc_15 : memref<32x128xf32, #hivm.address_space<ub>>)
        hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 8
        scf.if %62 {
          %83 = arith.addi %24, %c1_i32 : i32
          %alloc_24 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          %alloc_25 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          annotation.mark %alloc_25 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<23>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          annotation.mark %alloc_24 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<6>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          %alloc_26 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          %alloc_27 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          annotation.mark %alloc_27 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<21>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          annotation.mark %alloc_26 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<7>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
          %alloc_28 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
          %alloc_29 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
          annotation.mark %alloc_29 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<22>} : memref<32x128xf32, #hivm.address_space<ub>>
          annotation.mark %alloc_28 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<16>} : memref<32x128xf32, #hivm.address_space<ub>>
          %alloc_30 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
          %alloc_31 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
          annotation.mark %alloc_31 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<25>} : memref<32x128xf32, #hivm.address_space<ub>>
          annotation.mark %alloc_30 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<17>} : memref<32x128xf32, #hivm.address_space<ub>>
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
                hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 9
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
                hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 11
              } {ssbuffer.cross_buffer = 1 : i32}
              scf.if %128 {
                hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%148 : tensor<32x128xf32>) outs(%alloc_28 : memref<32x128xf32, #hivm.address_space<ub>>)
              } else {
                hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%148 : tensor<32x128xf32>) outs(%alloc_29 : memref<32x128xf32, #hivm.address_space<ub>>)
              } {ssbuffer.cross_buffer = 1 : i32}
              scf.if %128 {
                hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 2
              } else {
                hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 11
              } {ssbuffer.cross_buffer = 1 : i32}
              scf.if %128 {
                hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 0
              } else {
                hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 9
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
                hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 10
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
                hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 12
              } {ssbuffer.cross_buffer = 1 : i32}
              scf.if %128 {
                hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%148 : tensor<32x128xf32>) outs(%alloc_30 : memref<32x128xf32, #hivm.address_space<ub>>)
              } else {
                hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%148 : tensor<32x128xf32>) outs(%alloc_31 : memref<32x128xf32, #hivm.address_space<ub>>)
              } {ssbuffer.cross_buffer = 1 : i32}
              scf.if %128 {
                hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 3
              } else {
                hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 12
              } {ssbuffer.cross_buffer = 1 : i32}
              scf.if %128 {
                hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 1
              } else {
                hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 10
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
        hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 12
        hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 2
        hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 11
        %alloc_9 = memref.alloc() : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc_9 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<8>} : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>
        %alloc_10 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc_10 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<9>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
        %alloc_16 = memref.alloc() : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc_16 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<10>} : memref<4x2x16x8xf32, #hivm.address_space<cbuf>>
        %alloc_17 = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc_17 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<11>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
        hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 6
        %73 = hivm.hir.convert_layout %alloc_9 output_shape [32, 32] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>} : (memref<4x2x16x8xf32, #hivm.address_space<cbuf>>) -> memref<32x32xf32, #hivm.address_space<cbuf>>
        %memspacecast_18 = memref.memory_space_cast %73 : memref<32x32xf32, #hivm.address_space<cbuf>> to memref<32x32xf32>
        %74 = bufferization.to_tensor %memspacecast_18 restrict writable : memref<32x32xf32>
        hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 7
        %75 = hivm.hir.convert_layout %alloc_10 output_shape [32, 128] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>} : (memref<16x2x16x8xf32, #hivm.address_space<cbuf>>) -> memref<32x128xf32, #hivm.address_space<cbuf>>
        %memspacecast_19 = memref.memory_space_cast %75 : memref<32x128xf32, #hivm.address_space<cbuf>> to memref<32x128xf32>
        %76 = bufferization.to_tensor %memspacecast_19 restrict writable : memref<32x128xf32>
        %77 = linalg.matmul {indexing_maps = [#map1, #map2, #map3], input_precision = "ieee"} ins(%74, %76 : tensor<32x32xf32>, tensor<32x128xf32>) outs(%13 : tensor<32x128xf32>) -> tensor<32x128xf32>
        %alloc_20 = memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_20 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<18>} : memref<32x128xf32, #hivm.address_space<ub>>
        hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%77 : tensor<32x128xf32>) outs(%alloc_20 : memref<32x128xf32, #hivm.address_space<ub>>)
        hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 0
        %78 = hivm.hir.convert_layout %alloc_16 output_shape [32, 32] {dstLayout = #hivm.data_layout<ND>, srcLayout = #hivm.data_layout<nZ>} : (memref<4x2x16x8xf32, #hivm.address_space<cbuf>>) -> memref<32x32xf32, #hivm.address_space<cbuf>>
        %memspacecast_21 = memref.memory_space_cast %78 : memref<32x32xf32, #hivm.address_space<cbuf>> to memref<32x32xf32>
        %79 = bufferization.to_tensor %memspacecast_21 restrict writable : memref<32x32xf32>
        hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 1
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

