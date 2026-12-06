hal.executable public @dbnet_dispatch_68 {
  hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "vp_android_baseline_2022", features = "spirv:v1.3,cap:Shader", wgp = <compute = fp32|fp16|int32, storage = b32|b16, subgroup = none, subgroup_size_choices = [64], max_workgroup_sizes = [128, 128, 64], max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
    hal.executable.export public @dbnet_dispatch_68_matmul_15360x64x2304_f16xf16xf32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @dbnet_dispatch_68_matmul_15360x64x2304_f16xf16xf32() {
        %cst = arith.constant 0.000000e+00 : f32
        %c60493824 = arith.constant 60493824 : index
        %c0 = arith.constant 0 : index
        %c4177920 = arith.constant 4177920 : index
        %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c60493824) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<15360x2304xf16>>
        %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2304x64xf16>>
        %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c4177920) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x15360xf32>>
        %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [15360, 2304], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<15360x2304xf16>> -> tensor<15360x2304xf16>
        %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [2304, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2304x64xf16>> -> tensor<2304x64xf16>
        %5 = tensor.empty() : tensor<64x15360xf32>
        %6 = tensor.empty() : tensor<15360x64xf32>
        %7 = linalg.fill ins(%cst : f32) outs(%6 : tensor<15360x64xf32>) -> tensor<15360x64xf32>
        %8 = linalg.matmul ins(%3, %4 : tensor<15360x2304xf16>, tensor<2304x64xf16>) outs(%7 : tensor<15360x64xf32>) -> tensor<15360x64xf32>
        %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%8 : tensor<15360x64xf32>) outs(%5 : tensor<64x15360xf32>) {
        ^bb0(%in: f32, %out: f32):
          linalg.yield %in : f32
        } -> tensor<64x15360xf32>
        iree_tensor_ext.dispatch.tensor.store %9, %2, offsets = [0, 0], sizes = [64, 15360], strides = [1, 1] : tensor<64x15360xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x15360xf32>>
        return
      }
    }
  }
}
