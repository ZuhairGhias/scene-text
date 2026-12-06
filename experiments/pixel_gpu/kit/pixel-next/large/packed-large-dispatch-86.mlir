hal.executable public @dbnet_dispatch_86 {
  hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "vp_android_baseline_2022", features = "spirv:v1.3,cap:Shader", wgp = <compute = fp32|fp16|int32, storage = b32|b16, subgroup = none, subgroup_size_choices = [64], max_workgroup_sizes = [128, 128, 64], max_thread_count_per_workgroup = 128, max_workgroup_memory_bytes = 16384, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
    hal.executable.export public @dbnet_dispatch_86_matmul_15360x64x2304_f16xf16xf32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @dbnet_dispatch_86_matmul_15360x64x2304_f16xf16xf32() {
        %cst = arith.constant 0.000000e+00 : f32
        %cst_0 = arith.constant dense<[0.0344964601, 0.0530698746, 0.0937908143, 0.0309299622, 0.022390265, 0.00966744124, 0.029773673, 0.0207335092, 0.0068542962, 0.0515898466, 0.014149514, 0.0248469356, 0.0427486189, 0.0274565499, 0.00744603714, 7.987370e-03, 0.0537300557, 3.901950e-02, 0.0308489464, 0.0550497808, 8.263930e-03, 0.0206878297, 0.0108090453, 0.0354899578, 0.0339394808, 0.0578851253, 0.0580625534, 0.0136468634, 0.0271059386, 0.0348532945, 0.010576806, 0.00807771366, 0.0266024843, 0.00604264578, 0.0216715056, 0.00777352601, 0.0408827253, 0.00904930383, 0.00596843287, 0.0241713505, 0.0402478687, 0.00830165576, 0.0189091563, 0.00873845164, 0.0242402889, 0.0105082812, 0.0519576371, 0.0187012553, 0.0100958915, 0.041742254, 0.00642665661, 0.0443406291, 0.0399539918, 0.0335728154, 0.0154214911, 0.00930858589, 0.00970089529, 0.0193039328, 0.0216423497, 0.0116920713, 0.041692324, 0.0424394496, 0.0630454049, 0.0281012412]> : tensor<64xf32>
        %cst_1 = arith.constant dense<[0.0496529937, 0.161727667, 0.629833102, 0.281974733, 0.473015398, 0.610747218, 0.598724246, 0.578412652, 0.461809337, 0.231577024, 0.453960657, 0.487789452, 0.0879991278, -0.00542955101, 0.547427773, 0.660990596, 6.351320e-01, 0.584475219, 0.35198164, -0.257740051, 0.717017412, 0.177874148, -0.292195141, -0.183473021, 0.503755748, 0.855877935, 0.257523596, -0.35179615, 0.576516926, 0.350643337, 0.448028147, 0.327515364, 0.935515224, 0.222783223, 0.0208170339, -0.384444714, -0.0833898559, 0.554846108, -0.432999969, -0.140607685, 0.15402028, -0.373253763, 0.706224381, 0.539732277, 0.269610167, 1.05738735, 0.243337691, 0.285040736, 0.838273525, 0.354918718, 0.605533838, 0.823944866, 0.61984682, 0.393747061, -0.294918299, 0.227839172, 0.199866727, 0.907136738, 0.230040193, -0.286491483, 0.173002347, 0.343706608, 0.223016113, 0.554242313]> : tensor<64xf32>
        %c51892224 = arith.constant 51892224 : index
        %c294912 = arith.constant 294912 : index
        %c0 = arith.constant 0 : index
        %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c51892224) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<15360x2304xf16>>
        %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c294912) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2304x64xf16>>
        %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<15360x64xf32>>
        %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [15360, 2304], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<15360x2304xf16>> -> tensor<15360x2304xf16>
        %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [2304, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2304x64xf16>> -> tensor<2304x64xf16>
        %5 = tensor.empty() : tensor<15360x64xf32>
        %6 = linalg.fill ins(%cst : f32) outs(%5 : tensor<15360x64xf32>) -> tensor<15360x64xf32>
        %7 = linalg.matmul ins(%3, %4 : tensor<15360x2304xf16>, tensor<2304x64xf16>) outs(%6 : tensor<15360x64xf32>) -> tensor<15360x64xf32>
        %8 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%7, %cst_0, %cst_1 : tensor<15360x64xf32>, tensor<64xf32>, tensor<64xf32>) outs(%5 : tensor<15360x64xf32>) {
        ^bb0(%in: f32, %in_2: f32, %in_3: f32, %out: f32):
          %9 = arith.mulf %in, %in_2 : f32
          %10 = arith.addf %9, %in_3 : f32
          %11 = arith.maximumf %10, %cst : f32
          linalg.yield %11 : f32
        } -> tensor<15360x64xf32>
        iree_tensor_ext.dispatch.tensor.store %8, %2, offsets = [0, 0], sizes = [15360, 64], strides = [1, 1] : tensor<15360x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<15360x64xf32>>
        return
      }
    }
  }
}
