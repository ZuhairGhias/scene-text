module {
  func.func @add(%x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xf32> {
    %sum = arith.addf %x, %y : tensor<4xf32>
    return %sum : tensor<4xf32>
  }
}
