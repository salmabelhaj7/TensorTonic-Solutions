
import torch
import torch.nn.functional as F


def vgg_conv_block(x: torch.Tensor, kernels: list,
                   biases: list) -> torch.Tensor:
    """
    Returns the block activations with shape (B, H, W, C_out)
    and the dtype of x.
    """

    # Start with the input tensor
    a = x

    # Apply each convolution in order
    for kernel, bias in zip(kernels, biases):

        # Convert kernel from (k, k, Cin, Cout)
        # to (Cout, Cin, k, k)
        weight = kernel.permute(3, 2, 0, 1)

        # Convert input from NHWC to NCHW
        a = a.permute(0, 3, 1, 2)

        # Calculate padding
        k = kernel.shape[0]
        p = k // 2

        # Apply zero padding
        a = F.pad(a, (p, p, p, p))

        # Apply convolution
        a = F.conv2d(a, weight, bias=None, stride=1)

        # Add bias and apply ReLU
        a = F.relu(a + bias.view(1, -1, 1, 1))

        # Convert output back from NCHW to NHWC
        a = a.permute(0, 2, 3, 1)

    return a
