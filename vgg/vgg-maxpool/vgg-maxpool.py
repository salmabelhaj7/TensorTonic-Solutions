
import torch
import torch.nn.functional as F

def vgg_maxpool(x: torch.Tensor) -> torch.Tensor:
    """
    Returns the pooled tensor with shape
    (B, H // 2, W // 2, C) in NHWC layout
    and the dtype of x.
    """

    # Convert NHWC to NCHW
    x = x.permute(0, 3, 1, 2)

    # Apply max pooling with a 2x2 window and stride 2
    y = F.max_pool2d(
        x,
        kernel_size=2,
        stride=2
    )

    # Convert NCHW back to NHWC
    y = y.permute(0, 2, 3, 1)

    return y
