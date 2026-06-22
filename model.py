import torch
import torch.nn as nn
from torch import tensor


class NCA(nn.Module):
    def __init__(self, channel):
        super().__init__()

        sobel_x_kernel = tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
        ).view(1, 1, 3, 3)
        sobel_y_kernel = tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]
        ).view(1, 1, 3, 3)
        cell_identity = tensor(
            [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]
        ).view(1, 1, 3, 3)

        conv_stack_kernels = torch.cat(
            [sobel_x_kernel, sobel_y_kernel, cell_identity], dim=0
        ).repeat(channel, 1, 1, 1)

        self.conv = nn.Conv2d(
            channel, channel * 3, kernel_size=3, padding=1, bias=False, groups=channel
        )

        self.conv.weight = nn.Parameter(conv_stack_kernels, requires_grad=False)
        self.mlp = nn.Sequential(
            nn.Conv2d(channel * 3, 128, 1),
            nn.ReLU(),
            nn.Conv2d(128, channel, 1),
        )

        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)
    

    def forward(self, x: torch.Tensor):
        B, C, H, W = x.shape

        h = self.conv(x)  # -> (B, C * 3, H, W)
        h = self.mlp(h)  # -> (B, C, H, W)

        # stochastic update
        rand_mask = (torch.random(B, 1, H, W) < 0.5).float()
        h = x + h * rand_mask

        # alive masking
        alpha = x[:,3:4,:,:] # (B, 1, H, W)
        alive_mask = nn.functional.max_pool2d(alpha, kernel_size=3, padding=1, stride=1) > 0.1
        h = h * alive_mask

        return h





