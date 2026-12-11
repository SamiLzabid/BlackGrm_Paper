import torch
import torch.nn as nn
import torch.nn.functional as F

class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        return x.div(keep_prob) * random_tensor.floor_()

class LayerScale(nn.Module):
    def __init__(self, channels: int, init_value: float = 1e-4):
        super().__init__()
        self.gamma = nn.Parameter(init_value * torch.ones(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma.view(1, -1, 1, 1)

class LBSA(nn.Module):
    """Local Boundary Spatial Attention"""
    def __init__(self, kernel_size=7):
        super().__init__()
        self.stat_conv   = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        lap = torch.tensor([[0.,-1.,0.],[-1.,4.,-1.],[0.,-1.,0.]]).view(1,1,3,3)
        self.register_buffer("lap_kernel", lap.repeat(1,2,1,1))
        self.boundary_bn = nn.BatchNorm2d(1)
        self.alpha       = nn.Parameter(torch.zeros(1))
        self.sigmoid     = nn.Sigmoid()

    def forward(self, x):
        avg_m    = torch.mean(x, dim=1, keepdim=True)
        max_m, _ = torch.max(x,  dim=1, keepdim=True)
        maps     = torch.cat([avg_m, max_m], dim=1)
        stat_map = self.stat_conv(maps)
        bound_map= self.boundary_bn(F.conv2d(maps, self.lap_kernel, padding=1))
        alpha    = self.sigmoid(self.alpha)
        return x * self.sigmoid(alpha * stat_map + (1.0 - alpha) * bound_map)

class GLocalHead(nn.Module):
    """Global-Local Hierarchical Classification Head"""
    def __init__(self, in_channels, num_classes, dropout=0.3):
        super().__init__()
        self.gap        = nn.AdaptiveAvgPool2d(1)
        self.local_pool = nn.AdaptiveAvgPool2d(2)                     
        self.local_proj = nn.Conv2d(in_channels, in_channels // 4, 1, bias=False)
        self.norm       = nn.LayerNorm(in_channels * 2)
        self.dropout    = nn.Dropout(dropout)
        self.fc         = nn.Linear(in_channels * 2, num_classes)

    def forward(self, x):
        g   = self.gap(x).flatten(1)                                  
        loc = self.local_proj(self.local_pool(x)).flatten(1)          
        return self.fc(self.dropout(self.norm(torch.cat([g, loc], dim=1))))

# ══════════════════════════════════════════════════════════════════════════════
# 2. Enhanced LightNeSt Core
# ══════════════════════════════════════════════════════════════════════════════

class RadixASEPConv(nn.Module):
    """
    Split-Attention with Depthwise Convs, upgraded with ASEP-style pooling.
    Uses both Max and Avg pooling to generate attention weights.
    """
    def __init__(self, channels, radix=2, stride=1):
        super().__init__()
        self.radix = radix
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=3, stride=stride, padding=1, 
                          groups=channels, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(channels, channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True)
            ) for _ in range(radix)
        ])
        
        inter_channels = max(32, channels // 4)
        self.fc1 = nn.Conv2d(channels, inter_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(inter_channels)
        self.fc2 = nn.Conv2d(inter_channels, channels * radix, kernel_size=1)
        
    def forward(self, x):
        branch_outs = [branch(x) for branch in self.branches]
        U = sum(branch_outs)
        
        # ASEP-style dual pooling injection
        S_avg = F.adaptive_avg_pool2d(U, 1)
        S_max = F.adaptive_max_pool2d(U, 1)
        S = S_avg + S_max
        
        Z = F.relu(self.bn1(self.fc1(S)), inplace=True)
        weight = self.fc2(Z)
        
        B, _, H, W = weight.shape
        weight = weight.view(B, self.radix, -1, 1, 1)
        attention_weights = F.softmax(weight, dim=1)
        
        return sum(branch_outs[i] * attention_weights[:, i] for i in range(self.radix))

class LightNeStBlockV2(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, drop_path=0.0):
        super().__init__()
        mid_channels = out_channels // 2
        
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        
        self.radix_conv = RadixASEPConv(mid_channels, radix=2, stride=stride)
        
        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        
        # Inject user's Local Boundary Spatial Attention
        self.lbsa = LBSA()
        
        # Regularization on residual branch
        self.ls = LayerScale(out_channels)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            if stride != 1:
                self.downsample = nn.Sequential(
                    nn.AvgPool2d(kernel_size=2, stride=stride, ceil_mode=True),
                    nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                    nn.BatchNorm2d(out_channels)
                )
            else:
                self.downsample = nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                    nn.BatchNorm2d(out_channels)
                )
                
    def forward(self, x):
        identity = self.downsample(x) if self.downsample else x
        
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.radix_conv(out)
        out = self.bn3(self.conv3(out))
        out = self.lbsa(out)
        
        out = self.drop_path(self.ls(out))
        return F.relu(out + identity, inplace=True)

class LightBASNeSt(nn.Module):
    def __init__(self, num_classes, layers=[3, 4, 6, 3], channels=[96, 192, 384, 576], drop_path_rate=0.1):
        super().__init__()
        
        stem_out = channels[0] // 2
        self.stem = nn.Sequential(
            nn.Conv2d(3, stem_out // 2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(stem_out // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(stem_out // 2, stem_out // 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(stem_out // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(stem_out // 2, stem_out, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(stem_out),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        
        self.in_channels = stem_out
        
        # Total blocks = sum(layers)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(layers))]
        
        # Dynamic dpr index tracking
        idx = 0
        self.layer1 = self._make_layer(channels[0], layers[0], stride=1, dpr=dpr[idx : idx + layers[0]])
        idx += layers[0]
        
        self.layer2 = self._make_layer(channels[1], layers[1], stride=2, dpr=dpr[idx : idx + layers[1]])
        idx += layers[1]
        
        self.layer3 = self._make_layer(channels[2], layers[2], stride=2, dpr=dpr[idx : idx + layers[2]])
        idx += layers[2]
        
        self.layer4 = self._make_layer(channels[3], layers[3], stride=2, dpr=dpr[idx : idx + layers[3]])
        
        self.head = GLocalHead(channels[3], num_classes)
        
    def _make_layer(self, out_channels, blocks, stride, dpr):
        layer_list = []
        layer_list.append(LightNeStBlockV2(self.in_channels, out_channels, stride=stride, drop_path=dpr[0]))
        self.in_channels = out_channels
        for i in range(1, blocks):
            layer_list.append(LightNeStBlockV2(self.in_channels, out_channels, stride=1, drop_path=dpr[i]))
        return nn.Sequential(*layer_list)
        
    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return self.head(x)

