import torch
import torch.nn as nn
import torch.nn.functional as F


class conbr_block(nn.Module):
    def __init__(self, in_layer, out_layer, kernel_size, stride, dilation):
        super().__init__()
        pad = ((kernel_size - 1) * dilation) // 2
        self.conv1 = nn.Conv1d(in_layer, out_layer,
                               kernel_size=kernel_size, stride=stride,
                               dilation=dilation, padding=pad, bias=True)
        self.bn = nn.BatchNorm1d(out_layer)
        self.relu = nn.ReLU()
    def forward(self, x):
        return self.relu(self.bn(self.conv1(x)))


class UNET_1D_simp(nn.Module):
    def __init__(self, input_dim, output_dim, layer_n, kernel_size, depth):
        super(UNET_1D_simp, self).__init__()
        self.input_dim = input_dim
        self.layer_n = layer_n
        self.kernel_size = kernel_size
        self.depth = depth
        self.output_dim = output_dim

        self.AvgPool1D1 = nn.AvgPool1d(kernel_size=2, stride=2)
        self.AvgPool1D2 = nn.AvgPool1d(kernel_size=4, stride=4)

        self.layer1 = self.down_layer(self.input_dim, self.layer_n, self.kernel_size, 1, 1)
        self.layer2 = self.down_layer(self.layer_n, int(self.layer_n * 2), self.kernel_size, 2, 2)
        self.layer3 = self.down_layer(int(self.layer_n * 2) + int(self.input_dim), int(self.layer_n * 3),
                                      self.kernel_size, 2, 2)
        self.layer4 = self.down_layer(int(self.layer_n * 3) + int(self.input_dim), int(self.layer_n * 4),
                                      self.kernel_size, 2, 2)

        self.cbr_up1 = conbr_block(int(self.layer_n * 7), int(self.layer_n * 3), self.kernel_size, 1, 1)
        self.cbr_up2 = conbr_block(int(self.layer_n * 5), int(self.layer_n * 2), self.kernel_size, 1, 1)
        self.cbr_up3 = conbr_block(int(self.layer_n * 3), self.layer_n, self.kernel_size, 1, 1)
        self.upsample = nn.Upsample(scale_factor=2, mode='linear', align_corners=True)

        self.outcov = nn.Conv1d(self.layer_n, 1, kernel_size=self.kernel_size, stride=1, padding=2)
        # self.outcov2 = nn.Conv1d(in_channels=128, out_channels=181, kernel_size=1)
        self.out_linear = nn.Linear(130, 1)

        # --- New: features for log-variance head ---
        # Global pool of PPG decoder features
        self.ppg_gap = nn.AdaptiveAvgPool1d(1)
        self.ppg_proj = nn.Linear(self.layer_n, 128)

        # IMU encoder: [B,1,128] -> [B,64]
        self.imu_enc = nn.Sequential(
            nn.Conv1d(1, 64, 9, padding=4), nn.GELU(),
            nn.Conv1d(64, 64, 9, padding=4), nn.GELU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.imu_proj = nn.Linear(64, 64)

        # Temp encoder: [B,1] -> [B,64]
        self.temp_mlp = nn.Sequential(
            nn.Linear(1, 32), nn.GELU(),
            nn.Linear(32, 64)
        )

        # Log-variance head: fuse [128 + 64 + 64] -> [1]
        self.logvar_head = nn.Sequential(
            nn.Linear(128 + 64, 64), nn.GELU(),
            nn.Linear(64, 1)
        )        

    def down_layer(self, input_layer, out_layer, kernel, stride, depth):
        block = []
        block.append(conbr_block(input_layer, out_layer, kernel, stride, 1))
        return nn.Sequential(*block)
    
    def forward(self, ppg, imu): 
        # ppg = ppg.unsqueeze(1)  # [B,1,T]
        # imu = imu.unsqueeze(1)  # [B,1,128]
        x = ppg
        pool_x1 = self.AvgPool1D1(x)
        pool_x2 = self.AvgPool1D2(x)
        #############Encoder#####################

        out_0 = self.layer1(x)
        out_1 = self.layer2(out_0)

        x1 = torch.cat([out_1, pool_x1], 1)
        out_2 = self.layer3(x1)

        x2 = torch.cat([out_2, pool_x2], 1)
        x3 = self.layer4(x2)

        #############Decoder####################
        up = self.upsample(x3)
        up = torch.cat([up, out_2], 1)
        up = self.cbr_up1(up)

        up = self.upsample(up)
        up = torch.cat([up, out_1], 1)
        up = self.cbr_up2(up)

        up = self.upsample(up)
        up = torch.cat([up, out_0], 1)
        up = self.cbr_up3(up)

        # Mean head (μ): 
        out = self.outcov(up)                  # [B,1,T]
        mu_feat = out.squeeze(1)               # [B,T]  (T=128)
        mu = self.out_linear(mu_feat).squeeze(1)  # [B]

        # --- Log-variance head (condition on IMU) ---
        ppg_feat = self.ppg_gap(up).squeeze(-1)     # [B, layer_n]
        ppg_feat = self.ppg_proj(ppg_feat)          # [B,128]

        imu_feat = self.imu_enc(imu).squeeze(-1)    # [B,64]
        imu_feat = self.imu_proj(imu_feat)          # [B,64]

        fused = torch.cat([ppg_feat, imu_feat], dim=1)  # [B,256]
        logvar = self.logvar_head(fused).squeeze(1)                # [B]
        # logvar = torch.clamp(logvar, -10.0, 5.0)   # numeric guard: σ^2 in [~1e-4, ~148]

        return mu, logvar

class UNET_1D_simp_noimu(nn.Module):
    def __init__(self, input_dim=1, output_dim=128, layer_n=32, kernel_size=3, depth=1):
        super().__init__()
        self.input_dim   = input_dim
        self.layer_n     = layer_n
        self.kernel_size = kernel_size
        self.depth       = depth
        self.output_dim  = output_dim  # not used directly, kept for parity

        self.AvgPool1D1 = nn.AvgPool1d(kernel_size=2, stride=2)
        self.AvgPool1D2 = nn.AvgPool1d(kernel_size=4, stride=4)

        self.layer1 = self.down_layer(self.input_dim, self.layer_n, self.kernel_size, 1, 1)
        self.layer2 = self.down_layer(self.layer_n, int(self.layer_n * 2), self.kernel_size, 2, 2)
        self.layer3 = self.down_layer(int(self.layer_n * 2) + int(self.input_dim), int(self.layer_n * 3),
                                      self.kernel_size, 2, 2)
        self.layer4 = self.down_layer(int(self.layer_n * 3) + int(self.input_dim), int(self.layer_n * 4),
                                      self.kernel_size, 2, 2)

        self.cbr_up1 = conbr_block(int(self.layer_n * 7), int(self.layer_n * 3), self.kernel_size, 1, 1)
        self.cbr_up2 = conbr_block(int(self.layer_n * 5), int(self.layer_n * 2), self.kernel_size, 1, 1)
        self.cbr_up3 = conbr_block(int(self.layer_n * 3), self.layer_n, self.kernel_size, 1, 1)
        self.upsample = nn.Upsample(scale_factor=2, mode='linear', align_corners=True)

        self.outcov = nn.Conv1d(self.layer_n, 1, kernel_size=self.kernel_size, stride=1, padding=self.kernel_size//2)
        self.out_linear = nn.Linear(128, 1)  # T=128 features -> 1 mean IBI

        # PPG feature pool for log-variance head
        self.ppg_gap  = nn.AdaptiveAvgPool1d(1)
        self.ppg_proj = nn.Linear(self.layer_n, 128)

        # Log-variance head (PPG-only). Alternatively, replace with a single learnable bias.
        self.logvar_head = nn.Sequential(
            nn.Linear(128, 64), nn.GELU(),
            nn.Linear(64, 1)
        )
        # If you prefer homoscedastic uncertainty:
        # self.logvar_bias = nn.Parameter(torch.tensor(2.0))  # e.g., log(sigma^2) ~ 2

    def down_layer(self, input_layer, out_layer, kernel, stride, depth):
        return nn.Sequential(conbr_block(input_layer, out_layer, kernel, stride, 1))

    def forward(self, ppg, imu=None):  # imu is ignored for API compatibility
        # ppg: [B,1,128]
        x = ppg
        pool_x1 = self.AvgPool1D1(x)
        pool_x2 = self.AvgPool1D2(x)

        out_0 = self.layer1(x)
        out_1 = self.layer2(out_0)

        x1 = torch.cat([out_1, pool_x1], 1)
        out_2 = self.layer3(x1)

        x2 = torch.cat([out_2, pool_x2], 1)
        x3 = self.layer4(x2)

        up = self.upsample(x3)
        up = torch.cat([up, out_2], 1)
        up = self.cbr_up1(up)

        up = self.upsample(up)
        up = torch.cat([up, out_1], 1)
        up = self.cbr_up2(up)

        up = self.upsample(up)
        up = torch.cat([up, out_0], 1)
        up = self.cbr_up3(up)

        # Mean head (μ): aggregate per-timestep features to a scalar
        mu_feat = self.outcov(up).squeeze(1)      # [B,128]
        mu = self.out_linear(mu_feat).squeeze(1)  # [B], ms

        # Log-variance head (PPG-only)
        ppg_feat = self.ppg_gap(up).squeeze(-1)   # [B, layer_n]
        ppg_feat = self.ppg_proj(ppg_feat)        # [B,128]
        logvar = self.logvar_head(ppg_feat).squeeze(1)  # [B]
        logvar = torch.clamp(logvar, -10.0, 5.0)

        # If using homoscedastic instead:
        # logvar = self.logvar_bias.expand_as(mu)

        return mu, logvar