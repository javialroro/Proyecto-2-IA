import torch
import torch.nn as nn

class UNetAE(nn.Module):
    def __init__(self, latent_dim=128, **kwargs):
        super().__init__()
        
        # ============================================
        # ENCODER con capas individuales para skip connections
        # ============================================
        self.enc1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),   # (B, 32, 64, 64)
            nn.ReLU()
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # (B, 64, 32, 32)
            nn.ReLU()
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1), # (B, 128, 16, 16)
            nn.ReLU()
        )
        self.enc4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),# (B, 256, 8, 8)
            nn.ReLU()
        )
        
        # ============================================
        # BOTTLENECK (Latent Space)
        # ============================================
        self.flatten = nn.Flatten()  # 256*8*8 = 16384
        self.fc_mu = nn.Linear(256 * 8 * 8, latent_dim)
        self.fc_decode = nn.Linear(latent_dim, 256 * 8 * 8)
        
        # ============================================
        # DECODER con skip connections
        # ============================================
        # Nota: Los canales de entrada se duplican por las skip connections
        
        self.dec1 = nn.Sequential(
            # 256 (from bottleneck) + 256 (skip from enc4) = 512 input channels
            nn.ConvTranspose2d(256 + 256, 128, kernel_size=4, stride=2, padding=1), # 16x16
            nn.ReLU()
        )
        self.dec2 = nn.Sequential(
            # 128 (from dec1) + 128 (skip from enc3) = 256 input channels
            nn.ConvTranspose2d(128 + 128, 64, kernel_size=4, stride=2, padding=1),  # 32x32
            nn.ReLU()
        )
        self.dec3 = nn.Sequential(
            # 64 (from dec2) + 64 (skip from enc2) = 128 input channels
            nn.ConvTranspose2d(64 + 64, 32, kernel_size=4, stride=2, padding=1),   # 64x64
            nn.ReLU()
        )
        self.dec4 = nn.Sequential(
            # 32 (from dec3) + 32 (skip from enc1) = 64 input channels
            nn.ConvTranspose2d(32 + 32, 3, kernel_size=4, stride=2, padding=1),    # 128x128
            nn.Sigmoid()  # imagen RGB normalizada 0-1
        )
    
    def forward(self, x):
        # ============================================
        # ENCODER - Guardar skip connections
        # ============================================
        skip1 = self.enc1(x)       # (B, 32, 64, 64)
        skip2 = self.enc2(skip1)   # (B, 64, 32, 32)
        skip3 = self.enc3(skip2)   # (B, 128, 16, 16)
        skip4 = self.enc4(skip3)   # (B, 256, 8, 8)
        
        # ============================================
        # BOTTLENECK
        # ============================================
        z = self.flatten(skip4)
        z = self.fc_mu(z)
        
        # ============================================
        # DECODER - Usar skip connections
        # ============================================
        out = self.fc_decode(z)
        out = out.view(-1, 256, 8, 8)
        
        # Concatenar skip connection 4
        out = torch.cat([out, skip4], dim=1)  # (B, 512, 8, 8)
        out = self.dec1(out)                   # (B, 128, 16, 16)
        
        # Concatenar skip connection 3
        out = torch.cat([out, skip3], dim=1)  # (B, 256, 16, 16)
        out = self.dec2(out)                   # (B, 64, 32, 32)
        
        # Concatenar skip connection 2
        out = torch.cat([out, skip2], dim=1)  # (B, 128, 32, 32)
        out = self.dec3(out)                   # (B, 32, 64, 64)
        
        # Concatenar skip connection 1
        out = torch.cat([out, skip1], dim=1)  # (B, 64, 64, 64)
        out = self.dec4(out)                   # (B, 3, 128, 128)
        
        return out, z