# Import the libraries
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# Define model architectures

class MedrixNet(nn.Module):
    def __init__(self, printtoggle=False):
        super().__init__()

        self.print = printtoggle

        ###--------------- Feature Map Layers ---------------###

        # First Convolutional Layer
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.bnorm1 = nn.BatchNorm2d(16)
        # output size: (np.floor((256 - 3 + 2*1) / 1) + 1)/2 = 128

        # Second Convolutional Layer
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.bnorm2 = nn.BatchNorm2d(32)
        # output size: (np.floor((128 - 3 + 2*1) / 1) + 1)/2 = 64

        # Third Convolutional Layer
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)
        self.bnorm3 = nn.BatchNorm2d(64)
        # output size: (np.floor((64 - 3 + 2*1) / 1) + 1)/2 = 32

        # Fourth Convolutional Layer
        self.conv4 = nn.Conv2d(64, 128, 3, padding=1)
        self.bnorm4 = nn.BatchNorm2d(128)
        # output size: (np.floor((32 - 3 + 2*1) / 1) + 1)/2 = 16

        # Fifth Convolutional Layer
        self.conv5 = nn.Conv2d(128, 256, 3, padding=1)
        self.bnorm5 = nn.BatchNorm2d(256)
        # output size: (np.floor((16 - 3 + 2*1) / 1) + 1)/2 = 8

        # Sixth Convolutional Layer
        self.conv6 = nn.Conv2d(256, 512, 3, padding=1)
        self.bnorm6 = nn.BatchNorm2d(512)
        # output size: (np.floor((8 - 3 + 2*1) / 1) + 1)/2 = 4

        # Seventh Convolutional Layer
        self.conv7 = nn.Conv2d(512, 1024, 3, padding=1)
        self.bnorm7 = nn.BatchNorm2d(1024)
        # output size: (np.floor((4 - 3 + 2*1) / 1) + 1)/2 = 2

        ###-------------- Linear Desicion Layers --------------###

        self.fc1 = nn.Linear(1024*2*2, 512)
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, 32)
        self.fc4 = nn.Linear(32, 1)


    def forward(self, x):

        if self.print: print(f"Input shape: {x.shape}")

        # First Convolutional Layer
        x = F.max_pool2d(self.conv1(x),2)
        x = F.relu(self.bnorm1(x))
        if self.print: print(f"After conv1: {x.shape}")

        # Second Convolutional Layer
        x = F.max_pool2d(self.conv2(x),2)
        x = F.relu(self.bnorm2(x))
        if self.print: print(f"After conv2: {x.shape}")

        # Third Convolutional Layer
        x = F.max_pool2d(self.conv3(x),2)
        x = F.relu(self.bnorm3(x))
        if self.print: print(f"After conv3: {x.shape}")

        # Fourth Convolutional Layer
        x = F.max_pool2d(self.conv4(x),2)
        x = F.relu(self.bnorm4(x))
        if self.print: print(f"After conv4: {x.shape}")

        # Fifth Convolutional Layer
        x = F.max_pool2d(self.conv5(x),2)
        x = F.relu(self.bnorm5(x))
        if self.print: print(f"After conv5: {x.shape}")

        # Sixth Convolutional Layer
        x = F.max_pool2d(self.conv6(x),2)
        x = F.relu(self.bnorm6(x))
        if self.print: print(f"After conv6: {x.shape}")

        # Seventh Convolutional Layer
        x = F.max_pool2d(self.conv7(x),2)
        x = F.relu(self.bnorm7(x))
        if self.print: print(f"After conv7: {x.shape}")

        # Flatten the output
        nUnits = x.shape.numel() / x.shape[0]
        x = x.view(-1, int(nUnits))
        if self.print: print(f"After flatten: {x.shape}")

        # Linear Decision Layers
        x = F.relu(self.fc1(x))

        x = F.relu(self.fc2(x))

        x = F.relu(self.fc3(x))

        x = self.fc4(x)

        if self.print: print(f"Output shape: {x.shape}")

        return x

class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1),
            nn.ReLU(),
            nn.Conv2d(channels // reduction, channels, 1)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size//2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Kanal boyunca maksimum ve ortalama değerleri hesapla
        max_pool = torch.max(x, dim=1, keepdim=True)[0]
        avg_pool = torch.mean(x, dim=1, keepdim=True)

        # İki özellik haritasını birleştir
        concat = torch.cat([max_pool, avg_pool], dim=1)

        # Konvolüsyon ve sigmoid ile attention map oluştur
        attention_map = self.sigmoid(self.conv(concat))

        return attention_map

class CBAM(nn.Module):
    def __init__(self, channels, reduction=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        # Channel attention uygula
        channel_att = self.channel_attention(x)
        x = x * channel_att

        # Spatial attention uygula
        spatial_att = self.spatial_attention(x)
        x = x * spatial_att

        return x, spatial_att

class MedrixNetAL(nn.Module):
    def __init__(self, printtoggle):
        super().__init__()

        self.print = printtoggle

        ###--------------- Feature Map Layers ---------------###

        # First Convolutional Layer
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.bnorm1 = nn.BatchNorm2d(16)
        # output size: (np.floor((256 - 3 + 2*1) / 1) + 1)/2 = 128

        # Second Convolutional Layer
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.bnorm2 = nn.BatchNorm2d(32)
        # output size: (np.floor((128 - 3 + 2*1) / 1) + 1)/2 = 64

        # Third Convolutional Layer
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)
        self.bnorm3 = nn.BatchNorm2d(64)
        # output size: (np.floor((64 - 3 + 2*1) / 1) + 1)/2 = 32

        # Attention module
        self.cbam3 = CBAM(64)

        # Fourth Convolutional Layer
        self.conv4 = nn.Conv2d(64, 128, 3, padding=1)
        self.bnorm4 = nn.BatchNorm2d(128)
        # output size: (np.floor((32 - 3 + 2*1) / 1) + 1)/2 = 16

        # Fifth Convolutional Layer
        self.conv5 = nn.Conv2d(128, 256, 3, padding=1)
        self.bnorm5 = nn.BatchNorm2d(256)
        # output size: (np.floor((16 - 3 + 2*1) / 1) + 1)/2 = 8

        # attention module
        self.cbam5 = CBAM(256)

        # Sixth Convolutional Layer
        self.conv6 = nn.Conv2d(256, 512, 3, padding=1)
        self.bnorm6 = nn.BatchNorm2d(512)
        # output size: (np.floor((8 - 3 + 2*1) / 1) + 1)/2 = 4

        # Seventh Convolutional Layer
        self.conv7 = nn.Conv2d(512, 1024, 3, padding=1)
        self.bnorm7 = nn.BatchNorm2d(1024)
        # output size: (np.floor((4 - 3 + 2*1) / 1) + 1)/2 = 2
        
        # attention module 
        self.cbam7 = CBAM(1024)

        ###-------------- Linear Desicion Layers --------------###

        self.fc1 = nn.Linear(1024*2*2, 512)
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, 32)
        self.fc4 = nn.Linear(32, 1)

        # Attention map'leri saklamak için
        self.attention_maps = {}


    def forward(self, x):

        if self.print: print(f"Input shape: {x.shape}")

        # First Convolutional Layer
        x = F.max_pool2d(self.conv1(x),2)
        x = F.relu(self.bnorm1(x))
        if self.print: print(f"After conv1: {x.shape}")

        # Second Convolutional Layer
        x = F.max_pool2d(self.conv2(x),2)
        x = F.relu(self.bnorm2(x))
        if self.print: print(f"After conv2: {x.shape}")

        # Third Convolutional Layer
        x = F.max_pool2d(self.conv3(x),2)
        x = F.relu(self.bnorm3(x))

        # Mapping attention
        x, att_map3 = self.cbam3(x)
        # Store attention map
        self.attention_maps['cbam3'] = att_map3
        if self.print: print(f"After conv3 + attention: {x.shape}")

        # Fourth Convolutional Layer
        x = F.max_pool2d(self.conv4(x),2)
        x = F.relu(self.bnorm4(x))
        if self.print: print(f"After conv4: {x.shape}")

        # Fifth Convolutional Layer
        x = F.max_pool2d(self.conv5(x),2)
        x = F.relu(self.bnorm5(x))

        # Mapping attention
        x, att_map5 = self.cbam5(x)
        # Store attention map
        self.attention_maps['cbam5'] = att_map5
        if self.print: print(f"After conv5 + attention: {x.shape}")

        # Sixth Convolutional Layer
        x = F.max_pool2d(self.conv6(x),2)
        x = F.relu(self.bnorm6(x))
        if self.print: print(f"After conv6: {x.shape}")

        # Seventh Convolutional Layer
        x = F.max_pool2d(self.conv7(x),2)
        x = F.relu(self.bnorm7(x))

        # Mapping attention
        x, att_map7 = self.cbam7(x)
        # Store attention map
        self.attention_maps['cbam7'] = att_map7
        if self.print: print(f"After conv7 + attention: {x.shape}")

        # Flatten the output
        nUnits = x.shape.numel() / x.shape[0]
        x = x.view(-1, int(nUnits))
        if self.print: print(f"After flatten: {x.shape}")

        # Linear Decision Layers
        x = F.relu(self.fc1(x))

        x = F.relu(self.fc2(x))

        x = F.relu(self.fc3(x))

        x = self.fc4(x)

        if self.print: print(f"Output shape: {x.shape}")

        return x

    def get_attention_maps(self):
        return self.attention_maps

