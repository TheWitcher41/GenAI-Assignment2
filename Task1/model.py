

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """Residual Block with instance normalization"""
    def __init__(self, in_features):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_features, in_features, 3),
            nn.InstanceNorm2d(in_features),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_features, in_features, 3),
            nn.InstanceNorm2d(in_features),
        )

    def forward(self, x):
        return x + self.conv_block(x)


class Generator(nn.Module):
    """
    Generator network for CycleGAN
    Architecture: c7s1-64, d128, d256, R256x9, u128, u64, c7s1-3
    """
    def __init__(self, in_channels=3, out_channels=3, n_residual_blocks=9, n_features=64):
        super().__init__()
        
        # Initial convolution block: c7s1-64
        model = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_channels, n_features, 7),
            nn.InstanceNorm2d(n_features),
            nn.ReLU(inplace=True),
        ]
        
        # Downsampling: d128, d256
        in_features = n_features
        out_features = in_features * 2
        for _ in range(2):
            model += [
                nn.Conv2d(in_features, out_features, 3, stride=2, padding=1),
                nn.InstanceNorm2d(out_features),
                nn.ReLU(inplace=True),
            ]
            in_features = out_features
            out_features = in_features * 2
        
        # Residual blocks: R256x9
        for _ in range(n_residual_blocks):
            model += [ResidualBlock(in_features)]
        
        # Upsampling: u128, u64
        out_features = in_features // 2
        for _ in range(2):
            model += [
                nn.ConvTranspose2d(in_features, out_features, 3, stride=2, padding=1, output_padding=1),
                nn.InstanceNorm2d(out_features),
                nn.ReLU(inplace=True),
            ]
            in_features = out_features
            out_features = in_features // 2
        
        # Output layer: c7s1-3
        model += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(n_features, out_channels, 7),
            nn.Tanh(),
        ]
        
        self.model = nn.Sequential(*model)

    def forward(self, x):
        return self.model(x)


class Discriminator(nn.Module):
    """
    PatchGAN Discriminator
    Architecture: C64-C128-C256-C512
    """
    def __init__(self, in_channels=3, n_features=64):
        super().__init__()
        
        model = [
            # C64 (no normalization)
            nn.Conv2d(in_channels, n_features, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        
        # C128, C256, C512
        in_features = n_features
        for i in range(1, 4):
            out_features = n_features * min(2**i, 8)
            stride = 2 if i < 3 else 1
            model += [
                nn.Conv2d(in_features, out_features, 4, stride=stride, padding=1),
                nn.InstanceNorm2d(out_features),
                nn.LeakyReLU(0.2, inplace=True),
            ]
            in_features = out_features
        
        # Output layer
        model += [nn.Conv2d(in_features, 1, 4, padding=1)]
        
        self.model = nn.Sequential(*model)

    def forward(self, x):
        return self.model(x)


class ImagePool:
    """
    Image buffer to store generated images for discriminator training
    As described in the original CycleGAN paper
    """
    def __init__(self, pool_size=50):
        self.pool_size = pool_size
        self.num_imgs = 0
        self.images = []

    def query(self, images):
        if self.pool_size == 0:
            return images
        
        return_images = []
        for image in images:
            image = image.unsqueeze(0)
            if self.num_imgs < self.pool_size:
                self.num_imgs += 1
                self.images.append(image.clone().detach())
                return_images.append(image)
            else:
                if torch.rand(1) > 0.5:
                    idx = torch.randint(0, self.pool_size, (1,)).item()
                    tmp = self.images[idx].clone()
                    self.images[idx] = image.clone().detach()
                    return_images.append(tmp)
                else:
                    return_images.append(image)
        
        return torch.cat(return_images, 0)


def weights_init_normal(m):
    """Initialize network weights with normal distribution"""
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
        if hasattr(m, 'bias') and m.bias is not None:
            nn.init.constant_(m.bias.data, 0.0)
    elif classname.find('BatchNorm2d') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0.0)
