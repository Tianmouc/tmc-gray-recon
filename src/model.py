import torch
import torch.nn as nn
import torch.nn.functional as F

class ChannelAttentionModule(nn.Module):
    def __init__(self, channel, ratio=16):
        super(ChannelAttentionModule, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.shared_MLP = nn.Sequential(
            nn.Conv2d(channel, channel // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(channel // ratio, channel, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avgout = self.shared_MLP(self.avg_pool(x))
        maxout = self.shared_MLP(self.max_pool(x))
        return self.sigmoid(avgout + maxout)

class SpatialAttentionModule(nn.Module):
    def __init__(self):
        super(SpatialAttentionModule, self).__init__()
        self.conv2d = nn.Conv2d(in_channels=2, out_channels=1, kernel_size=7, stride=1, padding=3)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avgout = torch.mean(x, dim=1, keepdim=True)
        maxout, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avgout, maxout], dim=1)
        out = self.sigmoid(self.conv2d(out))
        return out

class CBAM(nn.Module):
    def __init__(self, channel):
        super(CBAM, self).__init__()
        self.channel_attention = ChannelAttentionModule(channel)
        self.spatial_attention = SpatialAttentionModule()

    def forward(self, x):
        out = self.channel_attention(x) * x
        Att_score = self.spatial_attention(out)
        out = Att_score * out
        return out, Att_score


class down(nn.Module):
    def __init__(self, inChannels, outChannels, filterSize, stride=1, use_cbam=True):
        super(down, self).__init__()
        self.conv1 = nn.Conv2d(inChannels,  outChannels, filterSize, stride=stride, padding=int((filterSize - stride) / 2))
        self.use_cbam = use_cbam
        if use_cbam:
            self.cbam = CBAM(outChannels)
        self.conv2 = nn.Conv2d(outChannels, outChannels, filterSize, stride=1, padding=int((filterSize - 1) / 2))
        
    def forward(self, x):
        x = F.leaky_relu(self.conv1(x), negative_slope=0.1)
        if self.use_cbam:
            x, _ = self.cbam(x)
        x = F.avg_pool2d(x, 2)
        x = F.leaky_relu(self.conv2(x), negative_slope=0.1)
        return x
    
class up(nn.Module):
    def __init__(self, in_channels, out_channels, use_cbam=True):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.use_cbam = use_cbam
        if use_cbam:
            self.cbam = CBAM(2 * out_channels)
        self.conv2 = nn.Conv2d(2 * out_channels, out_channels, 3, stride=1, padding=1)

    def forward(self, x1, x2):
        x1 = self.conv_transpose(x1)
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = nn.functional.pad(x1, (diffX // 2, diffX - diffX // 2,
                                    diffY // 2, diffY - diffY // 2))
        x = torch.cat([x2, x1], dim=1)
        if self.use_cbam:
            x, _ = self.cbam(x)
        x = self.conv2(x)
        return x


class SDGrayNet(nn.Module):
    """
    Simplified from TMC-DR's UNetRecon.
    Input: 2 channels (SD: SDL, SDR)
    Output: 1 channel (Gray)
    """
    def __init__(self, inChannels=2, outChannels=1, embeddim=32, use_cbam=True, **kwargs):
        super(SDGrayNet, self).__init__()
        
        c = embeddim
        self.conv1 = nn.Sequential(nn.ReplicationPad2d([1, 1, 1, 1]),
                                   nn.Conv2d(in_channels=inChannels, out_channels=c, kernel_size=3),
                                   nn.LeakyReLU(negative_slope=0.1, inplace=True))
        
        self.conv2 = nn.Sequential(nn.ReplicationPad2d([1, 1, 1, 1]),
                                   nn.Conv2d(in_channels=c, out_channels=c, kernel_size=3),
                                   nn.LeakyReLU(negative_slope=0.1, inplace=True))
        
        self.down1 = down(c, 2*c, 3, use_cbam=use_cbam)
        self.down2 = down(2*c, 4*c, 3, use_cbam=use_cbam)
        self.down3 = down(4*c, 8*c, 3, use_cbam=use_cbam)
        
        self.up3   = up(8*c, 4*c, use_cbam=use_cbam)
        self.up4   = up(4*c, 2*c, use_cbam=use_cbam)
        self.up5   = up(2*c, c, use_cbam=use_cbam)
        
        self.conv3 = nn.Sequential(nn.ReplicationPad2d([1, 1, 1, 1]),
                                   nn.Conv2d(in_channels=c, out_channels=outChannels, stride=1, kernel_size=3))
                                   
    def forward(self, x0):
        s0 = self.conv1(x0)
        s1 = self.conv2(s0)
        
        s2 = self.down1(s1)
        s3 = self.down2(s2)
        x  = self.down3(s3)
        
        x  = self.up3(x, s3)
        x  = self.up4(x, s2)
        x  = self.up5(x, s1)
        
        x  = self.conv3(x)
        return x
