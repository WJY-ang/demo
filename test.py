# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import warnings
warnings.filterwarnings("ignore")

from ultralytics.nn.modules import Conv

# ===================== LSKA 完全和你训练代码一样 =====================
class LSKA(nn.Module):
    def __init__(self, dim, k_size=7):
        super().__init__()
        self.conv0h = nn.Conv2d(dim, dim, kernel_size=(1,3), padding=(0,1), groups=dim)
        self.conv0v = nn.Conv2d(dim, dim, kernel_size=(3,1), padding=(1,0), groups=dim)
        self.conv_spatial_h = nn.Conv2d(dim, dim, kernel_size=(1,3), padding=(0,2), dilation=2, groups=dim)
        self.conv_spatial_v = nn.Conv2d(dim, dim, kernel_size=(3,1), padding=(2,0), dilation=2, groups=dim)
        self.conv1 = nn.Conv2d(dim, dim, 1)
    def forward(self, x):
        u = x.clone()
        attn = self.conv0h(x)
        attn = self.conv0v(attn)
        attn = self.conv_spatial_h(attn)
        attn = self.conv_spatial_v(attn)
        attn = self.conv1(attn)
        return u * attn

# ===================== CoordConv 完全一样 =====================
class AddCoords(nn.Module):
  def __init__(self, with_r=False):
    super().__init__()
    self.with_r = with_r
  def forward(self, input_tensor):
    batch_size, _, x_dim, y_dim = input_tensor.size()
    xx_channel = torch.arange(x_dim).repeat(1, y_dim, 1)
    yy_channel = torch.arange(y_dim).repeat(1, x_dim, 1).transpose(1, 2)
    xx_channel = xx_channel.float() / (x_dim - 1)
    yy_channel = yy_channel.float() / (y_dim - 1)
    xx_channel = xx_channel * 2 - 1
    yy_channel = yy_channel * 2 - 1
    xx_channel = xx_channel.repeat(batch_size, 1, 1, 1).transpose(2, 3)
    yy_channel = yy_channel.repeat(batch_size, 1, 1, 1).transpose(2, 3)
    ret = torch.cat([input_tensor, xx_channel.type_as(input_tensor), yy_channel.type_as(input_tensor)], dim=1)
    if self.with_r:
        rr = torch.sqrt(torch.pow(xx_channel.type_as(input_tensor)-0.5,2)+torch.pow(yy_channel.type_as(input_tensor)-0.5,2))
        ret = torch.cat([ret, rr], dim=1)
    return ret

class CoordConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, with_r=False):
        super().__init__()
        self.addcoords = AddCoords(with_r=with_r)
        in_channels += 2
        if with_r:
            in_channels += 1
        self.conv = Conv(in_channels, out_channels, k=kernel_size, s=stride)
    def forward(self, x):
        x = self.addcoords(x)
        x = self.conv(x)
        return x

# ===================== 注册模块 =====================
from ultralytics.nn import tasks
tasks.LSKA = LSKA
tasks.CoordConv = CoordConv

# ===================== 测试代码 =====================
from ultralytics import RTDETR

if __name__ == '__main__':
    # ✅ 这里路径已经修好！
    model = RTDETR('runs/detect/runs/FINAL_092_PLUS/weights/best.pt')

    model.val(
        data='data_final-3.yaml',
        imgsz=640,
        batch=8,
        device='0',
        workers=0,
        split='test',
        verbose=True
    )