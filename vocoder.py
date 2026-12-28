"""24 kHz decoder for pretrained Vocos mel weights. Inference-only adaptation of
Vocos 0.1.0, Copyright (c) 2023 Charactr Inc. See vendor/Vocos-LICENSE.txt."""
import torch
from torch import nn
import torch.nn.functional as F
from pathlib import Path

RATE=24000;HOP=256;NFFT=1024;MELS=100
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.dwconv=nn.Conv1d(512,512,7,padding=3,groups=512)
        self.norm=nn.LayerNorm(512,eps=1e-6)
        self.pwconv1=nn.Linear(512,1536);self.pwconv2=nn.Linear(1536,512)
        self.gamma=nn.Parameter(torch.ones(512))
    def forward(self,x):
        q=self.norm(self.dwconv(x.transpose(1,2)).transpose(1,2))
        return x+self.gamma*self.pwconv2(F.gelu(self.pwconv1(q)))
class Vocoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone=nn.Module()
        self.backbone.embed=nn.Conv1d(100,512,7,padding=3)
        self.backbone.norm=nn.LayerNorm(512,eps=1e-6)
        self.backbone.convnext=nn.ModuleList([Block() for _ in range(8)])
        self.backbone.final_layer_norm=nn.LayerNorm(512,eps=1e-6)
        self.head=nn.Module();self.head.out=nn.Linear(512,1026)
        self.register_buffer('window',torch.hann_window(1024),persistent=False)
    def forward(self,mel):
        b=self.backbone
        h=b.norm(b.embed(mel.transpose(1,2)).transpose(1,2))
        for block in b.convnext:h=block(h)
        mag,ang=self.head.out(b.final_layer_norm(h)).float().transpose(1,2).chunk(2,1)
        spec=torch.polar(mag.exp().clamp(max=100),ang)
        return torch.istft(spec,NFFT,HOP,window=self.window.float(),center=True)
