"""Faithful PyTorch loader and static-spatial network for Spirula Vision Models (.sswp format 3).

Matches spirula-studio's WeightPack.cpp, Network.cpp, and Predictor.cpp op-for-op,
with explicit 4D SDPA for TensorRT Myelin FMHA fusion and precomputed constant
coordinate/RoPE tables for static 1008x1008 ONNX export.
"""
from __future__ import annotations

import math
from pathlib import Path
import struct
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import zstandard as zstd

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class WeightPack:
    """Reader for Spirula .sswp v1 weight packs (byte-grouped zstd frames)."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.meta: Dict[str, str] = {}
        self.entries: Dict[str, Tuple[bool, Tuple[int, ...], int, int]] = {}
        self.order: List[str] = []
        self._buf = self.path.read_bytes()
        if len(self._buf) < 16 or self._buf[:4] != b'SSWP':
            raise ValueError(f'{self.path}: not an SSWP file')
        ver, toc_bytes, count = struct.unpack('<III', self._buf[4:16])
        if ver != 1:
            raise ValueError(f'{self.path}: unsupported SSWP version {ver}')
        self._data_offset = 16 + toc_bytes
        toc = self._buf[16 : self._data_offset].decode('utf-8')
        next_off = 0
        for line in toc.splitlines():
            if not line:
                raise ValueError(f'{self.path}: empty TOC line')
            if line.startswith('@'):
                key, value = line[1:].split(' ', 1)
                self.meta[key] = value
                continue
            parts = line.split(' ')
            if len(parts) != 5:
                raise ValueError(f'{self.path}: bad TOC line {line!r}')
            name, dtype_s, shape_s, off_s, size_s = parts
            if dtype_s not in ('f16', 'f32'):
                raise ValueError(f'{self.path}: unsupported dtype {dtype_s}')
            f16 = dtype_s == 'f16'
            shape = () if shape_s == '-' else tuple(int(d) for d in shape_s.split('x'))
            off, nbytes = int(off_s), int(size_s)
            if off != next_off:
                raise ValueError(f'{self.path}: non-contiguous offset for {name}')
            next_off += nbytes
            self.entries[name] = (f16, shape, off, nbytes)
            self.order.append(name)
        if len(self.order) != count:
            raise ValueError(f'{self.path}: header count {count} != {len(self.order)}')
        if self._data_offset + next_off != len(self._buf):
            raise ValueError(f'{self.path}: trailing bytes after payload')
        self._dctx = zstd.ZstdDecompressor()

    def shape(self, name: str) -> Tuple[int, ...]:
        return self.entries[name][1]

    def read_tensor(self, name: str) -> torch.Tensor:
        f16, shape, off, nbytes = self.entries[name]
        elem = 2 if f16 else 4
        n = 1
        for dim in shape:
            n *= dim
        expected_bytes = n * elem
        frame = self._buf[self._data_offset + off : self._data_offset + off + nbytes]
        grouped = self._dctx.decompress(frame, max_output_size=expected_bytes)
        if len(grouped) != expected_bytes:
            raise ValueError(f'{name}: decompressed {len(grouped)} != {expected_bytes}')
        arr_u8 = np.frombuffer(grouped, dtype=np.uint8).reshape(elem, n).T.copy()
        dt = np.float16 if f16 else np.float32
        arr = arr_u8.view(dt).reshape(shape).astype(np.float32)
        return torch.from_numpy(arr)


def plain_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Unmasked 4D (B, H, S, D) SDPA structured for TensorRT Myelin FMHA fusion."""
    scale = q.shape[-1] ** -0.25
    return torch.softmax((q * scale) @ (k * scale).transpose(-2, -1), dim=-1) @ v


class ConvGN(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, stride: int = 1, gelu: bool = True, groups: int = 8):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=stride, padding=k // 2, bias=True)
        self.norm = nn.GroupNorm(groups, out_ch, eps=1e-5)
        self.gelu = gelu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(self.conv(x))
        if self.gelu:
            x = F.gelu(x, approximate='none')
        return x


class RCU(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, kernel_size=3, stride=1, padding=1, bias=True)
        self.c2 = nn.Conv2d(ch, ch, kernel_size=3, stride=1, padding=1, bias=True)

    def forward(self, x: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
        a = F.relu(x)
        b = F.relu(self.c1(a))
        return base + self.c2(b)


class FuseBlock(nn.Module):
    def __init__(self, ch: int, has_rcu1: bool):
        super().__init__()
        self.rcu1 = RCU(ch) if has_rcu1 else None
        self.rcu2 = RCU(ch)
        self.out = nn.Conv2d(ch, ch, kernel_size=1, stride=1, padding=0, bias=True)
        self.out_norm = nn.GroupNorm(8, ch, eps=1e-5)

    def forward(self, y: Optional[torch.Tensor], skip: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
        if y is not None:
            x = y + skip
            x = self.rcu1(skip, x)
            x = self.rcu2(x, x)
        else:
            x = self.rcu2(skip, skip)
        up = F.interpolate(x, size=target_hw, mode='bilinear', align_corners=False)
        return self.out_norm(self.out(up))


class ViTBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_hidden: int):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim, eps=1e-5)
        self.qkv = nn.Linear(dim, 3 * dim, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.ls1_gamma = nn.Parameter(torch.ones(dim))
        self.norm2 = nn.LayerNorm(dim, eps=1e-5)
        self.fc1 = nn.Linear(dim, mlp_hidden, bias=True)
        self.fc2 = nn.Linear(mlp_hidden, dim, bias=True)
        self.ls2_gamma = nn.Parameter(torch.ones(dim))

    @staticmethod
    def _apply_rope_split_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, prefix: int) -> torch.Tensor:
        batch, tokens, dim = x.shape
        t = self.norm1(x)
        qkv = self.qkv(t).reshape(batch, tokens, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        # Prefix tokens (cls + storage) are not rotated.
        q_rot = torch.cat((q[:, :, :prefix, :], self._apply_rope_split_half(q[:, :, prefix:, :], cos, sin)), dim=2)
        k_rot = torch.cat((k[:, :, :prefix, :], self._apply_rope_split_half(k[:, :, prefix:, :], cos, sin)), dim=2)
        att = plain_attention(q_rot, k_rot, v)
        att = att.transpose(1, 2).reshape(batch, tokens, dim)
        x = x + self.proj(att) * self.ls1_gamma

        t2 = self.norm2(x)
        t2 = self.fc2(F.gelu(self.fc1(t2), approximate='none'))
        x = x + t2 * self.ls2_gamma
        return x


class SsnetModel(nn.Module):
    """Single-input static-spatial ssnet::Network (format 3) taking RGB in [0, 1]."""

    def __init__(self, pack_path: Path | str, input_size: int = 1008):
        super().__init__()
        pack = WeightPack(pack_path)
        self.task = pack.meta['task']
        if pack.meta.get('format') != '3':
            raise ValueError(f"Expected SSWP format 3, got {pack.meta.get('format')}")
        self.outputs: List[Tuple[str, int, int]] = []
        ch_cursor = 0
        for item in pack.meta['outputs'].split():
            if ':' in item:
                name, c_s = item.split(':', 1)
                count = int(c_s)
            else:
                name, count = item, 1
            self.outputs.append((name, count, ch_cursor))
            ch_cursor += count
        self.channels = ch_cursor
        self.output_map = {name: (first, count) for name, count, first in self.outputs}

        self.input_size = int(input_size)
        self.dim = int(pack.shape('vit.cls_token')[-1])
        self.prefix = 1 + int(pack.shape('vit.storage_tokens')[1])
        self.patch = int(pack.shape('vit.patch_embed.proj.weight')[2])
        if self.input_size <= 0 or self.input_size % self.patch != 0:
            raise ValueError(f'input_size {self.input_size} must be a positive multiple of patch {self.patch}')
        self.grid_side = self.input_size // self.patch

        periods = pack.read_tensor('vit.rope_embed.periods')
        self.head_dim = 4 * len(periods)
        self.heads = self.dim // self.head_dim
        self.depth = 0
        while f'vit.blocks.{self.depth}.norm1.weight' in pack.entries:
            self.depth += 1
        self.out_ch = [int(pack.shape(f'proj.{i}.weight')[0]) for i in range(4)]
        self.features = int(pack.shape('rn.0.weight')[0])
        self.neck_ch = int(pack.shape('neck.0.weight')[0])
        self.fine_ch = int(pack.shape('d_full.0.weight')[0])
        self.has_scale_head = 'scale_head.0.weight' in pack.entries

        # Precompute constant normalization, coordinate grid, and split-half 2D RoPE tables.
        self.register_buffer('img_mean', torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer('img_std', torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1))
        xs = torch.linspace(-1.0, 1.0, self.input_size, dtype=torch.float32).view(1, 1, 1, self.input_size).expand(1, 1, self.input_size, self.input_size)
        ys = torch.linspace(-1.0, 1.0, self.input_size, dtype=torch.float32).view(1, 1, self.input_size, 1).expand(1, 1, self.input_size, self.input_size)
        self.register_buffer('coord_grid', torch.cat((xs, ys), dim=1).contiguous())

        g = self.grid_side
        py = 2.0 * (torch.arange(g, dtype=torch.float32) + 0.5) / g - 1.0
        px = 2.0 * (torch.arange(g, dtype=torch.float32) + 0.5) / g - 1.0
        gy, gx = torch.meshgrid(py, px, indexing='ij')
        periods_row = periods.to(dtype=torch.float32).reshape(1, -1)
        ay = (2.0 * math.pi) * gy.reshape(-1, 1) / periods_row
        ax = (2.0 * math.pi) * gx.reshape(-1, 1) / periods_row
        angles = torch.cat((ay, ax), dim=-1)
        self.register_buffer('rope_cos', torch.cos(angles).unsqueeze(0).unsqueeze(0).contiguous())
        self.register_buffer('rope_sin', torch.sin(angles).unsqueeze(0).unsqueeze(0).contiguous())

        # ViT trunk
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.dim))
        self.storage_tokens = nn.Parameter(torch.zeros(1, self.prefix - 1, self.dim))
        self.patch_embed = nn.Conv2d(3, self.dim, kernel_size=self.patch, stride=self.patch, bias=True)
        mlp_hidden = int(pack.shape('vit.blocks.0.mlp.fc1.weight')[0])
        self.blocks = nn.ModuleList([ViTBlock(self.dim, self.heads, mlp_hidden) for _ in range(self.depth)])
        self.vit_norm = nn.LayerNorm(self.dim, eps=1e-5)

        if self.has_scale_head:
            sh_hidden = int(pack.shape('scale_head.0.weight')[0])
            self.scale_head_0 = nn.Linear(self.dim, sh_hidden, bias=True)
            self.scale_head_2 = nn.Linear(sh_hidden, 1, bias=True)

        # DPT neck
        self.proj = nn.ModuleList([nn.Conv2d(self.dim, self.out_ch[i], 1, bias=True) for i in range(4)])
        self.resize_0 = nn.ConvTranspose2d(self.out_ch[0], self.out_ch[0], kernel_size=4, stride=4, bias=True)
        self.resize_1 = nn.ConvTranspose2d(self.out_ch[1], self.out_ch[1], kernel_size=2, stride=2, bias=True)
        self.resize_3 = nn.Conv2d(self.out_ch[3], self.out_ch[3], kernel_size=3, stride=2, padding=1, bias=True)
        self.rn = nn.ModuleList([nn.Conv2d(self.out_ch[i], self.features, 3, padding=1, bias=False) for i in range(4)])
        self.fuse = nn.ModuleList([FuseBlock(self.features, has_rcu1=(i != 3)) for i in range(4)])
        self.neck_0 = ConvGN(self.features, self.neck_ch, k=3, stride=1, gelu=True)

        # Detail & decoder branches
        f = self.fine_ch
        self.d_full_0 = ConvGN(5, f, k=3, stride=1, gelu=True)
        self.d_full_2 = ConvGN(f, f, k=3, stride=1, gelu=True)
        self.d_half_0 = ConvGN(f, 2 * f, k=3, stride=2, gelu=True)
        self.d_half_2 = ConvGN(2 * f, 2 * f, k=3, stride=1, gelu=True)
        self.up_half_0 = ConvGN(self.neck_ch + 2 * f, 2 * f, k=3, stride=1, gelu=True)
        self.up_half_2 = ConvGN(2 * f, 2 * f, k=3, stride=1, gelu=True)
        self.fine_0 = ConvGN(3 * f, 2 * f, k=3, stride=1, gelu=True)
        self.fine_2 = ConvGN(2 * f, 2 * f, k=3, stride=1, gelu=True)
        self.head = nn.Conv2d(2 * f, self.channels, kernel_size=1, stride=1, bias=True)

        self._load_pack(pack)

    def _load_pack(self, pack: WeightPack) -> None:
        used = {
            'vit.rope_embed.periods',
            'vit.mask_token',
            # FeatureFusionBlock creates rcu1 on fuse.3 too, but fuse(3, y=None) skips it (Network.cpp:322).
            'fuse.3.rcu1.c1.weight',
            'fuse.3.rcu1.c1.bias',
            'fuse.3.rcu1.c2.weight',
            'fuse.3.rcu1.c2.bias',
        }

        def copy_(param: torch.Tensor, name: str) -> None:
            t = pack.read_tensor(name)
            if tuple(t.shape) != tuple(param.shape):
                raise ValueError(f'Shape mismatch for {name}: pack {tuple(t.shape)} vs model {tuple(param.shape)}')
            with torch.no_grad():
                param.copy_(t)
            used.add(name)

        copy_(self.cls_token, 'vit.cls_token')
        copy_(self.storage_tokens, 'vit.storage_tokens')
        copy_(self.patch_embed.weight, 'vit.patch_embed.proj.weight')
        copy_(self.patch_embed.bias, 'vit.patch_embed.proj.bias')
        for b in range(self.depth):
            p = f'vit.blocks.{b}'
            blk = self.blocks[b]
            copy_(blk.norm1.weight, f'{p}.norm1.weight')
            copy_(blk.norm1.bias, f'{p}.norm1.bias')
            copy_(blk.qkv.weight, f'{p}.attn.qkv.weight')
            copy_(blk.qkv.bias, f'{p}.attn.qkv.bias')
            copy_(blk.proj.weight, f'{p}.attn.proj.weight')
            copy_(blk.proj.bias, f'{p}.attn.proj.bias')
            copy_(blk.ls1_gamma, f'{p}.ls1.gamma')
            copy_(blk.norm2.weight, f'{p}.norm2.weight')
            copy_(blk.norm2.bias, f'{p}.norm2.bias')
            copy_(blk.fc1.weight, f'{p}.mlp.fc1.weight')
            copy_(blk.fc1.bias, f'{p}.mlp.fc1.bias')
            copy_(blk.fc2.weight, f'{p}.mlp.fc2.weight')
            copy_(blk.fc2.bias, f'{p}.mlp.fc2.bias')
            copy_(blk.ls2_gamma, f'{p}.ls2.gamma')
        copy_(self.vit_norm.weight, 'vit.norm.weight')
        copy_(self.vit_norm.bias, 'vit.norm.bias')

        if self.has_scale_head:
            copy_(self.scale_head_0.weight, 'scale_head.0.weight')
            copy_(self.scale_head_0.bias, 'scale_head.0.bias')
            copy_(self.scale_head_2.weight, 'scale_head.2.weight')
            copy_(self.scale_head_2.bias, 'scale_head.2.bias')

        for i in range(4):
            copy_(self.proj[i].weight, f'proj.{i}.weight')
            copy_(self.proj[i].bias, f'proj.{i}.bias')
            copy_(self.rn[i].weight, f'rn.{i}.weight')
        copy_(self.resize_0.weight, 'resize.0.weight')
        copy_(self.resize_0.bias, 'resize.0.bias')
        copy_(self.resize_1.weight, 'resize.1.weight')
        copy_(self.resize_1.bias, 'resize.1.bias')
        copy_(self.resize_3.weight, 'resize.3.weight')
        copy_(self.resize_3.bias, 'resize.3.bias')

        for i in range(4):
            fb = self.fuse[i]
            p = f'fuse.{i}'
            if fb.rcu1 is not None:
                copy_(fb.rcu1.c1.weight, f'{p}.rcu1.c1.weight')
                copy_(fb.rcu1.c1.bias, f'{p}.rcu1.c1.bias')
                copy_(fb.rcu1.c2.weight, f'{p}.rcu1.c2.weight')
                copy_(fb.rcu1.c2.bias, f'{p}.rcu1.c2.bias')
            copy_(fb.rcu2.c1.weight, f'{p}.rcu2.c1.weight')
            copy_(fb.rcu2.c1.bias, f'{p}.rcu2.c1.bias')
            copy_(fb.rcu2.c2.weight, f'{p}.rcu2.c2.weight')
            copy_(fb.rcu2.c2.bias, f'{p}.rcu2.c2.bias')
            copy_(fb.out.weight, f'{p}.out.weight')
            copy_(fb.out.bias, f'{p}.out.bias')
            copy_(fb.out_norm.weight, f'{p}.out.norm.weight')
            copy_(fb.out_norm.bias, f'{p}.out.norm.bias')

        def copy_cgn(mod: ConvGN, prefix: str) -> None:
            copy_(mod.conv.weight, f'{prefix}.weight')
            copy_(mod.conv.bias, f'{prefix}.bias')
            copy_(mod.norm.weight, f'{prefix}.norm.weight')
            copy_(mod.norm.bias, f'{prefix}.norm.bias')

        copy_cgn(self.neck_0, 'neck.0')
        copy_cgn(self.d_full_0, 'd_full.0')
        copy_cgn(self.d_full_2, 'd_full.2')
        copy_cgn(self.d_half_0, 'd_half.0')
        copy_cgn(self.d_half_2, 'd_half.2')
        copy_cgn(self.up_half_0, 'up_half.0')
        copy_cgn(self.up_half_2, 'up_half.2')
        copy_cgn(self.fine_0, 'fine.0')
        copy_cgn(self.fine_2, 'fine.2')
        copy_(self.head.weight, 'head.weight')
        copy_(self.head.bias, 'head.bias')

        unused = set(pack.entries.keys()) - used
        if unused:
            raise ValueError(f'Unconsumed tensors in {pack.path}: {sorted(unused)}')

    def forward(self, image: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # image: [1, 3, input_size, input_size], float32 RGB in [0, 1]
        batch = image.shape[0]
        h = w = self.input_size
        h2 = w2 = (h + 1) // 2
        gh = gw = self.grid_side

        vit_in = (image - self.img_mean) / self.img_std
        detail_in = torch.cat((image * 2.0 - 1.0, self.coord_grid.expand(batch, -1, -1, -1)), dim=1)

        # Full-res detail branch
        f1 = self.d_full_2(self.d_full_0(detail_in))
        f2 = self.d_half_2(self.d_half_0(f1))

        # ViT encoder
        patches = self.patch_embed(vit_in)
        tokens = patches.flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(batch, -1, -1)
        sto = self.storage_tokens.expand(batch, -1, -1)
        x = torch.cat((cls, sto, tokens), dim=1)

        taps: List[torch.Tensor] = []
        step = self.depth // 4
        for b, blk in enumerate(self.blocks):
            x = blk(x, self.rope_cos, self.rope_sin, self.prefix)
            if (b + 1) % step == 0:
                taps.append(self.vit_norm(x[:, self.prefix :, :]))
        cls_norm = self.vit_norm(x[:, :1, :])

        scale: Optional[torch.Tensor] = None
        if self.has_scale_head:
            scale = self.scale_head_2(F.gelu(self.scale_head_0(cls_norm.squeeze(1)), approximate='none')).squeeze(-1)

        # DPT neck
        ls: List[torch.Tensor] = []
        for i in range(4):
            t_map = taps[i].transpose(1, 2).reshape(batch, self.dim, gh, gw)
            p = self.proj[i](t_map)
            if i == 0:
                r = self.resize_0(p)
            elif i == 1:
                r = self.resize_1(p)
            elif i == 2:
                r = p
            else:
                r = self.resize_3(p)
            ls.append(self.rn[i](r))

        lh = [4 * gh, 2 * gh, gh, (gh + 1) // 2]
        lw = [4 * gw, 2 * gw, gw, (gw + 1) // 2]
        y2 = self.fuse[3](None, ls[3], (lh[2], lw[2]))
        y1 = self.fuse[2](y2, ls[2], (lh[1], lw[1]))
        y0 = self.fuse[1](y1, ls[1], (lh[0], lw[0]))
        yf = self.fuse[0](y0, ls[0], (2 * lh[0], 2 * lw[0]))
        nk = self.neck_0(yf)
        y = F.interpolate(nk, size=(h2, w2), mode='bilinear', align_corners=False)

        yh = self.up_half_2(self.up_half_0(torch.cat((y, f2), dim=1)))
        up = F.interpolate(yh, size=(h, w), mode='bilinear', align_corners=False)
        g = self.fine_2(self.fine_0(torch.cat((up, f1), dim=1)))
        raw = self.head(g)
        return raw, scale
