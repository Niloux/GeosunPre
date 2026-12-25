"""Adapters for the pinned LoMa and Spirula Vision Models native tensor contracts."""
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

GROUNDING_CLASSES = (
    'person', 'vehicle', 'animal', 'sky', 'water', 'glass', 'mirror', 'screen', 'valid'
)


class Detector(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        # DaD owns ImageNet normalization; callers supply RGB / 255.
        return self.model.forward_impl(image).float()


class Descriptor(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image, keypoints):
        dense = self.model(image).float()
        return F.grid_sample(dense, keypoints[:, None], mode='bilinear',
                             align_corners=False)[:, :, 0].transpose(1, 2).float()


def fix_descriptor_positions(model):
    vit = model.encoder.frozen_dinov2.dinov2_vitl14
    with torch.inference_mode():
        image = torch.zeros((1, 3, 784, 784), device='cuda')
        patches = vit.patch_embed(image)
        tokens = torch.cat((vit.cls_token.expand(1, -1, -1), patches), dim=1)
        vit.register_buffer('_export_positions', vit.interpolate_pos_encoding(tokens, 784, 784))

    def positions(self, x, width, height):
        return self._export_positions.to(x.dtype)

    vit.interpolate_pos_encoding = MethodType(positions, vit)

    # The upstream compiler-disable decorator cannot be traced by ONNX.
    def frozen_forward(self, image):
        features = self.dinov2_vitl14.forward_features(image)['x_norm_patchtokens']
        return [features.transpose(1, 2).reshape(1, 1024, 56, 56)], [(56, 56)]

    model.encoder.frozen_dinov2.forward = MethodType(frozen_forward, model.encoder.frozen_dinov2)


class Matcher(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    @staticmethod
    def attention(q, k, v, mask):
        similarity = (q @ k.transpose(2, 3)) * (q.shape[3] ** -.5)
        similarity = torch.where(mask[:, None, None, :] > 0, similarity, -10000.)
        return F.softmax(similarity, dim=3) @ v

    def encoding(self, keypoints):
        batch = keypoints.shape[0]
        projected = self.model.posenc.Wr(keypoints)
        cosine = torch.stack((projected.cos(), projected.cos()), dim=3).reshape(batch, -1, 64)
        sine = torch.stack((projected.sin(), projected.sin()), dim=3).reshape(batch, -1, 64)
        return cosine[:, None], sine[:, None]

    def self_attention(self, block, x, encoding, mask):
        batch = x.shape[0]
        qkv = block.Wqkv(x).reshape(batch, -1, block.num_heads, block.head_dim, 3).transpose(1, 2)
        def rotary(tensor):
            # Explicit pairs avoid the legacy ONNX exporter's negative-axis unflatten.
            rotated = torch.stack((-tensor[:, :, :, 1::2], tensor[:, :, :, ::2]), dim=4)
            rotated = rotated.reshape(batch, block.num_heads, -1, block.head_dim)
            return tensor * encoding[0] + rotated * encoding[1]
        q = rotary(qkv.select(4, 0))
        k = rotary(qkv.select(4, 1))
        context = self.attention(q, k, qkv.select(4, 2), mask)
        message = block.out_proj(context.transpose(1, 2).reshape(batch, -1, block.embed_dim))
        return x + block.ffn(torch.cat((x, message), 2))

    def cross_attention(self, block, a, b, ma, mb):
        batch = a.shape[0]
        qka, qkb = block.to_qk(a), block.to_qk(b)
        va, vb = block.to_v(a), block.to_v(b)
        qka, qkb, va, vb = [t.reshape(batch, -1, block.heads, t.shape[-1] // block.heads).transpose(1, 2)
                             for t in (qka, qkb, va, vb)]
        xa = block.to_out(self.attention(qka, qkb, vb, mb).transpose(1, 2).reshape(batch, -1, block.to_out.in_features))
        xb = block.to_out(self.attention(qkb, qka, va, ma).transpose(1, 2).reshape(batch, -1, block.to_out.in_features))
        return (a + block.ffn(torch.cat((a, xa), 2)),
                b + block.ffn(torch.cat((b, xb), 2)))

    def forward(self, ka, kb, da, db, mask_a, mask_b):
        a, b = self.model.input_proj(da), self.model.input_proj(db)
        ea, eb = self.encoding(ka), self.encoding(kb)
        for layer in self.model.transformers:
            a = self.self_attention(layer.self_attn, a, ea, mask_a)
            b = self.self_attention(layer.self_attn, b, eb, mask_b)
            a, b = self.cross_attention(layer.cross_attn, a, b, mask_a, mask_b)
        final = self.model.log_assignment[-1].final_proj
        a, b = final(a) / 4., final(b) / 4.  # 256 ** 0.25
        similarity = a @ b.transpose(1, 2)
        pa = F.softmax(torch.where(mask_b[:, None, :] > 0, similarity, -10000.), dim=2)
        pb = F.softmax(torch.where(mask_a[:, :, None] > 0, similarity, -10000.), dim=1)
        scores = pa * pb * mask_a[:, :, None] * mask_b[:, None, :]
        confidence, index = scores.max(2)
        reverse = scores.argmax(1)
        mutual = reverse.gather(1, index) == torch.arange(ka.shape[1], device=ka.device)[None]
        valid = mutual & (confidence > .1) & (mask_a > 0) & (mask_b.gather(1, index) > 0)
        return torch.where(valid, index, -1).to(torch.int32), torch.where(mutual, confidence, 0.).float()


class Geometry(nn.Module):
    """Spirula geometry-base single-pass adapter at fixed 1008x1008 RGB/255.

    Drops raw rays (channels 0..2); decodes residual normal (nx, ny, nz - 1.0) into
    unit-length HWC OpenCV camera-frame normals alongside raw logd, sigmoid probabilities,
    and global log_scale.
    """
    def __init__(self, model):
        super().__init__()
        if model.task != 'geometry' or not model.has_scale_head:
            raise ValueError('Geometry wrapper requires a Spirula geometry model with scale_head')
        expected = {'rays': (0, 3), 'normal': (3, 3), 'logd': (6, 1),
                    'sky': (7, 1), 'see_through': (8, 1), 'valid': (9, 1)}
        for key, spec in expected.items():
            if model.output_map.get(key) != spec:
                raise ValueError(f'Unexpected geometry output layout for {key}: {model.output_map}')
        self.model = model

    def forward(self, image):
        raw, scale = self.model(image)
        raw = raw.float()
        n_xy = raw[:, 3:5]
        n_z = raw[:, 5:6] - 1.0
        normal = F.normalize(torch.cat((n_xy, n_z), dim=1), dim=1, eps=1e-12)
        normal = normal.permute(0, 2, 3, 1).contiguous()
        logd = raw[:, 6]
        sky = torch.sigmoid(raw[:, 7])
        see_through = torch.sigmoid(raw[:, 8])
        valid = torch.sigmoid(raw[:, 9])
        log_scale = scale.float().reshape(1)
        return normal, logd, sky, see_through, valid, log_scale


class Grounding(nn.Module):
    """Spirula masks-small adapter at fixed 1008x1008 RGB/255 returning 9-class CHW probabilities."""
    def __init__(self, model):
        super().__init__()
        if model.task != 'masks':
            raise ValueError('Grounding wrapper requires a Spirula masks model')
        names = tuple(name for name, _, _ in model.outputs)
        if names != GROUNDING_CLASSES:
            raise ValueError(f'Unexpected masks class order: {names}')
        self.model = model

    def forward(self, image):
        raw, _ = self.model(image)
        return torch.sigmoid(raw.float())
