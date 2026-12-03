"""Offline PyTorch -> .gsw weight packer and parity reference generator (zero TRT/ONNX)."""
import argparse
import json
import os
from pathlib import Path
import struct
import sys

import numpy as np
from PIL import Image
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from networks import (
    Descriptor,
    Detector,
    Geometry,
    Grounding,
    Matcher,
    TextOnlyGeometryEncoder,
    fix_descriptor_positions,
    fix_geometry_positions,
    freeze_grounding_rotary,
    fuse_grounding_attention,
)
from resources import (
    GEOMETRY_REVISION,
    GROUNDING_SHA256,
    MOGE_COMMIT,
    SAM3_COMMIT,
    geometry_weights,
    grounding_weights,
    loma_source,
    moge_source,
    sam3_source,
    sha256,
    torch_weights,
)

ALIGN_BYTES = 64
DTYPE_NAMES = {
    np.dtype(np.float32): "f32",
    np.dtype(np.float16): "f16",
    np.dtype(np.int32): "i32",
    np.dtype(np.int64): "i64",
}


def align_up(n: int, align: int = ALIGN_BYTES) -> int:
    return (n + (align - 1)) & ~(align - 1)


def write_gsw(path: Path, model_name: str, meta: dict, tensors: dict[str, np.ndarray]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    tensors_meta = {}
    ordered = []
    running_offset = 0
    for name, arr in tensors.items():
        arr = np.ascontiguousarray(arr)
        if arr.dtype not in DTYPE_NAMES:
            raise ValueError(f"Unsupported dtype {arr.dtype} for tensor {name}")
        running_offset = align_up(running_offset)
        raw = arr.tobytes(order="C")
        tensors_meta[name] = {
            "dtype": DTYPE_NAMES[arr.dtype],
            "shape": [int(d) for d in arr.shape],
            "offset": int(running_offset),
            "length": int(len(raw)),
        }
        ordered.append((running_offset, raw))
        running_offset += len(raw)

    header = {
        "format": "gsw",
        "version": 1,
        "model": model_name,
        "meta": meta,
        "tensors": tensors_meta,
    }
    json_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    header_end = 8 + len(json_bytes)
    payload_offset = align_up(header_end)
    header_pad = payload_offset - header_end

    tmp = path.with_name(path.name + ".writing")
    with tmp.open("wb") as f:
        f.write(b"GSW1")
        f.write(struct.pack("<I", len(json_bytes)))
        f.write(json_bytes)
        if header_pad > 0:
            f.write(b"\x00" * header_pad)
        written = 0
        for off, raw in ordered:
            if off > written:
                f.write(b"\x00" * (off - written))
                written = off
            f.write(raw)
            written += len(raw)
    os.replace(tmp, path)
    mb = path.stat().st_size / (1024 * 1024)
    print(f"Wrote {path} ({len(ordered)} tensors, {mb:.2f} MiB)", flush=True)


def np_f32(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().to(torch.float32).contiguous().numpy()


def np_f16(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().to(torch.float16).contiguous().numpy()


def fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
    scale = bn.weight.double() / torch.sqrt(bn.running_var.double() + bn.eps)
    w = conv.weight.double() * scale.view(-1, 1, 1, 1)
    b_conv = conv.bias.double() if conv.bias is not None else torch.zeros_like(scale)
    b = (b_conv - bn.running_mean.double()) * scale + bn.bias.double()
    return w, b


def fold_linear_layerscale(linear: nn.Linear, gamma: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    g = gamma.double()
    w = linear.weight.double() * g.view(-1, 1)
    b = linear.bias.double() * g if linear.bias is not None else torch.zeros_like(g)
    return w, b


def permute_loma_wqkv(weight: torch.Tensor, bias: torch.Tensor, num_heads: int,
                      head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    embed_dim = num_heads * head_dim
    w = weight.detach().reshape(num_heads, head_dim, 3, embed_dim)
    w = w.permute(2, 0, 1, 3).contiguous().reshape(3 * embed_dim, embed_dim)
    b = bias.detach().reshape(num_heads, head_dim, 3)
    b = b.permute(2, 0, 1).contiguous().reshape(3 * embed_dim)
    return w, b


def export_conv_refiner(tensors: dict[str, np.ndarray], prefix: str, refiner: nn.Module,
                        num_hidden: int) -> None:
    w, b = fold_conv_bn(refiner.block1[0], refiner.block1[1])
    tensors[f"{prefix}.b1.c1.w"] = np_f16(w)
    tensors[f"{prefix}.b1.c1.b"] = np_f32(b)
    tensors[f"{prefix}.b1.c2.w"] = np_f16(refiner.block1[3].weight)
    tensors[f"{prefix}.b1.c2.b"] = np_f32(refiner.block1[3].bias)

    for hb in range(num_hidden):
        blk = refiner.hidden_blocks[hb]
        w, b = fold_conv_bn(blk[0], blk[1])
        tensors[f"{prefix}.hb.{hb}.c1.w"] = np_f16(w)
        tensors[f"{prefix}.hb.{hb}.c1.b"] = np_f32(b)
        tensors[f"{prefix}.hb.{hb}.c2.w"] = np_f16(blk[3].weight)
        tensors[f"{prefix}.hb.{hb}.c2.b"] = np_f32(blk[3].bias)

    tensors[f"{prefix}.out.w"] = np_f32(refiner.out_conv.weight)
    tensors[f"{prefix}.out.b"] = np_f32(refiner.out_conv.bias)


def export_vgg_stages(tensors: dict[str, np.ndarray], prefix: str, layers: nn.ModuleList) -> None:
    stage = 0
    conv_idx = 0
    i = 0
    while i < len(layers):
        layer = layers[i]
        if isinstance(layer, nn.MaxPool2d):
            stage += 1
            conv_idx = 0
            i += 1
        elif isinstance(layer, nn.Conv2d):
            bn = layers[i + 1]
            assert isinstance(bn, nn.BatchNorm2d)
            w, b = fold_conv_bn(layer, bn)
            tensors[f"{prefix}.{stage}.{conv_idx}.w"] = np_f16(w)
            tensors[f"{prefix}.{stage}.{conv_idx}.b"] = np_f32(b)
            conv_idx += 1
            i += 3  # Conv, BN, ReLU
        else:
            raise RuntimeError(f"Unexpected VGG layer {type(layer)} at index {i}")


def export_dinov2(tensors: dict[str, np.ndarray], prefix: str, vit: nn.Module) -> None:
    tensors[f"{prefix}.patch.w"] = np_f16(vit.patch_embed.proj.weight)
    tensors[f"{prefix}.patch.b"] = np_f32(vit.patch_embed.proj.bias)
    tensors[f"{prefix}.cls_token"] = np_f32(vit.cls_token)
    tensors[f"{prefix}.pos_embed"] = np_f32(vit._export_positions)

    for i, blk in enumerate(vit.blocks):
        bp = f"{prefix}.b.{i}"
        tensors[f"{bp}.norm1.w"] = np_f32(blk.norm1.weight)
        tensors[f"{bp}.norm1.b"] = np_f32(blk.norm1.bias)
        tensors[f"{bp}.qkv.w"] = np_f16(blk.attn.qkv.weight)
        tensors[f"{bp}.qkv.b"] = np_f32(blk.attn.qkv.bias)
        pw, pb = fold_linear_layerscale(blk.attn.proj, blk.ls1.gamma)
        tensors[f"{bp}.proj.w"] = np_f16(pw)
        tensors[f"{bp}.proj.b"] = np_f32(pb)
        tensors[f"{bp}.norm2.w"] = np_f32(blk.norm2.weight)
        tensors[f"{bp}.norm2.b"] = np_f32(blk.norm2.bias)
        tensors[f"{bp}.fc1.w"] = np_f16(blk.mlp.fc1.weight)
        tensors[f"{bp}.fc1.b"] = np_f32(blk.mlp.fc1.bias)
        fw, fb = fold_linear_layerscale(blk.mlp.fc2, blk.ls2.gamma)
        tensors[f"{bp}.fc2.w"] = np_f16(fw)
        tensors[f"{bp}.fc2.b"] = np_f32(fb)

    tensors[f"{prefix}.norm.w"] = np_f32(vit.norm.weight)
    tensors[f"{prefix}.norm.b"] = np_f32(vit.norm.bias)


def load_loma_fp32(source: Path):
    sys.path.insert(0, str(source / "src"))
    weights = torch_weights()
    from loma import LoMa, LoMaB
    import loma.descriptor.dedode as dedode
    import loma.detector.dad as dad

    dedode.amp_dtype = dad.amp_dtype = torch.float32
    original = torch.hub.load_state_dict_from_url

    def local_weights(url, **kwargs):
        return torch.load(weights[url.rsplit("/", 1)[-1]], map_location="cpu", weights_only=True)

    torch.hub.load_state_dict_from_url = local_weights
    try:
        model = LoMa(LoMaB(compile=False, mp=False)).eval().float().cuda()
    finally:
        torch.hub.load_state_dict_from_url = original

    for module in model.modules():
        if hasattr(module, "amp"):
            module.amp = False
        if hasattr(module, "amp_dtype"):
            module.amp_dtype = torch.float32
    fix_descriptor_positions(model._descriptor)
    return model


def export_detector(out_dir: Path, loma_model) -> None:
    det = loma_model._detector
    tensors: dict[str, np.ndarray] = {}
    export_vgg_stages(tensors, "enc", det.encoder.layers)
    for scale in ("8", "4", "2", "1"):
        export_conv_refiner(tensors, f"dec.{scale}", det.decoder.layers[scale], num_hidden=3)
    meta = {
        "arch": "dad_dedode_s",
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "scales": ["8", "4", "2", "1"],
        "hidden_blocks": 3,
        "head_dim": 1,
        "residual": True,
    }
    write_gsw(out_dir / "weights" / "detector.gsw", "detector", meta, tensors)


def export_descriptor(out_dir: Path, loma_model) -> None:
    desc = loma_model._descriptor
    tensors: dict[str, np.ndarray] = {}
    export_vgg_stages(tensors, "vgg", desc.encoder.vgg.layers)
    export_dinov2(tensors, "vit", desc.encoder.frozen_dinov2.dinov2_vitl14)
    for scale in ("14", "8", "4", "2", "1"):
        export_conv_refiner(tensors, f"dec.{scale}", desc.decoder.layers[scale], num_hidden=5)
    meta = {
        "arch": "dedode_g",
        "input_size": [784, 784],
        "scales": ["14", "8", "4", "2", "1"],
        "hidden_blocks": 5,
        "head_dim": 256,
        "residual": True,
        "vit_embed_dim": 1024,
        "vit_depth": 24,
        "vit_num_heads": 16,
        "vit_patch_size": 14,
        "vit_grid": [56, 56],
    }
    write_gsw(out_dir / "weights" / "descriptor.gsw", "descriptor", meta, tensors)


def export_matcher(out_dir: Path, loma_model) -> None:
    assert isinstance(loma_model.input_proj, nn.Identity)
    tensors: dict[str, np.ndarray] = {}
    tensors["posenc.w"] = np_f32(loma_model.posenc.Wr.weight)

    n_layers = len(loma_model.transformers)
    for i, layer in enumerate(loma_model.transformers):
        sa = layer.self_attn
        qw, qb = permute_loma_wqkv(sa.Wqkv.weight, sa.Wqkv.bias, sa.num_heads, sa.head_dim)
        tensors[f"l.{i}.sa.qkv.w"] = np_f16(qw)
        tensors[f"l.{i}.sa.qkv.b"] = np_f32(qb)
        tensors[f"l.{i}.sa.out.w"] = np_f16(sa.out_proj.weight)
        tensors[f"l.{i}.sa.out.b"] = np_f32(sa.out_proj.bias)
        tensors[f"l.{i}.sa.ffn0.w"] = np_f16(sa.ffn[0].weight)
        tensors[f"l.{i}.sa.ffn0.b"] = np_f32(sa.ffn[0].bias)
        tensors[f"l.{i}.sa.ffn_ln.w"] = np_f32(sa.ffn[1].weight)
        tensors[f"l.{i}.sa.ffn_ln.b"] = np_f32(sa.ffn[1].bias)
        tensors[f"l.{i}.sa.ffn1.w"] = np_f16(sa.ffn[3].weight)
        tensors[f"l.{i}.sa.ffn1.b"] = np_f32(sa.ffn[3].bias)

        ca = layer.cross_attn
        tensors[f"l.{i}.ca.qk.w"] = np_f16(ca.to_qk.weight)
        tensors[f"l.{i}.ca.qk.b"] = np_f32(ca.to_qk.bias)
        tensors[f"l.{i}.ca.v.w"] = np_f16(ca.to_v.weight)
        tensors[f"l.{i}.ca.v.b"] = np_f32(ca.to_v.bias)
        tensors[f"l.{i}.ca.out.w"] = np_f16(ca.to_out.weight)
        tensors[f"l.{i}.ca.out.b"] = np_f32(ca.to_out.bias)
        tensors[f"l.{i}.ca.ffn0.w"] = np_f16(ca.ffn[0].weight)
        tensors[f"l.{i}.ca.ffn0.b"] = np_f32(ca.ffn[0].bias)
        tensors[f"l.{i}.ca.ffn_ln.w"] = np_f32(ca.ffn[1].weight)
        tensors[f"l.{i}.ca.ffn_ln.b"] = np_f32(ca.ffn[1].bias)
        tensors[f"l.{i}.ca.ffn1.w"] = np_f16(ca.ffn[3].weight)
        tensors[f"l.{i}.ca.ffn1.b"] = np_f32(ca.ffn[3].bias)

    final_proj = loma_model.log_assignment[-1].final_proj
    tensors["final_proj.w"] = np_f32(final_proj.weight)
    tensors["final_proj.b"] = np_f32(final_proj.bias)

    meta = {
        "arch": "loma_b",
        "embed_dim": 256,
        "n_layers": n_layers,
        "num_heads": 4,
        "head_dim": 64,
        "min_confidence": 0.1,
    }
    write_gsw(out_dir / "weights" / "matcher.gsw", "matcher", meta, tensors)


def image_tensor(path: Path, width: int, height: int) -> torch.Tensor:
    with Image.open(path) as img:
        pixels = np.array(img.convert("RGB").resize((width, height), Image.Resampling.BICUBIC))
    return torch.from_numpy(pixels).permute(2, 0, 1)[None].cuda().float() / 255.0


def extract_keypoints(logits: torch.Tensor, count: int = 3072) -> torch.Tensor:
    pooled = torch.nn.functional.max_pool2d(logits, 3, 1, 1)
    scores = torch.where(logits == pooled, logits, -torch.inf).flatten()
    indices = scores.topk(count).indices
    h, w = logits.shape[-2:]
    xy = torch.stack((indices % w + 0.5, indices // w + 0.5), dim=1)
    return (2.0 * xy / xy.new_tensor([w, h]) - 1.0).float()[None]


def export_loma_references(out_dir: Path, source: Path, loma_model) -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    refs = out_dir / "references"
    refs.mkdir(parents=True, exist_ok=True)

    img_a = source / "assets" / "0015_A.jpg"
    img_b = source / "assets" / "0015_B.jpg"
    det = Detector(loma_model._detector).eval()
    desc = Descriptor(loma_model._descriptor).eval()
    matcher = Matcher(loma_model).eval()

    with torch.inference_mode():
        for w, h in ((1536, 1152), (1152, 1536), (1536, 1536)):
            x = image_tensor(img_a, w, h)
            y = det(x)
            write_gsw(
                refs / f"detector_{w}x{h}.gsw",
                f"ref_detector_{w}x{h}",
                {"width": w, "height": h},
                {"input0": np_f32(x), "output0": np_f32(y)},
            )

        k_a = extract_keypoints(det(image_tensor(img_a, 1536, 1152)), 3072)
        k_b = extract_keypoints(det(image_tensor(img_b, 1536, 1152)), 3072)
        im_a_784 = image_tensor(img_a, 784, 784)
        im_b_784 = image_tensor(img_b, 784, 784)
        d_a = desc(im_a_784, k_a)
        d_b = desc(im_b_784, k_b)
        write_gsw(
            refs / "descriptor.gsw",
            "ref_descriptor",
            {},
            {"input0": np_f32(im_a_784), "input1": np_f32(k_a), "output0": np_f32(d_a)},
        )

        def save_matcher_ref(name: str, na: int, nb: int) -> None:
            ka = torch.zeros((1, 3072, 2), device="cuda")
            kb = torch.zeros((1, 3072, 2), device="cuda")
            da = torch.zeros((1, 3072, 256), device="cuda")
            db = torch.zeros((1, 3072, 256), device="cuda")
            ma = torch.zeros((1, 3072), device="cuda")
            mb = torch.zeros((1, 3072), device="cuda")
            ka[:, :na] = k_a[:, :na]
            kb[:, :nb] = k_b[:, :nb]
            da[:, :na] = d_a[:, :na]
            db[:, :nb] = d_b[:, :nb]
            ma[:, :na] = 1.0
            mb[:, :nb] = 1.0
            matches, conf = matcher(ka, kb, da, db, ma, mb)
            write_gsw(
                refs / f"{name}.gsw",
                f"ref_{name}",
                {"na": na, "nb": nb},
                {
                    "ka": np_f32(ka),
                    "kb": np_f32(kb),
                    "da": np_f32(da),
                    "db": np_f32(db),
                    "mask_a": np_f32(ma),
                    "mask_b": np_f32(mb),
                    "output0": matches.detach().cpu().numpy().astype(np.int32),
                    "output1": np_f32(conf),
                },
            )

        save_matcher_ref("matcher", 1536, 1800)
        save_matcher_ref("matcher_full", 3072, 3072)


def load_geometry_fp32():
    sys.path.insert(0, str(moge_source()))
    from moge.model.v2 import MoGeModel

    model = MoGeModel.from_pretrained(geometry_weights()).eval().float().cuda()
    fix_geometry_positions(model, 560)
    return Geometry(model, 1600).eval()


def export_conv_stack(tensors: dict[str, np.ndarray], prefix: str, stack: nn.Module,
                      fp32_out: bool = True) -> None:
    for lvl in range(5):
        in_blk = stack.input_blocks[lvl]
        assert isinstance(in_blk, nn.Conv2d)
        tensors[f"{prefix}.in.{lvl}.w"] = np_f16(in_blk.weight)
        tensors[f"{prefix}.in.{lvl}.b"] = np_f32(in_blk.bias)

    for lvl in range(4):
        resamp = stack.resamplers[lvl]
        if isinstance(resamp[0], nn.ConvTranspose2d):
            tensors[f"{prefix}.up.{lvl}.deconv.w"] = np_f16(resamp[0].weight)
            tensors[f"{prefix}.up.{lvl}.deconv.b"] = np_f32(resamp[0].bias)
        conv = resamp[1]
        assert isinstance(conv, nn.Conv2d)
        tensors[f"{prefix}.up.{lvl}.conv.w"] = np_f16(conv.weight)
        tensors[f"{prefix}.up.{lvl}.conv.b"] = np_f32(conv.bias)

    for lvl in range(5):
        for r, blk in enumerate(stack.res_blocks[lvl]):
            assert isinstance(blk.layers[0], nn.Identity)
            assert isinstance(blk.layers[3], nn.Identity)
            assert isinstance(blk.skip_connection, nn.Identity)
            tensors[f"{prefix}.res.{lvl}.{r}.c1.w"] = np_f16(blk.layers[2].weight)
            tensors[f"{prefix}.res.{lvl}.{r}.c1.b"] = np_f32(blk.layers[2].bias)
            tensors[f"{prefix}.res.{lvl}.{r}.c2.w"] = np_f16(blk.layers[5].weight)
            tensors[f"{prefix}.res.{lvl}.{r}.c2.b"] = np_f32(blk.layers[5].bias)

    out_blk = stack.output_blocks[4]
    if isinstance(out_blk, nn.Conv2d):
        tensors[f"{prefix}.out.w"] = np_f32(out_blk.weight) if fp32_out else np_f16(out_blk.weight)
        tensors[f"{prefix}.out.b"] = np_f32(out_blk.bias)


def export_geometry(out_dir: Path, geom_wrapper: Geometry) -> None:
    moge = geom_wrapper.model
    tensors: dict[str, np.ndarray] = {}
    export_dinov2(tensors, "vit", moge.encoder.backbone)
    for i, proj in enumerate(moge.encoder.output_projections):
        assert isinstance(proj, nn.Conv2d)
        tensors[f"enc.proj.{i}.w"] = np_f16(proj.weight)
        tensors[f"enc.proj.{i}.b"] = np_f32(proj.bias)

    export_conv_stack(tensors, "neck", moge.neck, fp32_out=True)
    export_conv_stack(tensors, "points", moge.points_head, fp32_out=True)
    export_conv_stack(tensors, "normal", moge.normal_head, fp32_out=True)
    export_conv_stack(tensors, "mask", moge.mask_head, fp32_out=True)

    for idx, layer_idx in enumerate((0, 2, 4)):
        lin = moge.scale_head[layer_idx]
        assert isinstance(lin, nn.Linear)
        tensors[f"scale.{idx}.w"] = np_f32(lin.weight)
        tensors[f"scale.{idx}.b"] = np_f32(lin.bias)

    meta = {
        "arch": "moge2_vitl",
        "input_size": [560, 560],
        "tokens": 1600,
        "intermediate_layers": [5, 11, 17, 23],
        "remap_output": "exp",
    }
    write_gsw(out_dir / "weights" / "geometry.gsw", "geometry", meta, tensors)


def export_geometry_references(out_dir: Path, source: Path, geom_wrapper: Geometry) -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    refs = out_dir / "references"
    refs.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        for img_name, ref_name in (("0015_A.jpg", "geometry.gsw"), ("0015_B.jpg", "geometry_B.gsw")):
            x = image_tensor(source / "assets" / img_name, 560, 560)
            pts, norm, mask, scale = geom_wrapper(x)
            write_gsw(
                refs / ref_name,
                f"ref_{Path(ref_name).stem}",
                {"size": 560},
                {
                    "input0": np_f32(x),
                    "output0": np_f32(pts),
                    "output1": np_f32(norm),
                    "output2": np_f32(mask),
                    "output3": np_f32(scale),
                },
            )


def load_grounding_fp32(sam3_path: str | None = None):
    source = sam3_source()
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    from sam3.model_builder import build_sam3_image_model
    import sam3.model.encoder as encoder
    import sam3.model.vitdet as vitdet
    import sam3.model.model_misc as model_misc
    from sam3.model.data_misc import FindStage
    from sam3.model.geometry_encoders import Prompt

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp = lambda *_: None
    torch.backends.cuda.enable_mem_efficient_sdp = lambda *_: None
    torch.backends.cuda.enable_math_sdp(True)
    vitdet.addmm_act = lambda act_cls, linear, x: act_cls()(linear(x))

    bpe_path = source / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz"
    model = (
        build_sam3_image_model(
            bpe_path=str(bpe_path),
            device="cuda",
            eval_mode=True,
            checkpoint_path=str(grounding_weights(sam3_path)),
            load_from_HF=False,
            enable_segmentation=True,
            enable_inst_interactivity=False,
            compile=False,
        )
        .float()
        .eval()
        .cuda()
        .requires_grad_(False)
    )
    wrapper = Grounding(model, ["person", "shadow", "robot", "sky"], 20, FindStage, Prompt).cuda().eval()
    freeze_grounding_rotary(model, vitdet)
    fuse_grounding_attention(model, vitdet, encoder, model_misc)
    model.geometry_encoder = TextOnlyGeometryEncoder(model.geometry_encoder).eval()
    return wrapper, vitdet


def export_mha(tensors: dict[str, np.ndarray], prefix: str, mha: nn.Module, w_fn=np_f16) -> None:
    if hasattr(mha, "attention"):
        mha = mha.attention
    d = mha.embed_dim
    wq, wk, wv = mha.in_proj_weight.detach().split(d, dim=0)
    bq, bk, bv = mha.in_proj_bias.detach().split(d, dim=0)
    tensors[f"{prefix}.q.w"] = w_fn(wq)
    tensors[f"{prefix}.q.b"] = np_f32(bq)
    tensors[f"{prefix}.k.w"] = w_fn(wk)
    tensors[f"{prefix}.k.b"] = np_f32(bk)
    tensors[f"{prefix}.v.w"] = w_fn(wv)
    tensors[f"{prefix}.v.b"] = np_f32(bv)
    tensors[f"{prefix}.out.w"] = w_fn(mha.out_proj.weight)
    tensors[f"{prefix}.out.b"] = np_f32(mha.out_proj.bias)


def export_grounding(out_dir: Path, wrapper: Grounding, vitdet_mod) -> None:
    m = wrapper.model
    tensors: dict[str, np.ndarray] = {}

    # Baked prompt buffers (batch-first [4, 32, 256] and inverted valid mask [4, 33]).
    lang_feat = wrapper.language_features.permute(1, 0, 2).contiguous()
    lang_valid = (~wrapper.language_mask).float()
    prompt_valid = torch.cat([lang_valid, torch.ones((4, 1), device=lang_valid.device)], dim=1)
    pool_w = (prompt_valid / prompt_valid.sum(dim=1, keepdim=True).clamp_min(1.0))[:, None, :]
    tensors["lang_feat"] = np_f32(lang_feat)
    tensors["prompt_valid_mask"] = np_f32(prompt_valid)
    tensors["prompt_pool_weights"] = np_f32(pool_w)

    # Vision trunk
    vb = m.backbone.vision_backbone
    tr = vb.trunk
    with torch.no_grad():
        abs_pos = vitdet_mod.get_abs_pos(
            tr.pos_embed, tr.pretrain_use_cls_token, (72, 72), False, tiling=tr.tile_abs_pos
        )
        pos_72 = vb.position_encoding(torch.zeros((1, 256, 72, 72), device="cuda")).flatten(2).transpose(1, 2)
    tensors["trunk.abs_pos"] = np_f32(abs_pos)
    tensors["fpn.pos_72"] = np_f32(pos_72)

    def interleave_rope(t: torch.Tensor) -> np.ndarray:
        return np_f32(torch.repeat_interleave(t.detach().float(), 2, dim=-1)[None, None])

    tensors["trunk.rope_win_cos"] = interleave_rope(tr.blocks[0].attn.freqs_cis_real)
    tensors["trunk.rope_win_sin"] = interleave_rope(tr.blocks[0].attn.freqs_cis_imag)
    tensors["trunk.rope_glb_cos"] = interleave_rope(tr.blocks[7].attn.freqs_cis_real)
    tensors["trunk.rope_glb_sin"] = interleave_rope(tr.blocks[7].attn.freqs_cis_imag)

    assert tr.patch_embed.proj.bias is None
    tensors["trunk.patch.w"] = np_f16(tr.patch_embed.proj.weight)
    tensors["trunk.ln_pre.w"] = np_f32(tr.ln_pre.weight)
    tensors["trunk.ln_pre.b"] = np_f32(tr.ln_pre.bias)
    for i, blk in enumerate(tr.blocks):
        bp = f"trunk.b.{i}"
        tensors[f"{bp}.norm1.w"] = np_f32(blk.norm1.weight)
        tensors[f"{bp}.norm1.b"] = np_f32(blk.norm1.bias)
        tensors[f"{bp}.qkv.w"] = np_f16(blk.attn.qkv.weight)
        tensors[f"{bp}.qkv.b"] = np_f32(blk.attn.qkv.bias)
        tensors[f"{bp}.proj.w"] = np_f16(blk.attn.proj.weight)
        tensors[f"{bp}.proj.b"] = np_f32(blk.attn.proj.bias)
        tensors[f"{bp}.norm2.w"] = np_f32(blk.norm2.weight)
        tensors[f"{bp}.norm2.b"] = np_f32(blk.norm2.bias)
        tensors[f"{bp}.fc1.w"] = np_f16(blk.mlp.fc1.weight)
        tensors[f"{bp}.fc1.b"] = np_f32(blk.mlp.fc1.bias)
        tensors[f"{bp}.fc2.w"] = np_f16(blk.mlp.fc2.weight)
        tensors[f"{bp}.fc2.b"] = np_f32(blk.mlp.fc2.bias)

    # FPN neck (convs 0, 1, 2; convs 3 is scalped and unused).
    c0, c1, c2 = vb.convs[0], vb.convs[1], vb.convs[2]
    tensors["fpn.0.dconv0.w"] = np_f16(c0.dconv_2x2_0.weight)
    tensors["fpn.0.dconv0.b"] = np_f32(c0.dconv_2x2_0.bias)
    tensors["fpn.0.dconv1.w"] = np_f16(c0.dconv_2x2_1.weight)
    tensors["fpn.0.dconv1.b"] = np_f32(c0.dconv_2x2_1.bias)
    tensors["fpn.0.c1.w"] = np_f16(c0.conv_1x1.weight)
    tensors["fpn.0.c1.b"] = np_f32(c0.conv_1x1.bias)
    tensors["fpn.0.c3.w"] = np_f16(c0.conv_3x3.weight)
    tensors["fpn.0.c3.b"] = np_f32(c0.conv_3x3.bias)

    tensors["fpn.1.dconv.w"] = np_f16(c1.dconv_2x2.weight)
    tensors["fpn.1.dconv.b"] = np_f32(c1.dconv_2x2.bias)
    tensors["fpn.1.c1.w"] = np_f16(c1.conv_1x1.weight)
    tensors["fpn.1.c1.b"] = np_f32(c1.conv_1x1.bias)
    tensors["fpn.1.c3.w"] = np_f16(c1.conv_3x3.weight)
    tensors["fpn.1.c3.b"] = np_f32(c1.conv_3x3.bias)

    tensors["fpn.2.c1.w"] = np_f16(c2.conv_1x1.weight)
    tensors["fpn.2.c1.b"] = np_f32(c2.conv_1x1.bias)
    tensors["fpn.2.c3.w"] = np_f16(c2.conv_3x3.weight)
    tensors["fpn.2.c3.b"] = np_f32(c2.conv_3x3.bias)

    # TextOnlyGeometryEncoder
    ge = m.geometry_encoder.encoder
    tensors["geo.cls_embed"] = np_f32(ge.cls_embed.weight.view(1, 1, -1))
    tensors["geo.final_proj.w"] = np_f32(ge.final_proj.weight)
    tensors["geo.final_proj.b"] = np_f32(ge.final_proj.bias)
    tensors["geo.norm.w"] = np_f32(ge.norm.weight)
    tensors["geo.norm.b"] = np_f32(ge.norm.bias)
    tensors["geo.encode_norm.w"] = np_f32(ge.encode_norm.weight)
    tensors["geo.encode_norm.b"] = np_f32(ge.encode_norm.bias)
    for i, layer in enumerate(ge.encode):
        gp = f"geo.l.{i}"
        tensors[f"{gp}.norm1.w"] = np_f32(layer.norm1.weight)
        tensors[f"{gp}.norm1.b"] = np_f32(layer.norm1.bias)
        export_mha(tensors, f"{gp}.sa", layer.self_attn)
        tensors[f"{gp}.norm2.w"] = np_f32(layer.norm2.weight)
        tensors[f"{gp}.norm2.b"] = np_f32(layer.norm2.bias)
        export_mha(tensors, f"{gp}.ca", layer.cross_attn_image)
        tensors[f"{gp}.norm3.w"] = np_f32(layer.norm3.weight)
        tensors[f"{gp}.norm3.b"] = np_f32(layer.norm3.bias)
        tensors[f"{gp}.fc1.w"] = np_f16(layer.linear1.weight)
        tensors[f"{gp}.fc1.b"] = np_f32(layer.linear1.bias)
        tensors[f"{gp}.fc2.w"] = np_f16(layer.linear2.weight)
        tensors[f"{gp}.fc2.b"] = np_f32(layer.linear2.bias)

    # DETR Transformer Encoder
    for i, layer in enumerate(m.transformer.encoder.layers):
        ep = f"enc.l.{i}"
        tensors[f"{ep}.norm1.w"] = np_f32(layer.norm1.weight)
        tensors[f"{ep}.norm1.b"] = np_f32(layer.norm1.bias)
        export_mha(tensors, f"{ep}.sa", layer.self_attn)
        tensors[f"{ep}.norm2.w"] = np_f32(layer.norm2.weight)
        tensors[f"{ep}.norm2.b"] = np_f32(layer.norm2.bias)
        export_mha(tensors, f"{ep}.ca", layer.cross_attn_image)
        tensors[f"{ep}.norm3.w"] = np_f32(layer.norm3.weight)
        tensors[f"{ep}.norm3.b"] = np_f32(layer.norm3.bias)
        tensors[f"{ep}.fc1.w"] = np_f16(layer.linear1.weight)
        tensors[f"{ep}.fc1.b"] = np_f32(layer.linear1.bias)
        tensors[f"{ep}.fc2.w"] = np_f16(layer.linear2.weight)
        tensors[f"{ep}.fc2.b"] = np_f32(layer.linear2.bias)

    # DETR Transformer Decoder
    td = m.transformer.decoder
    tensors["dec.query_embed"] = np_f32(td.query_embed.weight[None])
    tensors["dec.ref_boxes_init"] = np_f32(td.reference_points.weight.sigmoid()[None])
    tensors["dec.presence_token"] = np_f32(td.presence_token.weight[None])
    tensors["dec.norm.w"] = np_f32(td.norm.weight)
    tensors["dec.norm.b"] = np_f32(td.norm.bias)
    tensors["dec.presence_norm.w"] = np_f32(td.presence_token_out_norm.weight)
    tensors["dec.presence_norm.b"] = np_f32(td.presence_token_out_norm.bias)

    def export_mlp_f32(prefix: str, mlp: nn.Module) -> None:
        for li, lin in enumerate(mlp.layers):
            tensors[f"{prefix}.l{li}.w"] = np_f32(lin.weight)
            tensors[f"{prefix}.l{li}.b"] = np_f32(lin.bias)

    export_mlp_f32("dec.ref_head", td.ref_point_head)
    export_mlp_f32("dec.rpb_x", td.boxRPB_embed_x)
    export_mlp_f32("dec.rpb_y", td.boxRPB_embed_y)
    export_mlp_f32("dec.bbox", td.bbox_embed)
    export_mlp_f32("dec.presence_head", td.presence_token_head)

    for i, layer in enumerate(td.layers):
        dp = f"dec.l.{i}"
        export_mha(tensors, f"{dp}.sa", layer.self_attn)
        tensors[f"{dp}.norm2.w"] = np_f32(layer.norm2.weight)
        tensors[f"{dp}.norm2.b"] = np_f32(layer.norm2.bias)
        export_mha(tensors, f"{dp}.ca_text", layer.ca_text)
        tensors[f"{dp}.catext_norm.w"] = np_f32(layer.catext_norm.weight)
        tensors[f"{dp}.catext_norm.b"] = np_f32(layer.catext_norm.bias)
        export_mha(tensors, f"{dp}.ca_img", layer.cross_attn)
        tensors[f"{dp}.norm1.w"] = np_f32(layer.norm1.weight)
        tensors[f"{dp}.norm1.b"] = np_f32(layer.norm1.bias)
        tensors[f"{dp}.fc1.w"] = np_f16(layer.linear1.weight)
        tensors[f"{dp}.fc1.b"] = np_f32(layer.linear1.bias)
        tensors[f"{dp}.fc2.w"] = np_f16(layer.linear2.weight)
        tensors[f"{dp}.fc2.b"] = np_f32(layer.linear2.bias)
        tensors[f"{dp}.norm3.w"] = np_f32(layer.norm3.weight)
        tensors[f"{dp}.norm3.b"] = np_f32(layer.norm3.bias)

    # DotProductScoring
    sc = m.dot_prod_scoring
    export_mlp_f32("score.prompt_mlp", sc.prompt_mlp)
    tensors["score.prompt_mlp.norm.w"] = np_f32(sc.prompt_mlp.out_norm.weight)
    tensors["score.prompt_mlp.norm.b"] = np_f32(sc.prompt_mlp.out_norm.bias)
    tensors["score.prompt_proj.w"] = np_f32(sc.prompt_proj.weight)
    tensors["score.prompt_proj.b"] = np_f32(sc.prompt_proj.bias)
    tensors["score.hs_proj.w"] = np_f32(sc.hs_proj.weight)
    tensors["score.hs_proj.b"] = np_f32(sc.hs_proj.bias)

    # UniversalSegmentationHead (all F32 for high-precision mask boundaries)
    sh = m.segmentation_head
    tensors["seg.ca_norm.w"] = np_f32(sh.cross_attn_norm.weight)
    tensors["seg.ca_norm.b"] = np_f32(sh.cross_attn_norm.bias)
    export_mha(tensors, "seg.ca", sh.cross_attend_prompt, w_fn=np_f32)
    for idx in range(2):
        tensors[f"seg.pd.c{idx}.w"] = np_f32(sh.pixel_decoder.conv_layers[idx].weight)
        tensors[f"seg.pd.c{idx}.b"] = np_f32(sh.pixel_decoder.conv_layers[idx].bias)
        tensors[f"seg.pd.gn{idx}.w"] = np_f32(sh.pixel_decoder.norms[idx].weight)
        tensors[f"seg.pd.gn{idx}.b"] = np_f32(sh.pixel_decoder.norms[idx].bias)
    tensors["seg.inst.w"] = np_f32(sh.instance_seg_head.weight)
    tensors["seg.inst.b"] = np_f32(sh.instance_seg_head.bias)
    tensors["seg.sem.w"] = np_f32(sh.semantic_seg_head.weight)
    tensors["seg.sem.b"] = np_f32(sh.semantic_seg_head.bias)
    export_mlp_f32("seg.mask_mlp", sh.mask_predictor.mask_embed)

    meta = {
        "arch": "sam3_grounding",
        "input_size": [1008, 1008],
        "mask_size": [288, 288],
        "prompts": ["person", "shadow", "robot", "sky"],
        "top_k": 20,
    }
    write_gsw(out_dir / "weights" / "grounding.gsw", "grounding", meta, tensors)


MODEL_SPECS = {
    "detector": {
        "inputs": ["image"],
        "outputs": ["logits"],
        "shapes": [[1, 3, -1, -1]],
    },
    "descriptor": {
        "inputs": ["image", "keypoints"],
        "outputs": ["descriptors"],
        "shapes": [[1, 3, 784, 784], [1, 3072, 2]],
    },
    "matcher": {
        "inputs": ["ka", "kb", "da", "db", "mask_a", "mask_b"],
        "outputs": ["matches", "confidence"],
        "shapes": [[-1, 3072, 2], [-1, 3072, 2], [-1, 3072, 256], [-1, 3072, 256], [-1, 3072], [-1, 3072]],
    },
    "geometry": {
        "inputs": ["image"],
        "outputs": ["points", "normal", "mask", "metric_scale"],
        "shapes": [[-1, 3, 560, 560]],
    },
    "grounding": {
        "inputs": ["image"],
        "outputs": ["scores", "boxes", "masks", "semantic"],
        "shapes": [[1, 3, 1008, 1008]],
    },
}


def write_manifest(out_dir: Path) -> None:
    weights_dir = out_dir / "weights"
    models = {}
    for name, spec in MODEL_SPECS.items():
        wpath = weights_dir / f"{name}.gsw"
        if not wpath.is_file():
            raise RuntimeError(f"Missing exported weights file for manifest: {wpath}")
        models[name] = {
            "file": f"weights/{name}.gsw",
            "inputs": spec["inputs"],
            "outputs": spec["outputs"],
            "shapes": spec["shapes"],
            "sha256": sha256(wpath),
        }

    manifest = {
        "runtime": "native_cuda_gsw_v1",
        "format": "gsw1",
        "min_compute_capability": [8, 0],
        "detector_profile": {
            "min": [16, 16],
            "opt": [1152, 1536],
            "max": [1536, 1536],
        },
        "descriptor_size": [784, 784],
        "max_features": 3072,
        "descriptor_dimension": 256,
        "matcher_max_batch": 8,
        "geometry_max_batch": 8,
        "geometry_size": 560,
        "geometry_tokens": 1600,
        "geometry_source": {
            "moge_commit": MOGE_COMMIT,
            "model": "Ruicheng/moge-2-vitl-normal",
            "revision": GEOMETRY_REVISION,
        },
        "grounding_size": 1008,
        "grounding_mask_size": 288,
        "grounding_prompts": ["person", "shadow", "robot", "sky"],
        "grounding_top_k": 20,
        "grounding_source": {
            "model": "facebook/sam3",
            "sam3_commit": SAM3_COMMIT,
            "checkpoint_sha256": GROUNDING_SHA256,
        },
        "models": models,
    }
    manifest_path = out_dir / "manifest.json"
    tmp = manifest_path.with_name(manifest_path.name + ".writing")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, manifest_path)
    print(f"Wrote {manifest_path}", flush=True)


def export_grounding_references(out_dir: Path, source: Path, wrapper: Grounding) -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    refs = out_dir / "references"
    refs.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for img_name, ref_name in (("0015_A.jpg", "grounding.gsw"), ("0015_B.jpg", "grounding_B.gsw")):
            x = image_tensor(source / "assets" / img_name, 1008, 1008) * 2.0 - 1.0
            scores, boxes, masks, semantic = wrapper(x)
            write_gsw(
                refs / ref_name,
                f"ref_{Path(ref_name).stem}",
                {"size": 1008, "mask_size": 288},
                {
                    "input0": np_f32(x),
                    "output0": np_f32(scores),
                    "output1": np_f32(boxes),
                    "output2": np_f32(masks),
                    "output3": np_f32(semantic),
                },
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["detector", "descriptor", "matcher", "geometry", "grounding"],
        choices=["detector", "descriptor", "matcher", "geometry", "grounding"],
    )
    parser.add_argument("--sam3", type=str, default=None)
    parser.add_argument("--export-refs", action="store_true")
    parser.add_argument("--write-manifest", action="store_true")
    parser.add_argument("--manifest-only", action="store_true")
    args = parser.parse_args()

    if args.manifest_only:
        write_manifest(args.out)
        return

    source = loma_source()
    loma_needed = any(m in ("detector", "descriptor", "matcher") for m in args.models)
    if loma_needed:
        loma_model = load_loma_fp32(source)
        if "detector" in args.models:
            export_detector(args.out, loma_model)
        if "descriptor" in args.models:
            export_descriptor(args.out, loma_model)
        if "matcher" in args.models:
            export_matcher(args.out, loma_model)
        if args.export_refs:
            export_loma_references(args.out, source, loma_model)
        del loma_model

    if "geometry" in args.models:
        geom_wrapper = load_geometry_fp32()
        export_geometry(args.out, geom_wrapper)
        if args.export_refs:
            export_geometry_references(args.out, source, geom_wrapper)
        del geom_wrapper

    if "grounding" in args.models:
        gnd_wrapper, vitdet_mod = load_grounding_fp32(args.sam3)
        export_grounding(args.out, gnd_wrapper, vitdet_mod)
        if args.export_refs:
            export_grounding_references(args.out, source, gnd_wrapper)
        del gnd_wrapper

    if args.write_manifest:
        write_manifest(args.out)


if __name__ == "__main__":
    main()
