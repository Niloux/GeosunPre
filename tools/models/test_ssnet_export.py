"""Unit and contract tests for Spirula SSWP/Ssnet ONNX export wrappers."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
TOOLS_MODELS = Path(__file__).resolve().parent
SPIKE_DIR = ROOT / 'work' / 'spirula-models-eval'
sys.path.insert(0, str(TOOLS_MODELS))
if SPIKE_DIR.is_dir():
    sys.path.insert(1, str(SPIKE_DIR))

from ssnet import SsnetModel  # noqa: E402
from networks import Geometry, Grounding  # noqa: E402
import prepare  # noqa: E402


def _find_weight(filename: str) -> Path:
    candidates = [
        ROOT / '.cache' / 'model-prepare' / 'source' / 'spirula' / 'v2026.12.15' / filename,
        SPIKE_DIR / 'weights' / filename,
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f'Missing test weight {filename} in {candidates}')


class TestSsnetExport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)

    def test_geometry_wrapper_parity_and_residual_normal(self):
        import ssnet_torch as ref_mod

        weight = _find_weight('geometry-base.sswp')
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        rng = np.random.default_rng(1234)
        rgb_u8 = rng.integers(0, 256, size=(1008, 1008, 3), dtype=np.uint8)
        image = torch.from_numpy(rgb_u8).to(device=device, dtype=torch.float32).permute(2, 0, 1)[None] / 255.0

        with torch.inference_mode():
            ref_model = ref_mod.SsnetModel(str(weight)).eval().to(device)
            vit_in, det_in, hw = ref_mod.prepare_inputs(rgb_u8, device, max_side=1008)
            ref_raw, ref_scale = ref_model(vit_in, det_in)
            ref_dec = ref_mod.decode_geometry(ref_model, ref_raw, ref_scale, hw)
            del ref_model

            model = SsnetModel(weight, input_size=1008).eval().to(device)
            wrapper = Geometry(model).eval().to(device)
            normal, logd, sky, see_through, valid, log_scale = wrapper(image)

        self.assertEqual(tuple(normal.shape), (1, 1008, 1008, 3))
        self.assertEqual(tuple(logd.shape), (1, 1008, 1008))
        self.assertEqual(tuple(sky.shape), (1, 1008, 1008))
        self.assertEqual(tuple(see_through.shape), (1, 1008, 1008))
        self.assertEqual(tuple(valid.shape), (1, 1008, 1008))
        self.assertEqual(tuple(log_scale.shape), (1,))

        # Verify residual (nx, ny, nz - 1.0) normalization matches reference decoder exactly.
        norm_len = normal.norm(dim=-1)
        self.assertLess(float((norm_len - 1.0).abs().max()), 1e-5)
        self.assertLess(float(normal[..., 2].mean()), 0.0, 'Camera-facing normals must have negative mean nz')
        self.assertLess(float(np.abs(normal[0].cpu().numpy() - ref_dec['normals']).max()), 1e-4)
        self.assertLess(float(np.abs(sky[0].cpu().numpy() - ref_dec['p_sky']).max()), 1e-4)
        self.assertLess(float(np.abs(see_through[0].cpu().numpy() - ref_dec['p_see_through']).max()), 1e-4)
        self.assertLess(float(np.abs(valid[0].cpu().numpy() - ref_dec['p_valid']).max()), 1e-4)
        self.assertAlmostEqual(float(log_scale.item()), ref_dec['log_scale'], places=4)
        for prob in (sky, see_through, valid):
            self.assertGreaterEqual(float(prob.min()), 0.0)
            self.assertLessEqual(float(prob.max()), 1.0)

    def test_grounding_wrapper_parity_and_classes(self):
        import ssnet_torch as ref_mod

        weight = _find_weight('masks-small.sswp')
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        rng = np.random.default_rng(5678)
        rgb_u8 = rng.integers(0, 256, size=(1008, 1008, 3), dtype=np.uint8)
        image = torch.from_numpy(rgb_u8).to(device=device, dtype=torch.float32).permute(2, 0, 1)[None] / 255.0

        with torch.inference_mode():
            ref_model = ref_mod.SsnetModel(str(weight)).eval().to(device)
            vit_in, det_in, hw = ref_mod.prepare_inputs(rgb_u8, device, max_side=1008)
            ref_raw, _ = ref_model(vit_in, det_in)
            ref_probs = ref_mod.decode_masks(ref_model, ref_raw, hw)
            del ref_model

            model = SsnetModel(weight, input_size=1008).eval().to(device)
            wrapper = Grounding(model).eval().to(device)
            probs = wrapper(image)

        expected_classes = ['person', 'vehicle', 'animal', 'sky', 'water', 'glass', 'mirror', 'screen', 'valid']
        self.assertEqual(prepare.GROUNDING_CLASSES, expected_classes)
        self.assertEqual(tuple(probs.shape), (1, 9, 1008, 1008))
        self.assertGreaterEqual(float(probs.min()), 0.0)
        self.assertLessEqual(float(probs.max()), 1.0)
        probs_np = probs[0].cpu().numpy()
        for idx, name in enumerate(expected_classes):
            self.assertLess(float(np.abs(probs_np[idx] - ref_probs[name]).max()), 1e-4)

    def test_legacy_onnx_contract_rejected(self):
        shapes = prepare.expected_shapes()
        legacy_geo = ROOT / 'models' / 'onnx' / 'geometry.onnx'
        legacy_grd = ROOT / 'models' / 'onnx' / 'grounding.onnx'
        if legacy_geo.is_file():
            with self.assertRaises(RuntimeError):
                prepare.check_onnx(legacy_geo, 'geometry', shapes['geometry'])
        if legacy_grd.is_file():
            with self.assertRaises(RuntimeError):
                prepare.check_onnx(legacy_grd, 'grounding', shapes['grounding'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
