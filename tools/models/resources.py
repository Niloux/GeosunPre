"""Fixed source resources; reuse cached verified weights when present."""
import hashlib
from pathlib import Path
import shutil
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / '.cache' / 'model-prepare'
LOMA_COMMIT = '8fb59c458f2a2ef44314f462467b229c27786bf0'
SPIRULA_VISION_RELEASE = 'v2026.12.15'
GEOMETRY_WEIGHT_FILE = 'geometry-base.sswp'
GEOMETRY_SHA256 = 'a31e9b75d768f1090abd5570541ca3a6339dde5b7a6e9ba75f4b01a120054dd8'
GROUNDING_WEIGHT_FILE = 'masks-small.sswp'
GROUNDING_SHA256 = '3f1e9b65abfbe493df284b7079071b42ca46851c9228e402eda47d84f874ccb1'
TORCH_RESOURCES = {
    'dad.pth': ('https://github.com/Parskatt/dad/releases/download/v0.1.0/dad.pth',
                '7d827844649faf5213ba97e7adb43e16b936dd3d11ab2d0fc0d602c67fae781f'),
    'loma_B.pt': ('https://github.com/davnords/storage/releases/download/loma/loma_B.pt',
                  '3a38824391e22b33bb3e10377c7736243fd8a2fbf1561446e7e133e497c35758'),
    'dinov2_vitl14_pretrain.pth': (
        'https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth',
        'd5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428'),
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def resource(relative, url, expected):
    cached = CACHE / 'source' / relative
    if cached.is_file():
        if sha256(cached) != expected:
            raise RuntimeError(f'Source checksum differs: {cached}')
        print(f'Reuse source: {cached.name}', flush=True)
        return cached
    cached.parent.mkdir(parents=True, exist_ok=True)
    temporary = cached.with_name(cached.name + '.pending')
    print(f'Download source: {cached.name}', flush=True)
    request = urllib.request.Request(url, headers={'User-Agent': 'GeosunPre-model-prepare'})
    with urllib.request.urlopen(request, timeout=120) as source, temporary.open('wb') as output:
        shutil.copyfileobj(source, output, 8 * 1024 * 1024)
    if sha256(temporary) != expected:
        raise RuntimeError(f'Download checksum differs: {temporary}')
    temporary.replace(cached)
    return cached


def loma_source():
    archive = resource(Path('LoMa-source.zip'),
                       f'https://codeload.github.com/davnords/LoMa/zip/{LOMA_COMMIT}',
                       '5f0a95982a0fb5eb1cc27259c02ea8dfa54886b86286a1ee8171bc93612a87fe')
    destination = CACHE / 'source' / f'LoMa-{LOMA_COMMIT}'
    ready = destination / '.source-ready'
    if not ready.is_file():
        with zipfile.ZipFile(archive) as source:
            source.extractall(destination.parent)
        ready.write_text(LOMA_COMMIT, encoding='ascii')
    return destination


def geometry_weights():
    return resource(
        Path('spirula') / SPIRULA_VISION_RELEASE / GEOMETRY_WEIGHT_FILE,
        f'https://github.com/harry7557558/spirula-vision-models/releases/download/{SPIRULA_VISION_RELEASE}/{GEOMETRY_WEIGHT_FILE}',
        GEOMETRY_SHA256,
    )


def grounding_weights():
    return resource(
        Path('spirula') / SPIRULA_VISION_RELEASE / GROUNDING_WEIGHT_FILE,
        f'https://github.com/harry7557558/spirula-vision-models/releases/download/{SPIRULA_VISION_RELEASE}/{GROUNDING_WEIGHT_FILE}',
        GROUNDING_SHA256,
    )


def torch_weights():
    return {name: resource(Path('torch/hub/checkpoints') / name, url, digest)
            for name, (url, digest) in TORCH_RESOURCES.items()}
