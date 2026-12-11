"""Download a pretrained I2SB checkpoint and convert it to safetensors.

I2SB (Liu et al., "I2SB: Image-to-Image Schrödinger Bridge", ICML 2023) releases checkpoints for
ImageNet 256x256 restoration tasks only. For the watermark dataset the inpainting ones are used
zero-shot with the GT mask (see `lab.model.i2sb.I2SB`).

The network is the ADM UNet of openai/guided-diffusion, vendored in `lab.model.i2sb.adm`, so the
I2SB code itself is not needed. This script:
1. Downloads the checkpoint folder from Google Drive with gdown, the same folders as the
   official `scripts/download_checkpoint.sh` (NVlabs/I2SB at SOURCE_COMMIT). It holds
   `latest.pt` (network, EMA, optimizer; several GB) and `options.pkl` (training options).
2. Reads `options.pkl` with an allowlist unpickler (no arbitrary code is executed) and checks
   the options the sampler needs.
3. Takes the EMA weights (used for sampling by the official code), names them after the
   network state_dict, and saves them to `<output-dir>/model.safetensors` with a `config.yaml`
   of the bridge options and the `UNetModel` arguments.

Output layout (default: <project>/checkpoints/i2sb/<name>):

    checkpoints/i2sb/inpaint-freeform2030/
        model.safetensors   # EMA weights of the ADM UNet (~2.2 GB)
        config.yaml         # corrupt, interval, beta_max, t0, T, ot_ode, cond_x1, unet_kwargs

License: the I2SB code is under the NVIDIA Source Code License (non-commercial), the
checkpoints under CC BY-NC-SA 4.0.

Usage:
    uv run scripts/download_i2sb.py
    uv run scripts/download_i2sb.py --name inpaint-freeform1020
    uv run scripts/download_i2sb.py --from-local /path/to/inpaint-freeform2030
    uv run scripts/download_i2sb.py --overwrite
"""

import argparse
import copyreg
import pathlib
import pickle
import tempfile
from pathlib import Path
from typing import Any, ClassVar

import torch
import yaml
from safetensors.torch import save_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# NVlabs/I2SB commit the Drive folders below are taken from (scripts/download_checkpoint.sh)
SOURCE_COMMIT = '1ffdfaaf05495ef883ece2c1fe991b3049f814cc'

# Google Drive folders of the official checkpoints
DRIVE_FOLDERS = {
    'inpaint-center': '1ounBKyUezkZmjC7d3tzbBwfEBe0Y7bkM',
    'inpaint-freeform1020': '1WGYzrxO-t4Q6XadgwWdUuh6Ue966LYKw',
    'inpaint-freeform2030': '18Q1ZtUcl3z63v0VOSR5hVH3T5fGNgf3I',
    'blur-gauss': '1vatmaOiEgO_Z9JQiFhHdcjiSNgnS9lBY',
    'blur-uni': '1_U9IhgH7CxNp0_8o9F3D86sihflPGKDZ',
    'sr4x-pool': '1VIA8haw3Oy0OqL-CeEM2Rekk92tL0gD0',
    'sr4x-bicubic': '1QfpggccSV9llWMBrklZ6OPdlGR7qRd6F',
    'jpeg-5': '17bPMUX5yBcL8YTN8nbfJT6WHXU6CNLd7',
    'jpeg-10': '13on7v54W8ncQ4RlSl3PIZn0NalfiGaJd',
}

# Arguments of `UNetModel` for the ADM 256x256 unconditional UNet that I2SB fine-tunes: what
# i2sb/ckpt_util.py passes to `create_model` (learn_sigma=False, attention at 32,16,8 px).
UNET_KWARGS: dict[str, Any] = {
    'image_size': 256,
    'in_channels': 3,
    'model_channels': 256,
    'out_channels': 3,
    'num_res_blocks': 2,
    'attention_resolutions': [8, 16, 32],  # downsampling rates: 256 // (32, 16, 8)
    'dropout': 0.0,
    'channel_mult': [1, 1, 2, 2, 4, 4],
    'num_heads': 4,
    'num_head_channels': 64,
    'num_heads_upsample': -1,
    'use_scale_shift_norm': True,
    'resblock_updown': True,
    'use_new_attention_order': False,
}

REQUIRED_OPTIONS = ('corrupt', 'interval', 'beta_max', 't0', 'T', 'ot_ode', 'cond_x1')
NET_PREFIX = 'diffusion_model.'


# --------------------------------------------------------------------------- #
# options.pkl: allowlist unpickler
# --------------------------------------------------------------------------- #


class _Ignored:
    """Inert placeholder for pickled objects the sampler does not need (devices, loggers...)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __setstate__(self, state: Any) -> None:
        self.__dict__['state'] = state


class _OptionsUnpickler(pickle.Unpickler):
    """Rebuilds the argparse.Namespace of the options; everything unknown becomes `_Ignored`."""

    _ALLOWED: ClassVar[dict[tuple[str, str], Any]] = {
        ('argparse', 'Namespace'): argparse.Namespace,
        ('copyreg', '_reconstructor'): copyreg._reconstructor,  # ty:ignore[missing-attribute]
        ('builtins', 'object'): object,
        ('builtins', 'dict'): dict,
        ('builtins', 'list'): list,
        ('builtins', 'tuple'): tuple,
        ('builtins', 'set'): set,
        ('pathlib', 'PosixPath'): pathlib.PurePosixPath,
        ('pathlib', 'WindowsPath'): pathlib.PureWindowsPath,
        ('pathlib', 'Path'): pathlib.PurePath,
    }

    def find_class(self, module: str, name: str) -> Any:
        return self._ALLOWED.get((module, name), _Ignored)


def load_options(path: Path) -> dict[str, Any]:
    with path.open('rb') as f:
        opt = _OptionsUnpickler(f).load()
    opt = vars(opt) if isinstance(opt, argparse.Namespace) else opt
    if not isinstance(opt, dict):
        raise TypeError(f'Unexpected options in {path}: {type(opt)}')
    missing = [k for k in REQUIRED_OPTIONS if k not in opt]
    if missing:
        raise RuntimeError(f'{path} has no options {missing}')
    return {
        'corrupt': str(opt['corrupt']),
        'interval': int(opt['interval']),
        'beta_max': float(opt['beta_max']),
        't0': float(opt['t0']),
        'T': float(opt['T']),
        'ot_ode': bool(opt['ot_ode']),
        'cond_x1': bool(opt['cond_x1']),
    }


# --------------------------------------------------------------------------- #
# Steps
# --------------------------------------------------------------------------- #


def download_checkpoint(name: str, dst: Path) -> Path:
    """Download the Drive folder of the checkpoint; returns the directory with latest.pt."""
    import gdown

    gdown.download_folder(id=DRIVE_FOLDERS[name], output=str(dst), quiet=False)
    return find_checkpoint_dir(dst)


def find_checkpoint_dir(root: Path) -> Path:
    found = sorted(
        p.parent for p in root.rglob('latest.pt') if (p.parent / 'options.pkl').is_file()
    )
    if not found:
        raise RuntimeError(f'No latest.pt with options.pkl next to it under {root}')
    return found[0]


def extract_ema_state_dict(ckpt: dict[str, Any]) -> dict[str, torch.Tensor]:
    """
    EMA weights named after the network state_dict, without the 'diffusion_model.' prefix.

    torch_ema keeps `shadow_params` in the order of `net.parameters()`; the ADM UNet has no
    buffers, so that is also the order of `net.state_dict()`. Shapes are checked pairwise.
    """
    net: dict[str, torch.Tensor] = ckpt['net']
    shadow: list[torch.Tensor] = ckpt['ema']['shadow_params']
    if len(net) != len(shadow):
        raise RuntimeError(f'net has {len(net)} tensors, EMA has {len(shadow)} shadow params')

    state_dict = {}
    for (key, value), ema_value in zip(net.items(), shadow, strict=True):
        if value.shape != ema_value.shape:
            raise RuntimeError(f'Shape mismatch for {key}: {value.shape} vs {ema_value.shape}')
        if not key.startswith(NET_PREFIX):
            raise RuntimeError(f'Unexpected key in the network state_dict: {key}')
        state_dict[key.removeprefix(NET_PREFIX)] = ema_value.detach().float().contiguous()
    return state_dict


def convert(ckpt_dir: Path, out_dir: Path) -> None:
    options = load_options(ckpt_dir / 'options.pkl')
    print(f'Options: {options}')
    if 'inpaint' not in options['corrupt']:
        print(f'Warning: {options["corrupt"]} is not an inpainting checkpoint')

    print(f'Loading {ckpt_dir / "latest.pt"}...')
    ckpt = torch.load(ckpt_dir / 'latest.pt', map_location='cpu', weights_only=True)
    state_dict = extract_ema_state_dict(ckpt)
    n_params = sum(t.numel() for t in state_dict.values())
    print(f'EMA weights: {len(state_dict)} tensors, {n_params / 1e6:.1f}M params')

    unet_kwargs = dict(UNET_KWARGS)
    if options['cond_x1']:
        unet_kwargs['in_channels'] = 6  # the degraded image is concatenated to the input
    if state_dict['input_blocks.0.0.weight'].shape[1] != unet_kwargs['in_channels']:
        raise RuntimeError('Input channels of the weights do not match cond_x1')

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(state_dict, str(out_dir / 'model.safetensors'), metadata={'format': 'pt'})
    config = {**options, 'unet_kwargs': unet_kwargs, 'source_commit': SOURCE_COMMIT}
    with (out_dir / 'config.yaml').open('w') as f:
        yaml.safe_dump(config, f, sort_keys=False)
    print(f'Saved {out_dir / "model.safetensors"} and config.yaml')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--name', default='inpaint-freeform2030', choices=sorted(DRIVE_FOLDERS))
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument(
        '--from-local',
        type=Path,
        default=None,
        help='Convert an already downloaded checkpoint folder (with latest.pt and options.pkl).',
    )
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.output_dir or PROJECT_ROOT / 'checkpoints' / 'i2sb' / args.name

    if (out_dir / 'model.safetensors').exists() and not args.overwrite:
        print(f'Checkpoint already exists at {out_dir}. Pass --overwrite to re-create it.')
        return

    if args.from_local is not None:
        convert(find_checkpoint_dir(args.from_local), out_dir)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='i2sb_', dir=out_dir) as tmp:
        convert(download_checkpoint(args.name, Path(tmp)), out_dir)


if __name__ == '__main__':
    main()
