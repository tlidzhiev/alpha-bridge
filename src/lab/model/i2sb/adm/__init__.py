"""
ADM UNet (Dhariwal & Nichol, 2021) vendored from openai/guided-diffusion (MIT License).

I2SB fine-tunes this network; its official repo carries an identical copy. The upstream package
cannot be installed with pip (its setup.py declares `py_modules` for a package directory), so the
three files the network needs are kept here. The code is excluded from ruff and ty.
"""

from .unet import UNetModel

__all__ = ['UNetModel']
