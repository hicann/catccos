"""CATCCOS communication operations, compilation and SHMEM runtime."""

from . import amo, collective, direct, distributed, mem, params, rma
from ._version import __version__
from .compiler import compile

_DEVICE_EXPORTS = {
    name: getattr(module, name) for module in (amo, collective, direct, mem, rma) for name in module.__all__
}
globals().update(_DEVICE_EXPORTS)

__all__ = [  # noqa: PLE0604 - exports include device module APIs
    *_DEVICE_EXPORTS,
    "__version__",
    "amo",
    "collective",
    "compile",
    "direct",
    "distributed",
    "mem",
    "params",
    "rma",
]
