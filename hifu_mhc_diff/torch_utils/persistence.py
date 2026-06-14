"""Minimal persistence compatibility layer for HIFU-mHC-Diff modules.

The original EDM codebase decorates network classes with
``@persistence.persistent_class`` for pickle-based source tracking. This
release stores model weights as plain PyTorch ``state_dict`` checkpoints, so a
no-op decorator is sufficient and avoids carrying unrelated EDM utilities.
"""


def persistent_class(cls):
    return cls


def is_persistent(_obj):
    return False
