"""Root pytest configuration.

Preloads PyTorch before PyQt5 to prevent Windows DLL initialization order conflicts
(WinError 1114 in c10.dll).
"""

try:
    import torch  # noqa: F401
except ImportError:
    pass
