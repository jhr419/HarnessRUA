"""Read the current namespace first without mutating the parent environment."""
import os


def setting(name, default=None):
    return os.getenv("HARNESS_RUA_" + name, os.getenv("RUA_" + name, default))
