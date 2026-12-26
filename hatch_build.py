"""Compiles nonstop.c when dotori is packed or installed from its source. Without a compiler all but
that part of turbo mode works."""

import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

FOR = "14.0"  # the oldest macOS that MLX runs on


class Hook(BuildHookInterface):
    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        if (sys.platform, platform.machine()) != ("darwin", "arm64"):
            return
        source = Path(self.root, "src/dotori/nonstop.c")
        library = source.with_suffix(".dylib")
        flags = ["-std=c17", "-O2", "-arch", "arm64", f"-mmacosx-version-min={FOR}", "-dynamiclib"]
        try:
            subprocess.run(["clang", *flags, str(source), "-o", str(library)], check=True)
        except (OSError, subprocess.CalledProcessError) as error:
            self.app.display_warning(f"turbo mode will do without nonstop.c: {error}")
            return
        build_data["tag"] = f"py3-none-macosx_{FOR.replace('.', '_')}_arm64"
        build_data["pure_python"] = False
