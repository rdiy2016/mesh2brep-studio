"""Build the optional Stage 1 extension with Clang and Cython 3.

Run this script using the target Python interpreter. NumPy and SciPy must
already be installed there. Build in a temporary directory and install next
to geometry.py by default, or pass --output-dir to stage the binary elsewhere.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile

import numpy as np
from Cython.Compiler.Main import compile as cython_compile


def main():
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=directory)
    parser.add_argument("--cc", default="clang")
    options = parser.parse_args()
    options.output_dir.mkdir(parents=True, exist_ok=True)
    target = options.output_dir / ("_fit_kernels" + sysconfig.get_config_var("EXT_SUFFIX"))
    with tempfile.TemporaryDirectory() as work:
        source = Path(work) / "kernels.c"
        result = cython_compile(str(directory / "_fit_kernels.pyx"),
                                output_file=str(source), language_level=3)
        if result.num_errors:
            raise SystemExit("Cython compilation failed")
        include = sysconfig.get_path("include")
        flags = ["-shared", "-O3", "-ffp-contract=off", "-fno-math-errno", "-DNDEBUG",
                 "-I" + include, "-I" + np.get_include(),
                 "-ffile-prefix-map=" + include + "=python",
                 "-ffile-prefix-map=" + np.get_include() + "=numpy",
                 "-ffile-prefix-map=" + work + "=build"]
        link = []
        if sys.platform == "win32":
            flags += ["-DMS_WIN64", "-s"]
            lib = "python%d%d.lib" % sys.version_info[:2]
            link.append(str(Path(sys.base_prefix, "libs", lib)))
        elif sys.platform == "darwin":
            flags += ["-fPIC", "-undefined", "dynamic_lookup"]
        else:
            flags += ["-fPIC", "-s"]
        subprocess.run([options.cc, *flags, str(source), *link, "-o", str(target)], check=True)


if __name__ == "__main__":
    main()
