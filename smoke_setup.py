import subprocess
import sys


MODULES = [
    "numpy",
    "PIL",
    "torch",
    "torchvision",
    "ultralytics",
]


def _check_module(module_name: str) -> tuple[bool, str]:
    result = subprocess.run(
        [sys.executable, "-c", f"import {module_name}"],
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        return True, ""
    message = (result.stderr or result.stdout or f"process exited with code {result.returncode}").strip()
    return False, message


def main():
    failures = []
    for module_name in MODULES:
        ok, message = _check_module(module_name)
        if ok:
            print(f"[ok] {module_name}")
        else:
            failures.append((module_name, message))
            print(f"[missing] {module_name}: {message}")

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

