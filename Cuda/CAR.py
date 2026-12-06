from pathlib import Path
import subprocess


def CAR(name: str, arch: str = "sm_75", opt: str = "-O3", args=()):
  """Compile <name>.cu with nvcc and run the resulting binary."""
  src = Path(name if name.endswith(".cu") else f"{name}.cu")
  exe = src.with_suffix("")  # e.g. x.cu -> x

  if not src.exists():
    raise FileNotFoundError(f"Source file not found: {src}")

  compile_cmd = ["nvcc", opt, f"-arch={arch}", str(src), "-o", str(exe)]
  comp = subprocess.run(compile_cmd, text=True, capture_output=True)
  if comp.returncode != 0:
    print(comp.stderr)
    raise RuntimeError(f"nvcc compilation failed for {src}")
  if comp.stderr:
    print(comp.stderr)  # show compiler warnings if any

  run_cmd = [f"./{exe}", *map(str, args)]
  res = subprocess.run(run_cmd, text=True, capture_output=True)
  if res.stdout:
    print(res.stdout, end="")
  if res.stderr:
    print(res.stderr, end="")
  if res.returncode != 0:
    raise RuntimeError(f"Execution failed with exit code {res.returncode}")
