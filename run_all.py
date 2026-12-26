"""Run all experiments in order (A -> B -> C -> D) and regenerate figures."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = ["exp_a.py", "exp_b.py", "exp_c.py", "exp_d.py", "plots.py"]


def main():
    for name in SCRIPTS:
        path = os.path.join(HERE, "src", name)
        print(f"\n=== {name} ===", flush=True)
        subprocess.run([sys.executable, path], check=True)


if __name__ == "__main__":
    main()
