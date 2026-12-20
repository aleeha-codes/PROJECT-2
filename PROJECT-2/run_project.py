"""One command: python run_project.py. Uses existing installed dependencies; does not install packages."""
import argparse
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import time
import urllib.request

BASE = Path(__file__).resolve().parent
API_PORT = 5003
WEB_PORT = 5002
URL = f"http://127.0.0.1:{API_PORT}/products"


def python_with_dependencies():
    # Reuse the Python environment selected by the user.
    return sys.executable


def local_config():
    # Local demo key only; never ship the original user's .env.
    path = BASE / ".env"
    key = ""
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("ECOMMERCE_API_KEY="):
                key = line.split("=", 1)[1].strip()
    key = key or secrets.token_hex(24)
    path.write_text(f"ECOMMERCE_API_URL={URL}\nECOMMERCE_API_KEY={key}\n", encoding="utf-8")
    return {**os.environ, "ECOMMERCE_API_URL": URL, "ECOMMERCE_API_KEY": key,
            "PRODUCT_API_PORT": str(API_PORT), "MPLBACKEND": "Agg"}


def check_port(port):
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            raise RuntimeError(f"Port {port} is busy. Stop the old server and run again.") from None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline-only", action="store_true", help="Run ETL then exit")
    parser.add_argument("--train", action="store_true", help="Train the ML model (Project 2 only)")
    args = parser.parse_args()
    if args.train and not (BASE / "ml_pipeline.py").exists():
        parser.error("--train is only available in Project 2")
    if args.train and args.pipeline_only:
        parser.error("Choose --train or --pipeline-only, not both")
    if sys.version_info < (3, 11):
        raise RuntimeError("Python 3.11 or newer is required.")
    py = python_with_dependencies()
    env = local_config()
    check_port(API_PORT)
    if not (args.train or args.pipeline_only):
        check_port(WEB_PORT)
    api = child = None
    try:
        api = subprocess.Popen([py, "product_api.py"], cwd=BASE, env=env)
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if api.poll() is not None:
                raise RuntimeError("Local API stopped. Check the terminal error above.")
            try:
                req = urllib.request.Request(URL + "?limit=1", headers={"X-API-Key": env["ECOMMERCE_API_KEY"]})
                with urllib.request.urlopen(req, timeout=1) as response:
                    if response.status == 200:
                        break
            except OSError:
                time.sleep(0.3)
        else:
            raise RuntimeError("Local API did not become ready.")
        if args.train:
            command = [py, "ml_pipeline.py"]
        elif args.pipeline_only:
            command = [py, "ecommerce_pipeline.py"]
        else:
            print(f"\nOpen dashboard: http://127.0.0.1:{WEB_PORT}/", flush=True)
            if (BASE / "ml_pipeline.py").exists():
                print(f"Price Predictor: http://127.0.0.1:{WEB_PORT}/ml", flush=True)
            command = [py, "-m", "flask", "--app", "app", "run", "--host", "127.0.0.1", "--port", str(WEB_PORT), "--no-reload"]
        child = subprocess.Popen(command, cwd=BASE, env=env)
        return child.wait()
    except KeyboardInterrupt:
        return 0
    finally:
        for process in (child, api):
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"Startup failed: {exc}", file=sys.stderr)
        sys.exit(1)
