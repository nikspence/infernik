"""Run llama-server only while its owning Infernik process keeps stdin open."""
import os
from pathlib import Path
import subprocess
import sys
from threading import Event, Thread


def main():
    log = Path(sys.argv[1])
    with log.open("ab") as output:
        native = subprocess.Popen(sys.argv[2:], stdout=output, stderr=output,
                                  stdin=subprocess.DEVNULL, cwd=log.parent)
        try:
            print(native.pid, flush=True)
            detached = Event()

            def wait_owner():
                # Unbuffered read keeps Python shutdown from waiting on a
                # buffered stdin lock when the native process exits first.
                try:
                    os.read(sys.stdin.fileno(), 1)
                finally:
                    detached.set()

            Thread(target=wait_owner, daemon=True).start()
            while native.poll() is None and not detached.wait(.2):
                pass
        finally:
            if native.poll() is None:
                native.terminate()
                try:
                    native.wait(5)
                except subprocess.TimeoutExpired:
                    native.kill()
                    native.wait()


if __name__ == "__main__":
    main()
