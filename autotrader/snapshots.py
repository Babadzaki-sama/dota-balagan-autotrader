"""Local PNGs for testing. Never capture the desktop or send game input here."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from PIL import Image

from .vision import ROOT


class SweepSnapshots:
    def __init__(self, report):
        self.report = report
        self.folder = ROOT / ".dev" / "augment_log" / datetime.now().strftime("f5-f6_%Y%m%d-%H%M%S-%f")
        self.writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sweep-png")
        self.count = 0
        self.failed = False

    def enqueue(self, frame):
        # pixels() returns an immutable RGB array backed by its own image bytes.
        if self.failed:
            return
        self.count += 1
        name = f"{self.count:04d}_" + datetime.now().strftime("%H%M%S_%f.png")
        self.writer.submit(self.write, frame, self.folder / name)

    def write(self, frame, path):
        if self.failed:
            return
        tmp = path.with_suffix(".tmp")
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            Image.fromarray(frame).save(tmp, "PNG", compress_level=2)
            tmp.replace(path)
            self.report("log", f"Снимок лавки • {path.relative_to(ROOT)}")
        except (OSError, ValueError, TypeError) as exc:
            self.failed = True
            self.report("log", f"Запись снимков отключена до перезапуска F5 • {exc}")
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass

    def close(self):
        self.writer.shutdown(wait=True)
