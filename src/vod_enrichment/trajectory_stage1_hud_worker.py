"""Process-isolated existing PaddleOCR environment; lossless video frames over pipes."""
from __future__ import annotations
import base64
import json
from pathlib import Path
import subprocess
import sys

class SubprocessFullReader:
    def __init__(self, python_executable, **options):
        self.python_executable = str(Path(python_executable).resolve())
        self.text = bool(options.get("ocr", True))
        self.process = subprocess.Popen([self.python_executable, "-m", __name__, json.dumps(options)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", bufsize=1,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
        # Drain verbose OCR diagnostics so stderr cannot block the worker.
        import threading
        self.stderr_tail = []
        def drain():
            for line in self.process.stderr:
                self.stderr_tail.append(line.rstrip())
                del self.stderr_tail[:-30]
        threading.Thread(target=drain, daemon=True).start()

    def read(self, frame, pts):
        import cv2
        ok, encoded = cv2.imencode(".png", frame)
        if not ok:
            raise ValueError("Lossless HUD frame encoding failed")
        request = {"video_ms": pts, "png": base64.b64encode(encoded).decode("ascii")}
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("HUD worker exited: " + "\n".join(self.stderr_tail))
        result = json.loads(line)
        if "error" in result:
            raise RuntimeError("HUD worker: " + result["error"])
        return result

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.terminate()

    def __del__(self):
        if hasattr(self, "process") and self.process.poll() is None:
            self.process.terminate()


def main():
    import contextlib
    import traceback
    import cv2
    import numpy as np
    from .hud_full_reader import FullReader
    output = sys.stdout
    try:
        with contextlib.redirect_stdout(sys.stderr):
            reader = FullReader(**json.loads(sys.argv[1]))
        previous = -1
        for line in sys.stdin:
            try:
                value = json.loads(line)
                pts = value["video_ms"]
                image = cv2.imdecode(np.frombuffer(base64.b64decode(value["png"]), np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError("Invalid lossless HUD frame")
                if pts <= previous:
                    reader.identity = {}
                    reader.last_ocr = -1e12
                    reader.last_layout = None
                with contextlib.redirect_stdout(sys.stderr):
                    result = reader.read(image, pts)
                    result["prototype_portraits"] = []
                    if result.get("layout") in ("active", "preround"):
                        with reader.cropper.frame_scope(image):
                            crops = (reader.cropper.crop_player_info_preround(image) if result["layout"] == "preround"
                                     else reader.cropper.crop_player_info(image))
                            for slot, crop in enumerate(crops):
                                portrait = crop.get("agent_icon")
                                if portrait is not None and portrait.size:
                                    ok, encoded = cv2.imencode(".png", portrait)
                                    if ok:
                                        result["prototype_portraits"].append({"slot_index": slot,
                                            "png_base64": base64.b64encode(encoded).decode("ascii")})
                previous = pts
            except Exception:
                result = {"error": traceback.format_exc()}
            output.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
            output.flush()
    except Exception:
        output.write(json.dumps({"error": traceback.format_exc()}) + "\n")
        output.flush()

if __name__ == "__main__":
    main()
