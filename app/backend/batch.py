"""
Batch mode: many photos (or a folder), one model each, with the current settings.

    b = Batch(paths, settings, output_dir)
    b.run()          # sequential; call from a worker thread, b.cancel() from anywhere

Each photo is a normal single-image GenerationJob, so it is saved to the
output history like any other run (kind "batch"), and uses Auto-select if
that setting is on. A failing photo is recorded (friendly message in the
table and in its run folder) and the batch carries on. Cancel stops at the
next stage boundary (TRELLIS cannot be interrupted inside a sampling stage)
or between video chunks; the photo being worked on is recorded as
cancelled and the rest are skipped. Between photos everything except the
TRELLIS weights is released (CUDA cache, SAM 2, background model).
"""

import os
import threading
import time
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Tuple

from PIL import Image, ImageOps

from . import background, selection
from .errors import check_image, classify, friendly_message
from .jobs import GenerationJob, oom_context
from .runtime import Cancelled, free_cuda

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")
MAX_ITEMS = 500

_active_lock = threading.Lock()
_active: Optional["Batch"] = None


def active() -> Optional["Batch"]:
    """The batch that is running now (None if none)."""
    b = _active
    return b if b is not None and b.running else None


def collect(files: Iterable = (), folder: str = "", recursive: bool = False) -> Tuple[List[str], List[str]]:
    """Uploaded files + image files in a folder -> (paths, notes). Duplicates
    (same path) are dropped; order: uploads first, then the folder sorted by name."""
    paths, notes, seen = [], [], set()

    def add(p: str):
        key = os.path.normcase(os.path.abspath(p))
        if key not in seen:
            seen.add(key)
            paths.append(p)

    for f in files or []:
        p = getattr(f, "name", None) or getattr(f, "path", None) or (f.get("path") if isinstance(f, dict) else f)
        if p:
            add(str(p))
    folder = (folder or "").strip().strip('"')
    if folder:
        d = Path(os.path.expandvars(os.path.expanduser(folder)))
        if not d.is_dir():
            notes.append(f"Folder not found: {d}")
        else:
            it = d.rglob("*") if recursive else d.iterdir()
            found = sorted((p for p in it if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
                           key=lambda p: str(p).lower())
            if not found:
                notes.append(f"No images ({', '.join(IMAGE_EXTS)}) in {d}")
            for p in found:
                add(str(p))
    if len(paths) > MAX_ITEMS:
        notes.append(f"{len(paths)} photos found; only the first {MAX_ITEMS} are queued.")
        paths = paths[:MAX_ITEMS]
    return paths, notes


def _open(path: str) -> Image.Image:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)  # phone photos: apply the EXIF rotation
        im.load()
        im = im.copy()
    if im.mode not in ("RGB", "RGBA"):
        im = im.convert("RGBA" if "transparency" in im.info or im.mode in ("LA", "PA", "P") else "RGB")
    check_image(im, f"'{os.path.basename(path)}'")
    return im


class Batch:
    def __init__(self, paths: List[str], settings: dict, output_dir: str = "", log: Callable = print):
        self.settings = dict(settings)
        self.output_dir = output_dir or ""
        self.log = log
        self.items = [
            {"name": os.path.basename(p), "path": p, "status": "queued", "seconds": None, "folder": None,
             "message": ""}
            for p in paths
        ]
        self.current: Optional[int] = None
        self.stage = ""
        self.stage_frac = 0.0
        self.started = None
        self.finished = None
        self.running = False
        self._job: Optional[GenerationJob] = None
        self._cancel = threading.Event()

    # control ---------------------------------------------------------
    def cancel(self) -> None:
        self._cancel.set()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    def start(self) -> threading.Thread:
        """Run in a worker thread (only one batch at a time)."""
        global _active
        with _active_lock:
            if active() is not None:
                raise RuntimeError("Another batch is still running: cancel it or wait for it to finish.")
            _active = self
            self.running = True
        t = threading.Thread(target=self.run, name="batch", daemon=True)
        t.start()
        return t

    # work ------------------------------------------------------------
    def _progress(self, frac, desc):
        self.stage_frac, self.stage = float(frac or 0), str(desc or "")

    def _release(self) -> None:
        """Free everything but the TRELLIS weights between photos."""
        try:
            selection.release()
            background.release_session()
        except Exception:
            pass
        free_cuda()

    def run(self) -> None:
        self.running = True
        self.started = time.time()
        try:
            for i, item in enumerate(self.items):
                if self.cancelled:
                    item["status"], item["message"] = "skipped", "batch cancelled"
                    continue
                self.current, self.stage, self.stage_frac = i, "Starting", 0.0
                self._job = None
                item["status"] = "running"
                t0 = time.time()
                try:
                    self._one(item)
                    item["status"] = "done"
                except Cancelled as e:
                    item["status"], item["message"] = "cancelled", "cancelled by you"
                    if self._job is not None:
                        self._job._fail(e, "Generation")
                except Exception as e:
                    import traceback

                    traceback.print_exc()
                    if self._job is not None:  # make sure the run folder says why
                        self._job._fail(e, "Generation")
                    item["status"] = "failed"
                    item["message"] = friendly_message(e, "Generation", oom_context(self.settings))
                    if classify(e) == "oom":
                        from .runtime import release_exception

                        release_exception(e)
                finally:
                    item["seconds"] = round(time.time() - t0, 1)
                    self._release()
                self.log(f"[batch] {i + 1}/{len(self.items)} {item['name']}: {item['status']}"
                         f"{' - ' + item['message'].splitlines()[0] if item['message'] else ''}")
        finally:
            self.current, self.stage = None, ""
            self.finished = time.time()
            self.running = False

    def _one(self, item: dict) -> None:
        image = _open(item["path"])
        stem = os.path.splitext(item["name"])[0]
        job = GenerationJob([image], self.settings, name=stem, save=True, output_dir=self.output_dir,
                            kind="batch", source_names=[item["path"]], log=self.log)
        self._job = job
        item["folder"] = job.folder
        if job.history_note:
            item["message"] = job.history_note
        job.generate(None, self._progress, should_stop=lambda: self.cancelled)
        if job.result.video_job is not None:
            job.render_video(self._progress, should_stop=lambda: self.cancelled)
            if self.cancelled:
                item["message"] = "360° video cancelled; the 3D files are saved"
            elif job.result.video_info.startswith("WARNING"):
                item["message"] = job.result.video_info.splitlines()[0]
        job.finish()

    # reporting -------------------------------------------------------
    def counts(self) -> dict:
        c = {}
        for it in self.items:
            c[it["status"]] = c.get(it["status"], 0) + 1
        return c

    def rows(self) -> List[list]:
        return [[i + 1, it["name"], it["status"], "" if it["seconds"] is None else it["seconds"],
                 it["folder"] or "", it["message"]] for i, it in enumerate(self.items)]

    def summary(self) -> str:
        n = len(self.items)
        c = self.counts()
        done = sum(c.get(k, 0) for k in ("done", "failed", "cancelled", "skipped"))
        elapsed = (self.finished or time.time()) - (self.started or time.time())
        parts = [f"{c.get('done', 0)} done", f"{c.get('failed', 0)} failed"]
        if c.get("cancelled") or c.get("skipped"):
            parts.append(f"{c.get('cancelled', 0) + c.get('skipped', 0)} cancelled/skipped")
        head = f"**{done} of {n} finished** ({', '.join(parts)}), {elapsed:.0f} s"
        if self.running and self.current is not None:
            it = self.items[self.current]
            head += f"\n\nNow: **{it['name']}** ({self.current + 1}/{n}) - {self.stage or 'starting'}"
            if self.cancelled:
                head += " - cancelling at the next step ..."
        elif not self.running and self.finished:
            head = ("Batch cancelled. " if self.cancelled else "Batch finished. ") + head
            done_runs = [it for it in self.items if it["status"] == "done"]
            if done_runs:
                head += "\n\nEvery model is in its own folder in the outputs folder and in the **History** tab."
        return head
