"""
Batch mode: many photos, videos or object folders, one model each.

    jobs, notes = collect_jobs(files, folder, recursive, subfolder_objects=True)
    b = Batch(jobs, settings, output_dir, overrides=parse_table(rows))
    b.run()          # sequential; call from a worker thread, b.cancel() from anywhere

A job is one photo, one walk-around video (frames picked as on the Create
tab) or, with "each subfolder = one object", every photo in a subfolder as
one multi-image object. Per-job settings (scale, quality preset, AI
Cleanup, CAD quads) override the Create-tab settings; a blank cell keeps
them. Each job is a normal GenerationJob, so it is saved to the output
history like any other run (kind "batch"), and uses Auto-select if that
setting is on. When the batch ends a CSV summary (successes and failures
with reasons, real-world size, scale) is written to
<outputs>/batch_reports/. A failing photo is recorded (friendly message in the
table and in its run folder) and the batch carries on. Cancel stops at the
next stage boundary (TRELLIS cannot be interrupted inside a sampling stage)
or between video chunks; the photo being worked on is recorded as
cancelled and the rest are skipped. Between photos everything except the
TRELLIS weights is released (CUDA cache, SAM 2, background model).
"""

import csv
import os
import threading
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple, Union

from PIL import Image, ImageOps

from . import background, scale as scaling, selection, video_frames, views
from .cad_quads import check_quad_target
from .errors import check_image, classify, friendly_message
from .jobs import GenerationJob, oom_context, validate_settings
from .runtime import Cancelled, free_cuda

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")
VIDEO_EXTS = tuple(video_frames.VIDEO_EXTS)
MAX_ITEMS = 500
REPORT_DIR = "batch_reports"

# Per-job settings table (Batch tab). A blank cell = the Create-tab setting.
JOB_COLUMNS = ["#", "Job", "Inputs", "Scale mode", "Size mm", "Axis", "Turntable mm", "Known height mm",
               "Preset", "Cleanup", "Quads"]
REPORT_COLUMNS = ["#", "Job", "Kind", "Inputs", "Status", "Seconds", "Folder", "Width mm", "Depth mm",
                  "Height mm", "Scale", "Quad ratio", "attn_backend", "peak_vram_mb", "Message"]
_AXES = {"height": "z", "h": "z", "z": "z", "width": "x", "w": "x", "x": "x", "depth": "y", "d": "y", "y": "y",
         "longest": "longest", "longest side": "longest"}
_YES = {"yes", "y", "on", "true", "1", "x"}
_NO = {"no", "n", "off", "false", "0", "-"}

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
            found = sorted((p for p in it if p.is_file() and p.suffix.lower() in IMAGE_EXTS + VIDEO_EXTS),
                           key=lambda p: str(p).lower())
            if not found:
                notes.append(f"No images ({', '.join(IMAGE_EXTS)}) or videos in {d}")
            for p in found:
                add(str(p))
    if len(paths) > MAX_ITEMS:
        notes.append(f"{len(paths)} photos found; only the first {MAX_ITEMS} are queued.")
        paths = paths[:MAX_ITEMS]
    return paths, notes


def _kind(path: str) -> str:
    return "video" if os.path.splitext(path)[1].lower() in VIDEO_EXTS else "image"


def _job(name: str, paths: List[str], kind: Optional[str] = None) -> dict:
    return dict(name=name, paths=list(paths), kind=kind or ("multi" if len(paths) > 1 else _kind(paths[0])))


def collect_jobs(files: Iterable = (), folder: str = "", recursive: bool = False,
                 subfolder_objects: bool = False) -> Tuple[List[dict], List[str]]:
    """Batch jobs: {name, paths, kind} with kind image / video / multi.

    Without subfolder_objects every photo or video is its own job (collect).
    With it, files directly in the folder are single jobs and every
    subfolder that holds photos is ONE multi-image object (its photos,
    sub-subfolders included, sorted by name); videos stay separate jobs."""
    if not subfolder_objects:
        paths, notes = collect(files, folder, recursive)
        return [_job(os.path.basename(p), [p]) for p in paths], notes
    top_paths, notes = collect(files, folder, False)
    jobs = [_job(os.path.basename(p), [p]) for p in top_paths]
    folder = (folder or "").strip().strip('"')
    d = Path(os.path.expandvars(os.path.expanduser(folder))) if folder else None
    if d is not None and d.is_dir():
        notes = [n for n in notes if not n.startswith("No images")]
        for sub in sorted((p for p in d.iterdir() if p.is_dir()), key=lambda p: p.name.lower()):
            found = sorted((p for p in sub.rglob("*") if p.is_file()), key=lambda p: str(p).lower())
            photos = [str(p) for p in found if p.suffix.lower() in IMAGE_EXTS]
            vids = [str(p) for p in found if p.suffix.lower() in VIDEO_EXTS]
            if photos:
                if len(photos) > views.MAX_INPUT_IMAGES:
                    notes.append(f"{sub.name}: {len(photos)} photos, only the first {views.MAX_INPUT_IMAGES} are used.")
                    photos = photos[:views.MAX_INPUT_IMAGES]
                jobs.append(_job(sub.name, photos, "multi" if len(photos) > 1 else "image"))
            for v in vids:
                jobs.append(_job(f"{sub.name}/{os.path.basename(v)}", [v], "video"))
        if not jobs:
            notes.append(f"No images or videos in {d} or its subfolders")
    if len(jobs) > MAX_ITEMS:
        notes.append(f"{len(jobs)} jobs found; only the first {MAX_ITEMS} are queued.")
        jobs = jobs[:MAX_ITEMS]
    return jobs, notes


def job_table(jobs: List[dict]) -> List[list]:
    """Rows for the editable per-job settings table (blank = Create-tab setting)."""
    return [[i + 1, j["name"], len(j["paths"]) if j["kind"] != "video" else "video", "", "", "", "", "", "", "", ""]
            for i, j in enumerate(jobs)]


def _rows_of(table) -> List[list]:
    if table is None:
        return []
    if hasattr(table, "values") and hasattr(table, "columns"):  # pandas DataFrame
        return [list(r) for r in table.values.tolist()]
    if isinstance(table, dict):
        return [list(r) for r in table.get("data") or []]
    return [list(r) for r in table]


def _blank(v) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and v != v:  # NaN from pandas
        return True
    return str(v).strip() == ""


def _num(v, what: str, lo: float = 0.0) -> float:
    try:
        x = float(str(v).replace(",", ".").replace("mm", "").strip())
    except ValueError:
        raise ValueError(f"{what}: '{v}' is not a number") from None
    if x < lo:
        raise ValueError(f"{what}: must be {lo:g} or more (got {v})")
    return x


def parse_row(row) -> dict:
    """One per-job table row -> settings overrides (ValueError with the reason)."""
    row = list(row) + [""] * (len(JOB_COLUMNS) - len(row))
    _, _, _, mode, size, axis, tt, kh, preset, clean, quads = row[:len(JOB_COLUMNS)]
    out: dict = {}
    if not _blank(mode):
        m = str(mode).strip().lower()
        m = {"measure object": "measure", "measure": "measure", "m": "measure", "turntable reference": "turntable",
             "turntable": "turntable", "t": "turntable"}.get(m, m)
        out["scale_mode"] = scaling.check_scale_mode(m)
    if not _blank(size):
        out["target_size_mm"] = _num(size, "Size mm")
    if not _blank(axis):
        a = _AXES.get(str(axis).strip().lower())
        if a is None:
            raise ValueError(f"Axis: '{axis}' - use height, width, depth or longest")
        out["size_axis"] = a
    if not _blank(tt):
        out["turntable_mm"] = _num(tt, "Turntable mm")
    if not _blank(kh):
        out["known_height_mm"] = _num(kh, "Known height mm")
    if not _blank(preset):
        p = str(preset).strip().lower().split(" ")[0]
        out["quality_preset"] = views.check_preset(p)
    if not _blank(clean):
        c = str(clean).strip().lower()
        if c not in _YES | _NO:
            raise ValueError(f"Cleanup: '{clean}' - use yes or no")
        out["cleanup"] = c in _YES
    if not _blank(quads):
        q = int(round(_num(quads, "Quads")))
        out["export_quads"] = q > 0
        if q > 0:
            out["quad_faces"] = check_quad_target(q)
    return out


def parse_table(table) -> Dict[str, Union[dict, str]]:
    """Table -> {job name: overrides dict, or the error text for a bad row}."""
    out: Dict[str, Union[dict, str]] = {}
    for row in _rows_of(table):
        if len(row) < 2 or _blank(row[1]):
            continue
        try:
            out[str(row[1]).strip()] = parse_row(row)
        except ValueError as e:
            out[str(row[1]).strip()] = f"per-job settings: {e}"
    return out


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
    def __init__(self, jobs: List[Union[str, dict]], settings: dict, output_dir: str = "", log: Callable = print,
                 overrides: Optional[Dict[str, Union[dict, str]]] = None):
        """jobs: photo/video paths or collect_jobs() dicts; overrides: parse_table()."""
        self.settings = dict(settings)
        self.output_dir = output_dir or ""
        self.log = log
        overrides = overrides or {}
        self.items = []
        for j in jobs:
            j = _job(os.path.basename(j), [j]) if isinstance(j, str) else j
            self.items.append({"name": j["name"], "path": j["paths"][0], "paths": list(j["paths"]),
                               "kind": j["kind"], "status": "queued", "seconds": None, "folder": None,
                               "message": "", "overrides": overrides.get(j["name"], {}), "size_mm": None,
                               "scale": "", "quad_ratio": None, "attn_backend": "", "peak_vram_mb": None})
        self.report_path: Optional[str] = None
        self.report_note = ""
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
            self.write_report()
            self.running = False

    def _settings_for(self, item: dict) -> dict:
        ov = item["overrides"]
        if isinstance(ov, str):  # a bad per-job settings row
            raise views.InputError(ov)
        settings = dict(self.settings, **ov)
        try:
            validate_settings(settings)
        except ValueError as e:
            raise views.InputError(f"per-job settings: {e}") from None
        return settings

    def _inputs(self, item: dict, settings: dict) -> Tuple[list, List[str], dict]:
        """(images, source names, extra settings.json entries) for one job."""
        if item["kind"] == "video":
            out = video_frames.extract(item["path"], settings.get("quality_preset") or views.DEFAULT_PRESET)
            meta = {"video": dict(out["stats"], frames_used=out["times"])}
            names = [f"{item['path']}@{t:.2f}s" for t in out["times"]]
            for im, lb in zip(out["frames"], out["labels"]):
                check_image(im, lb)
            return out["frames"], names, meta
        images = [_open(p) for p in item["paths"]]
        return images, list(item["paths"]), {}

    def _one(self, item: dict) -> None:
        settings = self._settings_for(item)
        images, names, meta = self._inputs(item, settings)
        stem = os.path.splitext(item["name"])[0] if item["kind"] != "multi" else item["name"]
        job = GenerationJob(images, settings, name=stem.replace("/", "_"), save=True, output_dir=self.output_dir,
                            kind="batch", source_names=names, log=self.log, meta=meta)
        self._job = job
        item["folder"] = job.folder
        if job.history_note:
            item["message"] = job.history_note
        job.generate(None, self._progress, should_stop=lambda: self.cancelled)
        extra = job.result.extra or {}
        item["size_mm"] = extra.get("extents_mm")
        item["scale"] = _scale_note(extra.get("scale") or {}, settings)
        item["attn_backend"] = extra.get("attn_backend") or ""
        item["peak_vram_mb"] = extra.get("peak_vram_mb")
        if (extra.get("scale") or {}).get("warning"):
            item["message"] = str(extra["scale"]["warning"]).splitlines()[0]
        if extra.get("cad_quads"):
            item["quad_ratio"] = extra["cad_quads"].get("quad_ratio")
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
        """[#, job, status, seconds, folder, message, inputs, size mm, scale] per job."""
        return [[i + 1, it["name"], it["status"], "" if it["seconds"] is None else it["seconds"],
                 it["folder"] or "", it["message"], _inputs_text(it), _size_text(it["size_mm"]), it["scale"]]
                for i, it in enumerate(self.items)]

    def report_rows(self) -> List[list]:
        out = []
        for i, it in enumerate(self.items):
            ext = it["size_mm"] or ["", "", ""]
            out.append([i + 1, it["name"], it["kind"], len(it["paths"]) if it["kind"] != "video" else "video",
                        it["status"], "" if it["seconds"] is None else it["seconds"], it["folder"] or "",
                        *[("" if v == "" else round(float(v), 1)) for v in ext[:3]], it["scale"],
                        "" if it["quad_ratio"] is None else f"{100 * it['quad_ratio']:.1f}%",
                        it.get("attn_backend") or "",
                        "" if it.get("peak_vram_mb") is None else f"{float(it['peak_vram_mb']):.1f}",
                        " ".join(str(it["message"] or "").split())])
        return out

    def write_report(self) -> Optional[str]:
        """CSV summary in <outputs>/batch_reports/ (None + report_note if it cannot be written)."""
        from . import history

        try:
            d = history.output_root(self.output_dir) / REPORT_DIR
            d.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(self.started or time.time()))
            path = d / f"batch_{stamp}.csv"
            n = 1
            while path.exists():
                n += 1
                path = d / f"batch_{stamp}_{n}.csv"
            with open(path, "w", newline="", encoding="utf-8-sig") as fh:  # BOM: Excel reads ° and × right
                w = csv.writer(fh)
                w.writerow(REPORT_COLUMNS)
                w.writerows(self.report_rows())
            self.report_path = str(path)
        except OSError as e:
            self.report_path, self.report_note = None, f"WARNING: could not write the CSV report ({e})."
        return self.report_path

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
            bad = [it for it in self.items if it["status"] in ("failed", "cancelled")]
            if done_runs:
                head += "\n\n**Succeeded:** " + ", ".join(
                    it["name"] + (f" ({_size_text(it['size_mm'])} mm)" if it["size_mm"] else "") for it in done_runs)
            if bad:
                head += "\n\n**Failed:**\n" + "\n".join(
                    f"- {it['name']}: {(it['message'] or it['status']).splitlines()[0]}" for it in bad)
            if done_runs:
                head += "\n\nEvery model is in its own folder in the outputs folder and in the **History** tab."
            if self.report_path:
                head += f"\n\nCSV report: `{self.report_path}`"
            elif self.report_note:
                head += "\n\n" + self.report_note
        return head


def _inputs_text(it: dict) -> str:
    if it["kind"] == "video":
        return "video"
    n = len(it["paths"])
    return f"{n} photos" if n > 1 else "1 photo"


def _size_text(ext) -> str:
    if not ext:
        return ""
    return " x ".join(f"{float(v):.1f}" for v in ext[:3])


def _scale_note(sc: dict, settings: dict) -> str:
    """Short scale description for the queue / CSV."""
    if not sc:
        return ""
    axis = {"z": "height", "x": "width", "y": "depth", "longest": "longest side"}.get(sc.get("size_axis"), "")
    if sc.get("mode") == "turntable" or settings.get("scale_mode") == "turntable":
        bits = [f"turntable {float(settings.get('turntable_mm') or 0):g} mm"]
        if settings.get("known_height_mm"):
            bits.append(f"known height {float(settings['known_height_mm']):g} mm")
        if sc.get("cross_check_diff") is not None:
            bits.append(f"cross-check {100 * float(sc['cross_check_diff']):.1f}%")
        return ", ".join(bits)
    if sc.get("target_size_mm"):
        return f"{float(sc['target_size_mm']):g} mm {axis}".strip()
    return "not scaled (raw units)"
