#!/usr/bin/env python3
"""Clean background removal by segmentation, not generative redraw.

The subject pixels come from the original image. A segmentation model
predicts a per pixel alpha mask, the mask is refined, and the original
pixels are written out with real transparency.

Examples:
    python3 remove_background.py photo.jpg
    python3 remove_background.py photo.jpg --model human --alpha-matting
    python3 remove_background.py ./photos --recursive --out-dir ./cutouts --json
    python3 remove_background.py photo.jpg --compare general,quality --preview
    python3 remove_background.py doctor
    python3 remove_background.py selftest
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODEL_ALIASES = {
    "general": "isnet-general-use",
    "quality": "birefnet-general-lite",
    "portrait": "birefnet-portrait",
    "human": "u2net_human_seg",
    "anime": "isnet-anime",
    "cloth": "u2net_cloth_seg",
    "fast": "u2netp",
    "classic": "u2net",
}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
CACHE_NAME = ".clean-cutout-cache.json"


def resolve_model(name: str) -> str:
    return MODEL_ALIASES.get(name, name)


def model_cache_dir() -> Path:
    env = os.environ.get("U2NET_HOME")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".u2net"


# --------------------------------------------------------------------------
# Image helpers
# --------------------------------------------------------------------------

def load_image(path: Path):
    from PIL import Image, ImageOps

    img = Image.open(path)
    icc = img.info.get("icc_profile")
    dpi = img.info.get("dpi")
    img = ImageOps.exif_transpose(img)
    img = img.convert("RGBA")
    return img, icc, dpi


def save_image(img, path: Path, fmt: str, quality: int, icc=None, dpi=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    kwargs = {}
    if icc:
        kwargs["icc_profile"] = icc
    if dpi:
        kwargs["dpi"] = dpi
    if fmt == "webp":
        img.save(path, "WEBP", quality=quality, method=6, **kwargs)
    else:
        img.save(path, "PNG", optimize=True, **kwargs)


def checkerboard(size, cell=16):
    from PIL import Image, ImageDraw

    w, h = size
    board = Image.new("RGB", size, (255, 255, 255))
    draw = ImageDraw.Draw(board)
    for y in range(0, h, cell):
        for x in range(0, w, cell):
            if (x // cell + y // cell) % 2:
                draw.rectangle([x, y, x + cell - 1, y + cell - 1], fill=(190, 190, 190))
    return board


def composite_over(cutout, background):
    base = background.convert("RGBA")
    base.alpha_composite(cutout)
    return base


def preview_sheet(cutout, label=""):
    """White, black and checkerboard panels side by side, for halo checks."""
    from PIL import Image, ImageDraw

    thumb = cutout.copy()
    thumb.thumbnail((480, 480))
    w, h = thumb.size
    label_h = 22 if label else 0
    sheet = Image.new("RGB", (w * 3, h + label_h), (255, 255, 255))
    panels = [
        Image.new("RGB", (w, h), (255, 255, 255)),
        Image.new("RGB", (w, h), (0, 0, 0)),
        checkerboard((w, h)),
    ]
    for i, panel in enumerate(panels):
        sheet.paste(composite_over(thumb, panel).convert("RGB"), (i * w, label_h))
    if label:
        ImageDraw.Draw(sheet).text((6, 5), label, fill=(0, 0, 0))
    return sheet


def parse_color(spec: str):
    from PIL import ImageColor

    spec = spec.strip()
    if spec.startswith("#") and len(spec) == 4:
        spec = "#" + "".join(c * 2 for c in spec[1:])
    rgb = ImageColor.getrgb(spec)
    if len(rgb) == 3:
        rgb = rgb + (255,)
    return rgb


def make_background(spec: str, size):
    from PIL import Image

    if spec.startswith("gradient:"):
        start_s, _, end_s = spec[len("gradient:"):].partition("-")
        start, end = parse_color(start_s), parse_color(end_s)
        w, h = size
        column = Image.new("RGBA", (1, h))
        for y in range(h):
            t = y / max(h - 1, 1)
            column.putpixel((0, y), tuple(round(start[i] + (end[i] - start[i]) * t) for i in range(4)))
        return column.resize(size)
    if spec.startswith("image:"):
        from PIL import ImageOps

        bg = Image.open(spec[len("image:"):]).convert("RGBA")
        return ImageOps.fit(bg, size)
    return Image.new("RGBA", size, parse_color(spec))


# --------------------------------------------------------------------------
# Mask refinement
# --------------------------------------------------------------------------

def refine_alpha(alpha, args):
    """alpha is a PIL L image. Returns a refined PIL L image."""
    import numpy as np
    from PIL import Image, ImageFilter

    arr = np.asarray(alpha)
    binary = arr > 127

    if args.cleanup or args.keep_largest or args.fill_holes:
        from scipy import ndimage

        if args.fill_holes:
            binary = ndimage.binary_fill_holes(binary)
        labels, count = ndimage.label(binary)
        if count > 1:
            sizes = ndimage.sum_labels(binary, labels, index=range(1, count + 1))
            if args.keep_largest:
                keep = {int(np.argmax(sizes)) + 1}
            else:
                floor = max(16, int(binary.size * args.min_island_ratio))
                keep = {i + 1 for i, s in enumerate(sizes) if s >= floor}
                if not keep:
                    keep = {int(np.argmax(sizes)) + 1}
            drop = ~np.isin(labels, list(keep)) & binary
            arr = arr.copy()
            arr[drop] = 0
            binary = arr > 127
        if args.fill_holes:
            filled = ndimage.binary_fill_holes(binary)
            arr = arr.copy()
            arr[filled & ~binary] = 255

    out = Image.fromarray(arr.astype("uint8"), mode="L")
    if args.defringe > 0:
        out = out.filter(ImageFilter.MinFilter(args.defringe * 2 + 1))
    if args.feather > 0:
        out = out.filter(ImageFilter.GaussianBlur(args.feather))
    return out


def flat_background_key(img, alpha, mode):
    """Rescue flat backgrounds the model kept as subject.

    Anime and illustration models often keep a flat white background when the
    subject also wears white: the mask then covers the background between and
    around the characters. When the border is one flat color, key that exact
    color out with a soft ramp. Subject whites usually differ from the
    background color by more than the ramp, so clothing survives.
    Returns (alpha_image, info_dict).
    """
    import numpy as np
    from PIL import Image

    info = {"flat_bg_applied": False}
    if mode == "off":
        return alpha, info
    rgb = np.asarray(img.convert("RGB")).astype(float)
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    bg = np.median(border, axis=0)
    border_dist = np.sqrt(((border - bg) ** 2).sum(axis=1))
    share = float((border_dist <= 8).mean())
    info["flat_bg_color"] = [int(round(c)) for c in bg]
    info["flat_bg_border_share"] = round(share, 4)
    if mode == "auto" and share < 0.30:
        return alpha, info
    dist = np.sqrt(((rgb - bg) ** 2).sum(axis=2))
    key = np.clip((dist - 4) / 6, 0, 1)
    model_alpha = np.asarray(alpha).astype(float)
    arr = model_alpha * key
    # White clothing highlights sit close to the background color and would
    # go speckled. Deep inside the subject, trust the model again; exact
    # background color stays keyed out even when enclosed by the subject.
    from scipy import ndimage as _ndi

    interior = _ndi.distance_transform_edt(arr > 32) > 3
    restore = interior & (dist > 4)
    arr[restore] = np.maximum(arr[restore], model_alpha[restore])
    # Drop small islands the keying detached (icon outlines, specks).
    from scipy import ndimage

    mask = arr > 127
    labels, count = ndimage.label(mask)
    if count > 1:
        sizes = ndimage.sum_labels(mask, labels, index=range(1, count + 1))
        largest = int(np.argmax(sizes)) + 1
        drop_labels = [i + 1 for i, size in enumerate(sizes)
                       if i + 1 != largest and size < 0.01 * mask.size]
        if drop_labels:
            arr[np.isin(labels, drop_labels)] = 0
    info["flat_bg_applied"] = True
    residual = float(((arr > 127) & (dist <= 6)).mean())
    info["residual_flat_bg"] = round(residual, 4)
    return Image.fromarray(arr.astype("uint8"), mode="L"), info



def light_qc(alpha, flat_info=None):
    """Cheap sanity checks from the mask itself. No human review step."""
    import numpy as np

    arr = np.asarray(alpha)
    total = arr.size
    subject = arr > 127
    coverage = float(subject.mean()) if total else 0.0
    warnings = []
    if coverage == 0.0:
        warnings.append("empty_subject")
    elif coverage < 0.005:
        warnings.append("tiny_subject")
    if coverage > 0.995:
        warnings.append("subject_fills_frame")
    if flat_info and flat_info.get("residual_flat_bg", 0) > 0.02:
        warnings.append("residual_flat_background")
    bbox = alpha.getbbox()
    corners = [arr[0, 0], arr[0, -1], arr[-1, 0], arr[-1, -1]]
    corner_clear = float(np.mean([c < 16 for c in corners]))
    return {
        "alpha_present": bool(arr.min() < 255),
        "subject_coverage": round(coverage, 4),
        "bbox": list(bbox) if bbox else None,
        "transparent_corners": corner_clear,
        "warnings": warnings,
        **(flat_info or {}),
    }


# --------------------------------------------------------------------------
# Core cutout
# --------------------------------------------------------------------------

_sessions = {}


def get_session(model: str):
    if model not in _sessions:
        from rembg import new_session

        _sessions[model] = new_session(model)
    return _sessions[model]


def cutout_image(img, model: str, args):
    """Return an RGBA cutout built from the original pixels."""
    from rembg import remove

    result = remove(
        img,
        session=get_session(model),
        alpha_matting=args.alpha_matting,
        alpha_matting_foreground_threshold=args.matting_fg,
        alpha_matting_background_threshold=args.matting_bg,
        alpha_matting_erode_size=args.matting_erode,
        decontaminate=args.decontaminate,
    )
    if isinstance(result, (bytes, bytearray)):
        from PIL import Image

        result = Image.open(io.BytesIO(result))
    result = result.convert("RGBA")
    if result.size != img.size:
        result = result.resize(img.size)

    alpha, flat_info = flat_background_key(
        img, result.getchannel("A"), getattr(args, "flat_bg", "auto"))
    alpha = refine_alpha(alpha, args)

    # Original subject pixels stay untouched. Only the alpha channel and,
    # when decontamination ran inside rembg, semi transparent edge pixels
    # may differ from the source.
    if args.decontaminate:
        out = result
        out.putalpha(alpha)
    else:
        out = img.copy()
        out.putalpha(alpha)
    return out, alpha, flat_info


def shape_output(cutout, args):
    from PIL import Image

    img = cutout
    if args.trim:
        bbox = img.getchannel("A").getbbox()
        if bbox:
            pad = args.padding
            box = (
                max(bbox[0] - pad, 0),
                max(bbox[1] - pad, 0),
                min(bbox[2] + pad, img.width),
                min(bbox[3] + pad, img.height),
            )
            img = img.crop(box)
    elif args.padding:
        padded = Image.new("RGBA", (img.width + args.padding * 2, img.height + args.padding * 2))
        padded.alpha_composite(img, (args.padding, args.padding))
        img = padded
    if args.square:
        side = max(img.size)
        canvas = Image.new("RGBA", (side, side))
        canvas.alpha_composite(img, ((side - img.width) // 2, (side - img.height) // 2))
        img = canvas
    if args.size:
        w, _, h = args.size.lower().partition("x")
        img = img.resize((int(w), int(h)), Image.LANCZOS)
    elif args.max_size and max(img.size) > args.max_size:
        img.thumbnail((args.max_size, args.max_size), Image.LANCZOS)
    return img


def output_path(src: Path, args, tag: str = "") -> Path:
    out_dir = Path(args.out_dir) if args.out_dir else src.parent
    ext = ".webp" if args.format == "webp" else ".png"
    name = f"{src.stem}{args.suffix}{tag}{ext}"
    return out_dir / name


def settings_key(args, model: str) -> str:
    keys = [
        "alpha_matting", "matting_fg", "matting_bg", "matting_erode",
        "decontaminate", "defringe", "feather", "cleanup", "keep_largest",
        "fill_holes", "min_island_ratio", "flat_bg", "trim", "padding", "square",
        "size", "max_size", "format", "mask_only", "background",
    ]
    payload = {k: getattr(args, k) for k in keys}
    payload["model"] = model
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def process_one(src: Path, args, model: str, tag: str = "") -> dict:
    started = time.time()
    img, icc, dpi = load_image(src)
    cutout, alpha, flat_info = cutout_image(img, model, args)
    qc = light_qc(alpha, flat_info)

    shaped = shape_output(cutout, args)
    if args.mask_only:
        from PIL import Image

        mask = shaped.getchannel("A")
        shaped = Image.merge("RGBA", (mask, mask, mask, Image.new("L", mask.size, 255)))
    if args.background:
        shaped = composite_over(shaped, make_background(args.background, shaped.size))

    dst = output_path(src, args, tag)
    if dst.resolve() == src.resolve():
        raise ValueError(f"refusing to overwrite the input file: {src}")
    save_image(shaped, dst, args.format, args.quality, icc, dpi)

    entry = {
        "input": str(src),
        "output": str(dst),
        "model": model,
        "width": shaped.width,
        "height": shaped.height,
        "seconds": round(time.time() - started, 2),
        "qc": qc,
    }
    if args.preview:
        sheet_path = dst.with_name(dst.stem + "-preview.png")
        preview_sheet(cutout, label=f"{src.name}  model={model}").save(sheet_path)
        entry["preview"] = str(sheet_path)
    return entry


def collect_inputs(args) -> list[Path]:
    files: list[Path] = []
    for raw in args.inputs:
        path = Path(raw).expanduser()
        if path.is_dir():
            pattern = "**/*" if args.recursive else "*"
            files.extend(sorted(p for p in path.glob(pattern) if p.suffix.lower() in IMAGE_SUFFIXES))
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError(f"input not found: {raw}")
    # Never feed our own outputs back in during a batch.
    return [f for f in files if args.suffix not in f.stem and "-preview" not in f.stem]


def run_cut(args) -> int:
    if args.model_dir:
        os.environ["U2NET_HOME"] = str(Path(args.model_dir).expanduser())

    inputs = collect_inputs(args)
    if not inputs:
        print(json.dumps({"ok": False, "error": "no input images found"}))
        return 2

    compare_models = []
    if args.compare:
        compare_models = [resolve_model(m.strip()) for m in args.compare.split(",") if m.strip()]
        if len(inputs) != 1:
            print(json.dumps({"ok": False, "error": "--compare takes exactly one input image"}))
            return 2

    batch = len(inputs) > 1 or any(Path(i).is_dir() for i in args.inputs)
    use_cache = args.cache or (batch and not args.no_cache)
    out_dir = Path(args.out_dir) if args.out_dir else inputs[0].parent
    cache_path = out_dir / CACHE_NAME
    cache = {}
    if use_cache and cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text())
        except (ValueError, OSError):
            cache = {}

    jobs = []
    if compare_models:
        for model in compare_models:
            jobs.append((inputs[0], model, f"-{model}"))
    else:
        model = resolve_model(args.model)
        for src in inputs:
            jobs.append((src, model, ""))

    results, skipped, failures = [], [], []

    def work(job):
        src, model, tag = job
        dst = output_path(src, args, tag)
        digest = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
        key = f"{src.name}:{digest}:{settings_key(args, model)}:{tag}"
        if not args.overwrite and dst.exists() and (not use_cache or cache.get(key) == dst.name):
            return ("skipped", {"input": str(src), "output": str(dst), "reason": "already_done"})
        entry = process_one(src, args, model, tag)
        return ("done", entry, key, dst.name)

    if args.jobs > 1 and len(jobs) > 1:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            outcomes = list(pool.map(lambda j: _guard(work, j), jobs))
    else:
        outcomes = [_guard(work, job) for job in jobs]

    for outcome in outcomes:
        if outcome[0] == "done":
            _, entry, key, name = outcome
            results.append(entry)
            if use_cache:
                cache[key] = name
        elif outcome[0] == "skipped":
            skipped.append(outcome[1])
        else:
            failures.append(outcome[1])

    if compare_models and results:
        sheet_path = _compare_sheet(inputs[0], compare_models, args)
        if sheet_path:
            results.append({"compare_sheet": sheet_path})

    if use_cache and cache:
        out_dir.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, indent=2, sort_keys=True))

    warnings = [w for r in results for w in r.get("qc", {}).get("warnings", [])]
    report = {
        "ok": not failures and not (args.strict and warnings),
        "done": results,
        "skipped": skipped,
        "failures": failures,
        "warnings": warnings,
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for r in results:
            if "output" in r:
                print(f"done {r['input']} -> {r['output']} ({r['seconds']}s)")
            if "compare_sheet" in r:
                print(f"compare sheet -> {r['compare_sheet']}")
        for s in skipped:
            print(f"skipped {s['input']} (already done)")
        for f in failures:
            print(f"failed {f['input']}: {f['error']}", file=sys.stderr)
        if warnings:
            print(f"warnings: {', '.join(sorted(set(warnings)))}", file=sys.stderr)
    if failures:
        return 3
    if args.strict and warnings:
        return 3
    return 0


def _guard(fn, job):
    try:
        return fn(job)
    except Exception as exc:  # keep the batch going, report per file
        return ("failed", {"input": str(job[0]), "error": f"{type(exc).__name__}: {exc}"})


def _compare_sheet(src: Path, models, args):
    from PIL import Image

    sheets = []
    for model in models:
        dst = output_path(src, args, f"-{model}")
        if dst.exists():
            sheets.append(preview_sheet(Image.open(dst).convert("RGBA"), label=model))
    if not sheets:
        return None
    width = max(s.width for s in sheets)
    height = sum(s.height for s in sheets)
    sheet = Image.new("RGB", (width, height), (255, 255, 255))
    y = 0
    for s in sheets:
        sheet.paste(s, (0, y))
        y += s.height
    out_dir = Path(args.out_dir) if args.out_dir else src.parent
    path = out_dir / f"{src.stem}-compare.png"
    sheet.save(path)
    return str(path)


# --------------------------------------------------------------------------
# doctor and selftest
# --------------------------------------------------------------------------

def run_doctor(args) -> int:
    import importlib.util

    checks = {"python": sys.version.split()[0]}
    for pkg in ("rembg", "onnxruntime", "PIL", "numpy", "scipy"):
        checks[pkg] = bool(importlib.util.find_spec(pkg))
    cache_dir = model_cache_dir()
    cached = set()
    for root in (cache_dir, Path.home() / ".rembg" / "models"):
        if root.exists():
            cached.update(p.name for p in root.rglob("*.onnx"))
    cached = sorted(cached)
    report = {
        "ok": all(checks[p] for p in ("rembg", "onnxruntime", "PIL", "numpy")),
        "packages": checks,
        "model_cache_dir": str(cache_dir),
        "cached_models": cached,
        "aliases": MODEL_ALIASES,
        "note": "models download once on first use, then run fully offline",
    }
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 3


def run_selftest(args) -> int:
    """Cut a synthetic subject and verify alpha plus pixel preservation."""
    import numpy as np
    from PIL import Image, ImageDraw

    if args.model_dir:
        os.environ["U2NET_HOME"] = str(Path(args.model_dir).expanduser())

    img = Image.new("RGBA", (640, 480), (70, 130, 200, 255))
    draw = ImageDraw.Draw(img)
    draw.ellipse([220, 90, 420, 330], fill=(240, 200, 60, 255))
    draw.rectangle([270, 300, 370, 440], fill=(200, 60, 60, 255))

    class _Args:
        alpha_matting = False
        matting_fg = 240
        matting_bg = 10
        matting_erode = 10
        decontaminate = False
        cleanup = True
        flat_bg = "auto"
        keep_largest = False
        fill_holes = False
        min_island_ratio = 0.0005
        defringe = 0
        feather = 0.0

    model = resolve_model(args.model)
    cutout, alpha, flat_info = cutout_image(img, model, _Args())
    qc = light_qc(alpha)

    src = np.asarray(img)[..., :3]
    dst = np.asarray(cutout)[..., :3]
    solid = np.asarray(alpha) == 255
    pixels_preserved = bool(solid.any() and (src[solid] == dst[solid]).all())

    checks = {
        "alpha_present": qc["alpha_present"],
        "corners_transparent": qc["transparent_corners"] == 1.0,
        "subject_found": 0.05 < qc["subject_coverage"] < 0.95,
        "subject_pixels_preserved": pixels_preserved,
    }
    report = {"ok": all(checks.values()), "model": model, "checks": checks, "qc": qc}
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 3


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="remove_background.py",
        description="Remove image backgrounds by segmentation. Original subject pixels, real transparency.",
    )
    parser.add_argument("inputs", nargs="+", help="image files or folders")
    parser.add_argument("--out-dir", help="output folder, default beside each input")
    parser.add_argument("--suffix", default="-cutout", help="output name suffix, default -cutout")
    parser.add_argument("--overwrite", action="store_true", help="redo outputs that already exist")
    parser.add_argument("--recursive", action="store_true", help="walk folders recursively")
    parser.add_argument("--jobs", type=int, default=1, help="parallel workers for batches")

    parser.add_argument(
        "--model", default="general",
        help="alias general, quality, portrait, human, anime, cloth, fast, classic, or a raw rembg model name",
    )
    parser.add_argument("--compare", help="comma separated models to run on one image, writes a compare sheet")
    parser.add_argument("--model-dir", help="folder for downloaded model files")

    parser.add_argument("--alpha-matting", action="store_true", help="finer edges for hair and fur, slower")
    parser.add_argument("--matting-fg", type=int, default=240)
    parser.add_argument("--matting-bg", type=int, default=10)
    parser.add_argument("--matting-erode", type=int, default=10)
    parser.add_argument("--decontaminate", dest="decontaminate", action="store_true", default=True,
                        help="remove background color spill from edge pixels, on by default")
    parser.add_argument("--no-decontaminate", dest="decontaminate", action="store_false")
    parser.add_argument("--defringe", type=int, default=0, help="shrink the mask by N pixels to kill halos")
    parser.add_argument("--feather", type=float, default=0.0, help="soften mask edges by radius R")
    parser.add_argument("--cleanup", dest="cleanup", action="store_true", default=True,
                        help="drop small leftover islands, on by default")
    parser.add_argument("--no-cleanup", dest="cleanup", action="store_false")
    parser.add_argument("--min-island-ratio", type=float, default=0.0005)
    parser.add_argument("--keep-largest", action="store_true", help="keep only the largest subject")
    parser.add_argument("--flat-bg", choices=("auto", "on", "off"), default="auto",
                        help="key out a flat border background the model kept, default auto")
    parser.add_argument("--fill-holes", action="store_true", help="fill holes inside the subject")

    parser.add_argument("--trim", action="store_true", help="crop to the subject")
    parser.add_argument("--padding", type=int, default=0, help="transparent padding in pixels")
    parser.add_argument("--square", action="store_true", help="pad to a square canvas")
    parser.add_argument("--size", help="exact output size WxH, may stretch")
    parser.add_argument("--max-size", type=int, help="shrink so the longest side fits")
    parser.add_argument("--format", choices=("png", "webp"), default="png")
    parser.add_argument("--quality", type=int, default=95, help="webp quality")
    parser.add_argument("--mask-only", action="store_true", help="write the mask instead of the cutout")
    parser.add_argument("--background", help="color, gradient:#111111-#eeeeee, or image:path")

    parser.add_argument("--preview", action="store_true", help="also write a white, black, checker preview")
    parser.add_argument("--cache", action="store_true", help="skip unchanged inputs using a cache file")
    parser.add_argument("--no-cache", action="store_true", help="disable the batch cache")
    parser.add_argument("--json", action="store_true", help="print a JSON report")
    parser.add_argument("--strict", action="store_true", help="exit nonzero when light QC warns")
    return parser


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("doctor", "selftest"):
        command = argv.pop(0)
        sub = argparse.ArgumentParser(prog=f"remove_background.py {command}")
        sub.add_argument("--model", default="fast")
        sub.add_argument("--model-dir")
        sub.add_argument("--json", action="store_true")
        args = sub.parse_args(argv)
        return run_doctor(args) if command == "doctor" else run_selftest(args)
    # Allow --suffix -bg without argparse treating the value as a flag.
    normalized = []
    i = 0
    while i < len(argv):
        if argv[i] == "--suffix" and i + 1 < len(argv):
            normalized.append(f"--suffix={argv[i + 1]}")
            i += 2
        else:
            normalized.append(argv[i])
            i += 1
    args = build_parser().parse_args(normalized)
    try:
        return run_cut(args)
    except FileNotFoundError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
