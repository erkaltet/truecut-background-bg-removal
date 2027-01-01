# Truecut Background BG Removal

Remove image backgrounds by **segmentation**, not generative redraw.

A segmentation model predicts a per-pixel alpha mask. The mask is refined, and the **original subject pixels** are written out with **real transparency**. Hair strands, fur, wings and thin details survive, edges stay clean, and nothing is invented or redrawn. Everything runs locally on CPU, so no image leaves your machine.

This repository is also an agent skill: `SKILL.md` and `skill.yaml` describe when and how an AI agent should use the script, including model choice and verification.

## Install

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/remove_background.py doctor
.venv/bin/python scripts/remove_background.py selftest
```

The first run of each model downloads its weights once (the default general model is about 170 MB, the fast model about 4 MB). Later runs work fully offline.

## Use

```bash
# One image, transparent PNG beside the input
.venv/bin/python scripts/remove_background.py photo.jpg

# People, fine hair edges, machine-readable report
.venv/bin/python scripts/remove_background.py portrait.jpg --model human --alpha-matting --json

# Anime illustration, trimmed square sticker
.venv/bin/python scripts/remove_background.py art.png --model anime --trim --padding 24 --square --max-size 512

# Compare two models on one image, writes a compare sheet
.venv/bin/python scripts/remove_background.py photo.jpg --compare general,quality

# Batch a folder, unchanged inputs are skipped through the cache
.venv/bin/python scripts/remove_background.py ./photos --recursive --out-dir ./cutouts --jobs 2 --json

# Replace the background instead of transparency
.venv/bin/python scripts/remove_background.py product.jpg --background "gradient:#102040-#e0f0ff" --format webp
```

## Flat backgrounds

Illustration models often keep a flat white background as subject when the character also wears white. With `--flat-bg auto` (the default), a flat border color is keyed out with a soft ramp after segmentation, and the JSON QC block reports `flat_bg_applied` and `residual_flat_bg`. Use `--flat-bg off` to disable or `--flat-bg on` to force it.

## Models

| Alias | Model | Use it for |
| --- | --- | --- |
| `general` | ISNet general use | Default. Photos and illustrations, clean edges |
| `quality` | BiRefNet general lite | When general is close but not clean enough |
| `portrait` | BiRefNet portrait | Portrait edges |
| `human` | U2Net human segmentation | People |
| `anime` | ISNet anime | Anime and illustration |
| `cloth` | U2Net cloth segmentation | Garments |
| `fast` | U2NetP | Drafts, batches, tests. Seconds per image |
| `classic` | U2Net | The original general model |

Any raw [rembg](https://github.com/danielgatis/rembg) model name works too, for example `--model birefnet-general`.

## What it does beyond the basic cut

- **Edge quality**: alpha matting for hair and fur, background color decontamination, defringe to shrink halos, feather to soften mask edges.
- **Mask cleanup**: removes small leftover islands, optional keep-largest-subject and fill-holes.
- **Compare mode**: runs several models on one image and writes a side-by-side sheet over white, black and checkerboard.
- **Preview sheets**: `--preview` writes white, black and checkerboard panels so halo problems are visible at a glance.
- **Light QC in every report**: alpha presence, subject coverage, bounding box and transparent corners, with warnings for empty, tiny or frame-filling subjects. `--strict` turns warnings into a nonzero exit. No human review step, just enough signal for an agent to avoid claiming success blindly.
- **Batch work**: recursive folders, parallel jobs, and a hash cache that skips unchanged inputs. `--overwrite` forces a redo.
- **Output shaping**: trim, padding, square canvas, exact or max size, transparent PNG or WebP, mask-only output, and background replacement with a solid color, a vertical gradient or another image.
- **Faithful files**: EXIF orientation is applied, ICC color profile and DPI are preserved, and the input file is never overwritten.
- **Doctor and selftest**: `doctor` reports packages and cached models. `selftest` cuts a synthetic subject and verifies alpha, transparent corners and exact subject pixel preservation.

Exit codes: `0` success, `2` bad input, `3` processing failure or strict QC warning.

## Honest limits

- CPU inference takes roughly 30 seconds for a 1600 pixel image with the general model on a small machine. The fast model takes a few seconds.
- Glass, smoke, sheer fabric and other see-through subjects segment poorly.
- Several overlapping subjects come out as one cutout. There is no click or box subject picker.
- Segmentation preserves pixels, including noise and compression artifacts. It does not enhance or redraw.
- Model weights download from the rembg releases and carry their own licenses. Check them before commercial use. The code in this repository is MIT.

## License

MIT. See [LICENSE](LICENSE). Built on [rembg](https://github.com/danielgatis/rembg), ISNet, BiRefNet and U2Net.
