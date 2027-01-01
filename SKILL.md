---
name: truecut-background-bg-removal
description: Remove image backgrounds by local segmentation with original subject pixels and real transparency, when a clean cutout, sticker, product shot or composite asset is needed. Multi-model including anime, alpha matting, compare mode, preview sheets, light QC JSON and batch cache. No API key, no credits, runs on CPU.
---

# Truecut Background BG Removal

## What this skill does

- Remove image backgrounds by segmentation, never by generative redraw.

- Keep the original subject pixels and write real transparency, so hair, fur, wings and thin details survive without halos or invented detail.

- Run everything locally on CPU. No image leaves the machine.

## Set up once

- Create a virtual environment and install the dependencies from `requirements.txt` beside this file.

  ```text
  python3 -m venv .venv
  .venv/bin/pip install -r requirements.txt
  ```

- Run `scripts/remove_background.py doctor` with that environment and confirm every package reports true.

- Run `scripts/remove_background.py selftest` and confirm all four checks pass before the first real image.

- Expect the first run of each model to download its weights once. The general model is about 170 MB. Later runs work offline.

## Pick the model

- Use `--model general` by default. It handles most photos and illustrations with clean edges.

- Use `--model anime` for anime and illustration work, `--model human` for people, and `--model portrait` when a portrait edge matters most.

- Use `--model quality` when the general result is close but not clean enough, and `--model fast` for drafts, batches and tests.

- Use `--model cloth` for garments. Any raw rembg model name also works.

- When the right model is unclear, run `--compare general,quality` on one image and choose from the compare sheet instead of guessing.

## Cut the background

- Run the script with `--json` so the result is machine readable.

  ```text
  .venv/bin/python scripts/remove_background.py photo.jpg --json
  ```

- Add `--alpha-matting` for hair, fur and other fine edges. It is slower and worth it when strands matter.

- Leave flat background rescue on (`--flat-bg auto`, the default). Illustration models often keep a flat white background as subject when the character also wears white, leaving background between and around the characters. When the border is one flat color, the script keys that exact color out with a soft ramp and reports `flat_bg_applied` plus `residual_flat_bg` in the QC block. Use `--flat-bg off` only when the subject truly is the border color, and `--flat-bg on` to force it.

- Leave decontamination and island cleanup on. They remove background color spill and leftover specks. Turn them off with `--no-decontaminate` or `--no-cleanup` only when they visibly hurt the result.

- Add `--defringe 1` when a thin halo survives, and `--feather 0.6` when the edge looks cut with scissors.

- Add `--keep-largest` only when one subject should remain and the rest is clutter. Add `--fill-holes` when holes inside the subject should close.

- Shape the output in the same run with `--trim`, `--padding`, `--square`, `--max-size`, `--format webp`, `--mask-only` or `--background` for a solid color, a gradient or another image.

- Process a folder with `--recursive --out-dir <folder> --jobs 2`. Unchanged inputs are skipped through the batch cache, and `--overwrite` forces a redo.

- Never point the output at the input file. The script refuses to overwrite its input, and the original stays untouched.

## Verify the result

- Read the JSON report before claiming success. Check `ok`, the output path, and the light QC block.

- Treat `empty_subject`, `tiny_subject`, `subject_fills_frame` and `residual_flat_background` warnings as a failed cut until you have looked at the image. Use `--strict` when warnings should fail the run.

- Add `--preview` when edge quality matters. Inspect the white, black and checkerboard panels for halos, eaten strands and leftover background.

- Remember that a subject touching the frame edge legitimately reports fewer transparent corners. That alone is not a failure.

- Expect roughly 30 seconds for a 1600 pixel image with the general model on a small CPU machine, and a few seconds with the fast model. Say so plainly instead of promising instant results.

## Know the limits

- Glass, smoke, sheer fabric and other see through subjects segment poorly. Warn the user and show the preview instead of presenting the cut as clean.

- Drawn outline elements that touch the subject, such as speech bubbles connected by line art, can survive as faint outlines. They are part of the illustration lines, not background color.

- Several overlapping subjects come out as one cutout. This skill does not pick a subject by click or box.

- Segmentation preserves pixels, so it also preserves noise, blur and compression artifacts from the source. It is not an enhancer and not a redraw.

- Check the license of the model weights before commercial use. The code here is MIT, the downloaded weights carry their own terms.

## Available connectors

- Use `muse.connector_search` to find other connectors and `muse.skill_search` to find related skills.

- If nothing here fits, look on the web for a maintained API or MCP server and set it up with [Custom Connectors and MCPs](/opt/muse/skills/custom-connector-setup/SKILL.md), or build a custom connector.

## Alternatives for better results

- Ask for a larger or cleaner source image when edges are soft, noisy or heavily compressed. Segmentation quality follows source quality.

- Try a second model through `--compare` before reaching for heavier edge settings. The right model usually beats more refinement.

- Composite onto the real destination background with `--background` and judge the edge there. A halo that shows on black may be invisible in actual use, and the reverse also happens.
