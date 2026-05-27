#!/usr/bin/env python3
"""Unified low-light restoration metrics and visual panels.

This script is intentionally render-backend agnostic. It consumes rendered
images and the LOM-style low/high Blender transform folders, then writes the
same metrics and visual layout for Zip-NeRF, NGP adaptations, and baselines.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    from skimage.metrics import structural_similarity
except Exception:  # pragma: no cover
    structural_similarity = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--high_dir", required=True)
    parser.add_argument("--low_dir", required=True)
    parser.add_argument("--pred_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--method_name", default="")
    parser.add_argument("--checkpoint_dir", default="")
    parser.add_argument("--checkpoint_path", default="")
    parser.add_argument("--config_path", default="")
    parser.add_argument("--train_diag_dir", default="")
    parser.add_argument("--param_count", type=float, default=None)
    parser.add_argument("--pred_pattern", default="color_{idx:03d}.png")
    parser.add_argument("--low_pred_pattern", default="color_low_{idx:03d}.png")
    parser.add_argument("--phi_pattern", default="phi_{idx:03d}.png")
    parser.add_argument("--frames_file", default="transforms_test.json")
    parser.add_argument("--official_frames", default="")
    parser.add_argument("--compute_lpips", action="store_true")
    return parser.parse_args()


def read_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def save_rgb(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)).save(path)


def psnr(pred: np.ndarray, gt: np.ndarray) -> float:
    mse = float(np.mean((pred - gt) ** 2))
    return float("inf") if mse <= 0 else -10.0 * math.log10(mse)


def ssim(pred: np.ndarray, gt: np.ndarray) -> float | None:
    if structural_similarity is None:
        return None
    return float(structural_similarity(gt, pred, channel_axis=-1, data_range=1.0))


def err_x4(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    err = np.mean(np.abs(pred - gt), axis=-1, keepdims=True)
    return np.repeat(np.clip(err * 4.0, 0, 1), 3, axis=-1)


def label(img: Image.Image, text: str, height: int = 24) -> Image.Image:
    out = Image.new("RGB", (img.width, img.height + height), (255, 255, 255))
    out.paste(img, (0, height))
    draw = ImageDraw.Draw(out)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 13)
    except Exception:
        font = ImageFont.load_default()
    draw.text((6, 4), text, fill=(0, 0, 0), font=font)
    return out


def hstack(images: list[Image.Image]) -> Image.Image:
    out = Image.new("RGB", (sum(i.width for i in images), max(i.height for i in images)), (255, 255, 255))
    x = 0
    for img in images:
        out.paste(img, (x, 0))
        x += img.width
    return out


def vstack(images: list[Image.Image]) -> Image.Image:
    out = Image.new("RGB", (max(i.width for i in images), sum(i.height for i in images)), (255, 255, 255))
    y = 0
    for img in images:
        out.paste(img, (0, y))
        y += img.height
    return out


def center_crop(img: Image.Image, frac: float = 0.45) -> Image.Image:
    w, h = img.size
    cw, ch = int(w * frac), int(h * frac)
    left = max((w - cw) // 2, 0)
    top = max((h - ch) // 2, 0)
    return img.crop((left, top, left + cw, top + ch)).resize((w, h), Image.Resampling.BICUBIC)


def load_frames(high_dir: Path, frames_file: str, official_frames: str) -> list[dict[str, Any]]:
    frames = json.loads((high_dir / frames_file).read_text())["frames"]
    frames = [dict(f, eval_index=i) for i, f in enumerate(frames)]
    wanted = {s.strip() for s in official_frames.split(",") if s.strip()}
    if wanted:
        frames = [f for f in frames if Path(f["file_path"]).stem in wanted]
    return frames


def format_pattern(pattern: str, idx: int, stem: str) -> str:
    return pattern.format(idx=idx, stem=stem)


def get_train_time_seconds(train_diag_dir: str) -> float | None:
    if not train_diag_dir:
        return None
    diag = Path(train_diag_dir)
    try:
        start = datetime.fromisoformat((diag / "start_time.txt").read_text().strip())
        end = datetime.fromisoformat((diag / "end_time.txt").read_text().strip())
        return float((end - start).total_seconds())
    except Exception:
        return None


def maybe_lpips_fn(enabled: bool):
    if not enabled:
        return None
    try:
        import torch
        import lpips
    except Exception:
        return None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loss_fn = lpips.LPIPS(net="vgg").to(device).eval()

    def compute(pred: np.ndarray, gt: np.ndarray) -> float:
        with torch.no_grad():
            pred_t = torch.from_numpy(pred).permute(2, 0, 1).unsqueeze(0).to(device) * 2 - 1
            gt_t = torch.from_numpy(gt).permute(2, 0, 1).unsqueeze(0).to(device) * 2 - 1
            return float(loss_fn(pred_t, gt_t).item())

    return compute


def mean_or_none(rows: list[dict[str, Any]], key: str) -> float | None:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(vals)) if vals else None


def main() -> None:
    args = parse_args()
    high_dir = Path(args.high_dir)
    low_dir = Path(args.low_dir)
    pred_dir = Path(args.pred_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = load_frames(high_dir, args.frames_file, args.official_frames)
    lpips_fn = maybe_lpips_fn(args.compute_lpips)
    rows = []
    panels = []

    for out_idx, frame in enumerate(frames):
        stem = Path(frame["file_path"]).stem
        eval_idx = int(frame.get("eval_index", out_idx))
        high_gt_path = high_dir / f"{frame['file_path']}.png"
        low_input_path = low_dir / f"{frame['file_path']}.png"
        bright_pred_path = pred_dir / format_pattern(args.pred_pattern, eval_idx, stem)
        low_pred_path = pred_dir / format_pattern(args.low_pred_pattern, eval_idx, stem)
        phi_path = pred_dir / format_pattern(args.phi_pattern, eval_idx, stem)
        view_dir = out_dir / "views" / f"view_{out_idx:03d}_{stem}"

        row: dict[str, Any] = {
            "index": out_idx,
            "eval_index": eval_idx,
            "stem": stem,
            "low_input_path": str(low_input_path),
            "high_gt_path": str(high_gt_path),
            "bright_pred_path": str(bright_pred_path),
            "low_pred_path": str(low_pred_path),
            "phi_path": str(phi_path),
            "bright_pred_exists": bright_pred_path.exists(),
            "low_pred_exists": low_pred_path.exists(),
            "phi_exists": phi_path.exists(),
        }
        if not bright_pred_path.exists():
            rows.append(row)
            continue

        low_input = read_rgb(low_input_path)
        high_gt = read_rgb(high_gt_path)
        bright_pred = read_rgb(bright_pred_path)
        low_pred = read_rgb(low_pred_path) if low_pred_path.exists() else np.zeros_like(bright_pred)
        phi = read_rgb(phi_path) if phi_path.exists() else np.zeros_like(bright_pred)
        error = err_x4(bright_pred, high_gt)

        save_rgb(view_dir / "input_low.png", low_input)
        save_rgb(view_dir / "pred_bright.png", bright_pred)
        save_rgb(view_dir / "gt_bright.png", high_gt)
        save_rgb(view_dir / "pred_low_branch.png", low_pred)
        save_rgb(view_dir / "phi.png", phi)
        save_rgb(view_dir / "error_bright_x4.png", error)

        crop_panel = hstack([
            label(center_crop(Image.open(low_input_path).convert("RGB")), f"low crop {stem}"),
            label(center_crop(Image.open(bright_pred_path).convert("RGB")), "pred bright crop"),
            label(center_crop(Image.open(high_gt_path).convert("RGB")), "GT bright crop"),
            label(center_crop(Image.open(view_dir / "error_bright_x4.png").convert("RGB")), "|err| crop x4"),
        ])
        crop_panel.save(view_dir / "crop_panel.png")

        row.update({
            "psnr_bright_vs_high": psnr(bright_pred, high_gt),
            "ssim_bright_vs_high": ssim(bright_pred, high_gt),
            "lpips_bright_vs_high": lpips_fn(bright_pred, high_gt) if lpips_fn else None,
            "psnr_low_branch_vs_low": psnr(low_pred, low_input) if low_pred_path.exists() else None,
            "ssim_low_branch_vs_low": ssim(low_pred, low_input) if low_pred_path.exists() else None,
            "lpips_low_branch_vs_low": lpips_fn(low_pred, low_input) if lpips_fn and low_pred_path.exists() else None,
            "low_input_mean": float(low_input.mean()),
            "bright_pred_mean": float(bright_pred.mean()),
            "high_gt_mean": float(high_gt.mean()),
            "low_pred_mean": float(low_pred.mean()) if low_pred_path.exists() else None,
            "phi_mean": float(phi.mean()) if phi_path.exists() else None,
            "phi_std": float(phi.std()) if phi_path.exists() else None,
            "brightness_ratio_bright_to_high": float(bright_pred.mean() / max(high_gt.mean(), 1e-8)),
        })
        side = hstack([
            label(Image.open(low_input_path).convert("RGB"), f"input low {stem}"),
            label(Image.open(bright_pred_path).convert("RGB"), "pred bright"),
            label(Image.open(high_gt_path).convert("RGB"), "GT bright"),
            label(Image.open(phi_path).convert("RGB"), "phi") if phi_path.exists() else label(Image.fromarray(np.zeros_like((bright_pred * 255).astype(np.uint8))), "phi missing"),
            label(Image.open(view_dir / "error_bright_x4.png").convert("RGB"), "|err| x4"),
        ])
        side.save(view_dir / "side_by_side.png")
        panels.append(side)
        rows.append(row)

    fieldnames = sorted({k for row in rows for k in row})
    csv_path = out_dir / "metrics_per_view.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    if panels:
        vstack(panels).save(out_dir / "contact_sheet.png")

    mean_keys = [
        "psnr_bright_vs_high",
        "ssim_bright_vs_high",
        "lpips_bright_vs_high",
        "psnr_low_branch_vs_low",
        "ssim_low_branch_vs_low",
        "lpips_low_branch_vs_low",
        "low_input_mean",
        "bright_pred_mean",
        "high_gt_mean",
        "low_pred_mean",
        "phi_mean",
        "phi_std",
        "brightness_ratio_bright_to_high",
    ]
    train_time_seconds = get_train_time_seconds(args.train_diag_dir)
    summary = {
        "experiment": args.experiment,
        "method_name": args.method_name or args.experiment,
        "high_dir": str(high_dir),
        "low_dir": str(low_dir),
        "pred_dir": str(pred_dir),
        "output_dir": str(out_dir),
        "checkpoint_dir": args.checkpoint_dir,
        "checkpoint_path": args.checkpoint_path,
        "config_path": args.config_path,
        "train_diag_dir": args.train_diag_dir,
        "param_count": args.param_count,
        "train_time_seconds": train_time_seconds,
        "train_time_minutes": train_time_seconds / 60.0 if train_time_seconds is not None else None,
        "num_test_frames": len(frames),
        "num_pred_frames": sum(1 for r in rows if r.get("bright_pred_exists")),
        "metrics_per_view_csv": str(csv_path),
        "contact_sheet": str(out_dir / "contact_sheet.png"),
        "mean": {key: mean_or_none(rows, key) for key in mean_keys},
        "per_view": rows,
    }
    (out_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md = [
        f"# {args.experiment}",
        "",
        f"- method: `{summary['method_name']}`",
        f"- test frames with predictions: {summary['num_pred_frames']} / {summary['num_test_frames']}",
        f"- train time minutes: {summary['train_time_minutes']}",
        f"- params: {args.param_count}",
        f"- contact sheet: `{out_dir / 'contact_sheet.png'}`",
    ]
    for key, val in summary["mean"].items():
        if val is not None:
            md.append(f"- {key}: {val:.6f}")
    (out_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(out_dir / "metrics_summary.json")


if __name__ == "__main__":
    main()
