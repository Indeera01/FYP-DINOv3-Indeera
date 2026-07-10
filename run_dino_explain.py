#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_dino_explain.py

On-demand DINOv3 explainability for a single video.

Steps
-----
1. Copy the video into a temporary DEMO folder.
2. Run predict_backend.py (appearance venv) to extract per-frame DINOv3
   embeddings and the temporal-occlusion curve.
3. Pass the saved .npy embeddings to ExplainabilityToolkit.explain()
   which produces a temporal importance curve PNG + JSON.
4. Write a compact result.json suitable for the Fusion Models frontend.

CLI
---
python run_dino_explain.py \\
    --video      /path/to/video.mp4 \\
    --model-path temporal_cnn_dino_125.pth \\
    --output-dir /path/to/output \\
    --output-json /path/to/result.json
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

_HERE          = Path(__file__).resolve().parent
_PREDICT_BACKEND = _HERE / "predict_backend.py"
_DEFAULT_MODEL   = _HERE / "temporal_cnn_dino_125.pth"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fail(message: str, output_json: Optional[str]) -> None:
    payload = json.dumps({"error": message})
    if output_json:
        Path(output_json).parent.mkdir(parents=True, exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as fh:
            fh.write(payload)
    else:
        print(payload, file=sys.stderr)
    sys.exit(1)


def _resolve_frame_dir(demo_dir: Path, emb_path: Path) -> Optional[Path]:
    """Locate preprocessed frames produced by predict_backend.py."""
    frames_root = demo_dir / "preprocessed_frames-backend"
    candidate = frames_root / emb_path.stem
    if candidate.is_dir():
        return candidate

    if frames_root.is_dir():
        subdirs = sorted(p for p in frames_root.iterdir() if p.is_dir())
        if len(subdirs) == 1:
            return subdirs[0]

    return None


def _json_safe(obj):
    if isinstance(obj, (float, int, str, bool)) or obj is None:
        return obj
    if isinstance(obj, (list, tuple)):
        return [_json_safe(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    try:
        import numpy as np
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except ImportError:
        pass
    return str(obj)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="DINOv3 on-demand explainability for a single video"
    )
    parser.add_argument("--video",       required=True,
                        help="Path to the input video file")
    parser.add_argument("--model-path",  default=str(_DEFAULT_MODEL),
                        help="Temporal-head checkpoint (.pth)")
    parser.add_argument("--output-dir",  required=True,
                        help="Directory to write the explanation PNG + thumbnails")
    parser.add_argument("--output-json", default=None,
                        help="Path to write result JSON (printed to stdout if omitted)")
    args = parser.parse_args()

    video_path = Path(args.video).resolve()
    model_path = Path(args.model_path).resolve()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    video_stem = video_path.stem

    # ── Validate inputs ──
    if not video_path.exists():
        _fail(f"Video not found: {video_path}", args.output_json)
    if not model_path.exists():
        _fail(f"Model checkpoint not found: {model_path}", args.output_json)
    if not _PREDICT_BACKEND.exists():
        _fail(f"predict_backend.py not found: {_PREDICT_BACKEND}", args.output_json)

    with tempfile.TemporaryDirectory(prefix="dino_explain_") as tmp:
        tmp_path = Path(tmp)
        demo_dir = tmp_path / "demo"
        demo_dir.mkdir()

        # Put the video in a folder — predict_backend scans the whole folder
        shutil.copy2(str(video_path), str(demo_dir / video_path.name))

        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"

        print(f"[run_dino_explain] Running predict_backend.py for: {video_path.name}")
        ret = subprocess.run(
            [sys.executable, str(_PREDICT_BACKEND),
             "--video-folder", str(demo_dir),
             "--model-path",   str(model_path)],
            cwd=str(_HERE),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=900,
        )

        if ret.returncode != 0:
            _fail(
                f"predict_backend.py failed (rc={ret.returncode}): "
                + ret.stderr.strip()[-600:],
                args.output_json,
            )

        # Embeddings land in demo_dir/embeddings-backend/<key>.npy
        emb_folder = demo_dir / "embeddings-backend"
        if not emb_folder.exists():
            _fail("Embeddings folder not produced by predict_backend.py", args.output_json)

        # Filter out the occlusion .npy curves (they end with _temporal_occlusion.npy)
        emb_files = sorted(
            f for f in emb_folder.glob("*.npy")
            if not f.name.endswith("_temporal_occlusion.npy")
        )
        if not emb_files:
            _fail("No embedding .npy files found after predict_backend.py run", args.output_json)

        emb_path = emb_files[0]  # single-video run → single embedding file
        frame_dir = _resolve_frame_dir(demo_dir, emb_path)
        if frame_dir is None:
            print("[run_dino_explain] Warning: preprocessed frames not found; "
                  "plot will omit top-k thumbnails.")

        # ── Run ExplainabilityToolkit ──
        print(f"[run_dino_explain] Running ExplainabilityToolkit on: {emb_path.name}")
        sys.path.insert(0, str(_HERE))
        from explainability_toolkit import ExplainabilityToolkit  # noqa: PLC0415

        toolkit = ExplainabilityToolkit(model_path=str(model_path))
        result  = toolkit.explain(
            embeddings_path=str(emb_path),
            method="both",
            top_k=5,
            frame_dir=str(frame_dir) if frame_dir else None,
            output_dir=str(output_dir),
            video_name=video_stem,
            cleanup_frames=False,
        )

    # ── Build compact output JSON ──
    explanation = result.get("explanation", {})
    plot_path   = explanation.get("plot_path", "")
    plot_filename = Path(plot_path).name if plot_path else None

    output = {
        "modality":         "dino",
        "video_name":       result.get("video_name", video_stem),
        "prediction":       result.get("prediction", {}),
        "top_k_frames":     explanation.get("top_k_frame_indices", []),
        "top_k_timestamps": explanation.get("top_k_timestamps_sec", []),
        "top_k_scores":     explanation.get("top_k_scores", []),
        "frame_scores":     explanation.get("frame_scores_normalized", []),
        "num_frames":       explanation.get("num_frames", 0),
        "method":           explanation.get("method", ""),
        "plot_filename":    plot_filename,
        "disclaimer":       result.get("disclaimer", ""),
    }

    json_str = json.dumps(output, indent=2, default=_json_safe)
    print(f"[run_dino_explain] Done. Plot: {plot_filename}")

    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as fh:
            fh.write(json_str)
    else:
        print(json_str)


if __name__ == "__main__":
    main()
