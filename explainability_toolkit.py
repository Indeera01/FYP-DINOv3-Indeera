#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Explainability Toolkit for Deepfake Detection
==============================================
Wraps a trained temporal head (CNN or Transformer) and produces:

  1. A human-readable prediction summary with probability + confidence band.
  2. Per-frame temporal importance scores via two methods:
       - occlusion  : zero out each frame embedding, measure logit drop
       - gradient   : backprop from predicted-class logit; use |dL/dEmb| per frame
       - both       : average of min-max-normalised scores from both methods
  3. A matplotlib figure (dark-themed):
       - Temporal importance curve with top-k frames annotated
       - Thumbnail strip of the top-k key frames (when frame images are available)
       - Prediction summary panel with probability bar and confidence band
  4. A structured JSON file for downstream use.

Usage as a module
-----------------
    from explainability_toolkit import ExplainabilityToolkit

    toolkit = ExplainabilityToolkit(model_path="temporal_cnn_dino_125.pth")
    result  = toolkit.explain(
        embeddings_path="logits-output/.temp/embeddings/my_video.npy",
        method="both",
        top_k=5,
        frame_dir="logits-output/.temp/preprocessed_frames/my_video",
        output_dir="explanations",
    )

Usage as a CLI script
---------------------
    python explainability_toolkit.py \\
        --model-path temporal_cnn_dino_125.pth \\
        --embeddings  logits-output/.temp/embeddings/my_video.npy \\
        --frame-dir   logits-output/.temp/preprocessed_frames/my_video \\
        --method both --top-k 5 --output-dir explanations

Notes
-----
- Model architecture is auto-detected from checkpoint keys by default.
- Frame images are copied to explanations/thumbnails/<video_name>/ before the
  source frame directory is cleaned up (pass --no-cleanup to keep originals).
- Disclaimer text is always included; scores are approximations, not ground truth.
"""

import os
import sys
import json
import shutil
import argparse
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — safe for servers / scripts
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from PIL import Image

# ---------------------------------------------------------------------------
# Model definitions — must match extract_logits.py / train_temporal_cnn.py
# ---------------------------------------------------------------------------

DEFAULT_NUM_FRAMES            = 125
DEFAULT_EMB_DIM               = 384
DEFAULT_DROPOUT               = 0.3
DEFAULT_MODEL_TYPE            = "transformer"
DEFAULT_TRANSFORMER_HEADS     = 8
DEFAULT_TRANSFORMER_LAYERS    = 2
DEFAULT_TRANSFORMER_FFN_DIM   = 512
DEFAULT_TRANSFORMER_ATTN_DROP = 0.1
DEFAULT_DURATION              = 5.0   # seconds per clip
DEFAULT_TOP_K                 = 5


class TemporalCNN(nn.Module):
    def __init__(self, emb_dim=DEFAULT_EMB_DIM, num_classes=2,
                 dropout=DEFAULT_DROPOUT):
        super().__init__()
        self.branch3 = nn.Sequential(
            nn.Conv1d(emb_dim, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128), nn.ReLU(),
        )
        self.branch5 = nn.Sequential(
            nn.Conv1d(emb_dim, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128), nn.ReLU(),
        )
        self.branch7 = nn.Sequential(
            nn.Conv1d(emb_dim, 128, kernel_size=7, padding=3),
            nn.BatchNorm1d(128), nn.ReLU(),
        )
        self.merge = nn.Sequential(
            nn.Conv1d(128 * 3, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = x.transpose(1, 2)
        x = torch.cat([self.branch3(x), self.branch5(x), self.branch7(x)], dim=1)
        x = self.merge(x).squeeze(-1)
        return self.classifier(x)


class TemporalTransformer(nn.Module):
    def __init__(self, emb_dim=DEFAULT_EMB_DIM, num_classes=2,
                 num_heads=DEFAULT_TRANSFORMER_HEADS,
                 num_layers=DEFAULT_TRANSFORMER_LAYERS,
                 dim_feedforward=DEFAULT_TRANSFORMER_FFN_DIM,
                 attn_dropout=DEFAULT_TRANSFORMER_ATTN_DROP,
                 classifier_dropout=DEFAULT_DROPOUT,
                 max_frames=DEFAULT_NUM_FRAMES):
        super().__init__()
        self.cls_token    = nn.Parameter(torch.randn(1, 1, emb_dim) * 0.02)
        self.pos_embedding = nn.Parameter(torch.randn(1, max_frames, emb_dim) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=emb_dim, nhead=num_heads,
            dim_feedforward=dim_feedforward, dropout=attn_dropout,
            batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(emb_dim)
        self.classifier = nn.Sequential(
            nn.Dropout(classifier_dropout),
            nn.Linear(emb_dim, num_classes),
        )

    def forward(self, x):
        B = x.size(0)
        x = x + self.pos_embedding
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = self.transformer(x)
        x = self.norm(x[:, 0])
        return self.classifier(x)


def _build_model(emb_dim: int = DEFAULT_EMB_DIM,
                 model_type: str = DEFAULT_MODEL_TYPE) -> nn.Module:
    if model_type == "transformer":
        return TemporalTransformer(emb_dim=emb_dim)
    return TemporalCNN(emb_dim=emb_dim)


def _detect_model_type(state_dict: dict) -> str:
    """Infer model architecture from checkpoint parameter names."""
    if any("branch3" in k for k in state_dict):
        return "cnn"
    return "transformer"


# ---------------------------------------------------------------------------
# Prediction helpers
# ---------------------------------------------------------------------------

_CLASS_NAMES = {0: "Real", 1: "Generated (Deepfake)"}
_CLASS_SHORT  = {0: "real", 1: "generated"}


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max()
    exp     = np.exp(shifted)
    return exp / exp.sum()


def _confidence_band(prob: float) -> str:
    if prob >= 0.80:
        return "High"
    if prob >= 0.60:
        return "Moderate"
    return "Low"


def _logits_to_prediction(logits: np.ndarray) -> dict:
    """Convert raw 2-class logits to a structured, user-readable prediction dict."""
    probs      = _softmax(logits)
    pred_class = int(np.argmax(probs))
    pred_prob  = float(probs[pred_class])
    band       = _confidence_band(pred_prob)

    return {
        "predicted_class":   pred_class,
        "predicted_label":   _CLASS_NAMES[pred_class],
        "predicted_short":   _CLASS_SHORT[pred_class],
        "probability":       pred_prob,
        "probability_pct":   f"{pred_prob * 100:.1f}%",
        "confidence_band":   band,
        "summary":           f"{band} confidence — {_CLASS_NAMES[pred_class]}",
        "prob_real":         float(probs[0]),
        "prob_generated":    float(probs[1]),
        "logit_real":        float(logits[0]),
        "logit_generated":   float(logits[1]),
    }


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _minmax_normalize(arr: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """Min-max normalise to [0, 1]; returns zeros for constant arrays."""
    lo, hi = arr.min(), arr.max()
    if (hi - lo) < eps:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - lo) / (hi - lo)).astype(np.float32)


def _style_axes(ax, grid: bool = True):
    """Apply consistent dark-theme styling to an axes object."""
    ax.set_facecolor("#1c1c1c")
    ax.tick_params(colors="#aaaaaa", labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#3a3a3a")
    ax.xaxis.label.set_color("#cccccc")
    ax.yaxis.label.set_color("#cccccc")
    ax.title.set_color("#ffffff")
    if grid:
        ax.grid(True, color="#2e2e2e", linewidth=0.6, alpha=0.8)


# ---------------------------------------------------------------------------
# ExplainabilityToolkit
# ---------------------------------------------------------------------------

class ExplainabilityToolkit:
    """
    Per-frame explainability for a trained temporal deepfake detection head.

    Parameters
    ----------
    model_path : str
        Path to a .pth checkpoint produced by train_temporal_cnn.py.
    model_type : str
        "transformer", "cnn", or "auto" (auto-detects from checkpoint keys).
    num_frames : int
        Number of frames the model expects (must match training).
    emb_dim : int
        Embedding dimension (must match training).
    device : torch.device or None
        Compute device. Auto-selects CUDA when available if None.
    duration : float
        Duration of each clip in seconds; used to map frame index → timestamp.
    """

    def __init__(self,
                 model_path: str,
                 model_type: str = "auto",
                 num_frames: int = DEFAULT_NUM_FRAMES,
                 emb_dim:    int = DEFAULT_EMB_DIM,
                 device=None,
                 duration:   float = DEFAULT_DURATION):
        self.num_frames = num_frames
        self.emb_dim    = emb_dim
        self.duration   = duration
        self.device     = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        state_dict = torch.load(model_path, map_location=self.device)

        if model_type == "auto":
            model_type = _detect_model_type(state_dict)
            print(f"Auto-detected model architecture: {model_type}")

        self.model_type = model_type
        self.model = _build_model(emb_dim=emb_dim, model_type=model_type).to(self.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()
        print(f"Model loaded  ->  {model_path}  ({self.device})")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_embeddings(self, path: str) -> np.ndarray:
        """Load .npy embeddings and pad/truncate to self.num_frames."""
        emb = np.load(path)
        if emb.ndim != 2 or emb.shape[1] != self.emb_dim:
            raise ValueError(
                f"Unexpected embedding shape {emb.shape}. "
                f"Expected (*, {self.emb_dim})."
            )
        n = emb.shape[0]
        if n < self.num_frames:
            pad = np.zeros((self.num_frames - n, self.emb_dim), dtype=emb.dtype)
            emb = np.concatenate([emb, pad], axis=0)
        elif n > self.num_frames:
            emb = emb[:self.num_frames]
        return emb  # (T, D)

    def _to_tensor(self, emb: np.ndarray) -> torch.Tensor:
        return torch.tensor(emb, dtype=torch.float32).unsqueeze(0).to(self.device)

    def _forward_np(self, emb_np: np.ndarray) -> np.ndarray:
        """Run a forward pass and return logits as numpy (2,)."""
        with torch.no_grad():
            logits = self.model(self._to_tensor(emb_np))
        return logits.squeeze(0).cpu().numpy()

    def _frame_to_sec(self, idx: int) -> float:
        return (idx / self.num_frames) * self.duration

    # ------------------------------------------------------------------
    # Explanation methods
    # ------------------------------------------------------------------

    def compute_occlusion_scores(self, embeddings_path: str):
        """
        Occlusion-based per-frame importance.

        For each frame t, replace its embedding vector with zeros and measure
        the drop in the predicted-class logit relative to the baseline.

            score[t] = baseline_logit[pred] − masked_logit[pred]

        Higher score → that frame pushed the model toward the prediction more.

        Returns
        -------
        scores : np.ndarray, shape (T,)   — raw (unnormalised)
        logits : np.ndarray, shape (2,)   — baseline logits
        """
        emb_np     = self._load_embeddings(embeddings_path)
        logits_base = self._forward_np(emb_np)
        pred_class  = int(np.argmax(logits_base))
        baseline    = float(logits_base[pred_class])

        scores = np.zeros(self.num_frames, dtype=np.float32)
        for t in range(self.num_frames):
            masked = emb_np.copy()
            masked[t] = 0.0
            logits_m  = self._forward_np(masked)
            scores[t] = baseline - float(logits_m[pred_class])

        return scores, logits_base

    def compute_gradient_scores(self, embeddings_path: str):
        """
        Gradient-based per-frame importance.

        Enables gradients on the input tensor, runs a forward pass, and
        backpropagates from the predicted-class logit. The mean absolute
        gradient across the embedding dimension gives a scalar importance
        score per frame:

            score[t] = mean( |∂L/∂emb[t,:]| )

        Returns
        -------
        scores : np.ndarray, shape (T,)   — raw (unnormalised)
        logits : np.ndarray, shape (2,)   — predicted logits
        """
        emb_np = self._load_embeddings(embeddings_path)
        x = torch.tensor(emb_np, dtype=torch.float32).unsqueeze(0).to(self.device)
        x.requires_grad_(True)

        logits     = self.model(x)
        logits_np  = logits.detach().squeeze(0).cpu().numpy()
        pred_class = int(np.argmax(logits_np))

        self.model.zero_grad()
        logits[0, pred_class].backward()

        grads  = x.grad.squeeze(0).cpu().numpy()              # (T, D)
        scores = np.abs(grads).mean(axis=1).astype(np.float32)  # (T,)

        return scores, logits_np

    # ------------------------------------------------------------------
    # Top-level API
    # ------------------------------------------------------------------

    def explain(self,
                embeddings_path: str,
                method:          str   = "both",
                top_k:           int   = DEFAULT_TOP_K,
                frame_dir:       str   = None,
                output_dir:      str   = "explanations",
                video_name:      str   = None,
                cleanup_frames:  bool  = True) -> dict:
        """
        Generate a full explanation for one video.

        Parameters
        ----------
        embeddings_path : str
            Path to the .npy DINOv3 embeddings file for this video.
        method : str
            "occlusion", "gradient", or "both" (averaged normalised scores).
        top_k : int
            Number of highest-importance frames to highlight.
        frame_dir : str or None
            Path to the folder containing frame_*.png images for this video.
            Thumbnails of the top-k frames are copied to
            <output_dir>/thumbnails/<video_name>/ before (optionally) deleting
            the source folder.
        output_dir : str
            Destination folder for the JSON and plot.
        video_name : str or None
            Display name; inferred from the embeddings filename if None.
        cleanup_frames : bool
            If True (default), delete frame_dir after extracting thumbnails.

        Returns
        -------
        result : dict
            Full explanation including prediction summary, frame scores,
            top-k indices/timestamps, thumbnail paths, and plot path.
        """
        if video_name is None:
            video_name = Path(embeddings_path).stem

        os.makedirs(output_dir, exist_ok=True)

        # --- Run chosen method(s) ---
        if method == "occlusion":
            scores, logits = self.compute_occlusion_scores(embeddings_path)
            method_label   = "Occlusion"
        elif method == "gradient":
            scores, logits = self.compute_gradient_scores(embeddings_path)
            method_label   = "Gradient"
        elif method == "both":
            occ_scores, logits = self.compute_occlusion_scores(embeddings_path)
            grd_scores, _      = self.compute_gradient_scores(embeddings_path)
            scores       = (_minmax_normalize(occ_scores) +
                            _minmax_normalize(grd_scores)) / 2.0
            method_label = "Occlusion + Gradient (averaged)"
        else:
            raise ValueError(
                f"method must be 'occlusion', 'gradient', or 'both'. Got: '{method}'"
            )

        prediction  = _logits_to_prediction(logits)
        scores_norm = _minmax_normalize(scores)

        # --- Top-k frame indices ---
        top_k_actual     = min(top_k, self.num_frames)
        top_k_indices    = np.argsort(scores_norm)[::-1][:top_k_actual].tolist()
        top_k_timestamps = [round(self._frame_to_sec(i), 3) for i in top_k_indices]
        top_k_scores     = [round(float(scores_norm[i]), 4) for i in top_k_indices]

        # --- Extract and persist thumbnails ---
        saved_thumbnails = []
        if frame_dir and os.path.isdir(frame_dir):
            thumb_dir = os.path.join(output_dir, "thumbnails", video_name)
            os.makedirs(thumb_dir, exist_ok=True)
            for idx in top_k_indices:
                src = os.path.join(frame_dir, f"frame_{idx:04d}.png")
                if os.path.exists(src):
                    dst = os.path.join(thumb_dir, f"frame_{idx:04d}.png")
                    shutil.copy2(src, dst)
                    saved_thumbnails.append(dst)

            if cleanup_frames:
                try:
                    shutil.rmtree(frame_dir)
                    print(f"Cleaned up temporary frames: {frame_dir}")
                except Exception as exc:
                    print(f"Warning: could not clean up {frame_dir}: {exc}")

        # --- Render and save the figure ---
        plot_path = os.path.join(output_dir, f"{video_name}_explanation.png")
        self._render_plot(
            video_name=video_name,
            scores_norm=scores_norm,
            top_k_indices=top_k_indices,
            top_k_timestamps=top_k_timestamps,
            thumbnail_paths=saved_thumbnails,
            prediction=prediction,
            method_label=method_label,
            output_path=plot_path,
        )

        # --- Assemble result ---
        result = {
            "video_name": video_name,
            "prediction": prediction,
            "explanation": {
                "method":                  method_label,
                "num_frames":              self.num_frames,
                "clip_duration_sec":       self.duration,
                "frame_scores_raw":        scores.tolist(),
                "frame_scores_normalized": scores_norm.tolist(),
                "top_k":                   top_k_actual,
                "top_k_frame_indices":     top_k_indices,
                "top_k_timestamps_sec":    top_k_timestamps,
                "top_k_scores":            top_k_scores,
                "thumbnails_saved":        saved_thumbnails,
                "plot_path":               plot_path,
            },
            "disclaimer": (
                "Frame importance scores are model-estimated approximations and are not "
                "verified evidence of manipulation. The model may focus on compression "
                "artefacts, lighting, or other low-level signals rather than visible "
                "forgery regions. Results should be interpreted alongside other signals."
            ),
        }

        json_path = os.path.join(output_dir, f"{video_name}_explanation.json")
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)

        _print_summary(video_name, prediction, top_k_indices, top_k_timestamps,
                       top_k_scores, plot_path, json_path)
        return result

    # ------------------------------------------------------------------
    # Figure rendering
    # ------------------------------------------------------------------

    def _render_plot(self, video_name, scores_norm, top_k_indices,
                     top_k_timestamps, thumbnail_paths, prediction,
                     method_label, output_path):
        has_thumbs = len(thumbnail_paths) > 0
        n_thumbs   = len(top_k_indices)
        pred_class = prediction["predicted_class"]

        # Colour scheme: red for generated, green for real
        accent     = "#e05252" if pred_class == 1 else "#52b052"
        bg_dark    = "#111111"
        bg_panel   = "#1c1c1c"

        # ---- Layout ----
        if has_thumbs:
            fig = plt.figure(figsize=(18, 12), facecolor=bg_dark)
            gs  = gridspec.GridSpec(
                3, 1, figure=fig,
                height_ratios=[3.5, 2.5, 1.0],
                hspace=0.50,
                left=0.06, right=0.97, top=0.92, bottom=0.04,
            )
        else:
            fig = plt.figure(figsize=(18, 7.5), facecolor=bg_dark)
            gs  = gridspec.GridSpec(
                2, 1, figure=fig,
                height_ratios=[4.5, 1.0],
                hspace=0.50,
                left=0.06, right=0.97, top=0.92, bottom=0.06,
            )

        ax_curve = fig.add_subplot(gs[0])

        # ---- 1. Temporal importance curve ----
        T      = len(scores_norm)
        times  = np.array([self._frame_to_sec(i) for i in range(T)])

        ax_curve.fill_between(times, scores_norm, alpha=0.20, color=accent)
        ax_curve.plot(times, scores_norm, color=accent, linewidth=1.8, alpha=0.95)

        for rank, idx in enumerate(top_k_indices):
            t = self._frame_to_sec(idx)
            s = float(scores_norm[idx])
            ax_curve.axvline(t, color="#ffffff", linewidth=0.9,
                             linestyle="--", alpha=0.40)
            ax_curve.scatter([t], [s], color="#ffffff", s=55, zorder=6,
                             edgecolors=accent, linewidths=1.2)
            ax_curve.text(t, s + 0.04, f"#{rank + 1}",
                          color="#ffffff", fontsize=7.5,
                          ha="center", va="bottom", fontweight="bold")

        ax_curve.set_xlim(0, self.duration)
        ax_curve.set_ylim(-0.05, 1.20)
        ax_curve.set_xlabel("Time  (seconds)", fontsize=10)
        ax_curve.set_ylabel("Importance Score  (normalised)", fontsize=10)
        ax_curve.set_title(
            f"Temporal Frame Importance  ·  {method_label}",
            fontsize=11, pad=10,
        )
        _style_axes(ax_curve)

        # ---- 2. Thumbnail strip ----
        if has_thumbs:
            ax_thumbs = fig.add_subplot(gs[1])
            ax_thumbs.axis("off")
            ax_thumbs.set_facecolor(bg_dark)

            thumb_gs = gridspec.GridSpecFromSubplotSpec(
                1, n_thumbs,
                subplot_spec=gs[1],
                wspace=0.08,
            )
            for rank, (idx, ts, score, img_path) in enumerate(
                    zip(top_k_indices, top_k_timestamps,
                        [float(scores_norm[i]) for i in top_k_indices],
                        thumbnail_paths)):
                ax_t = fig.add_subplot(thumb_gs[rank])
                try:
                    img = np.array(Image.open(img_path).convert("RGB"))
                    ax_t.imshow(img)
                except Exception:
                    ax_t.text(0.5, 0.5, f"Frame {idx}\n(image unavailable)",
                              ha="center", va="center", color="#888888",
                              transform=ax_t.transAxes, fontsize=8)

                ax_t.set_title(
                    f"#{rank + 1}  ·  Frame {idx}\n{ts:.2f} s  |  score {score:.3f}",
                    color="#dddddd", fontsize=8, pad=4,
                )
                ax_t.axis("off")
                ax_t.set_facecolor(bg_panel)
                # Accent border
                for spine in ax_t.spines.values():
                    spine.set_visible(True)
                    spine.set_edgecolor(accent)
                    spine.set_linewidth(2.0)

        # ---- 3. Summary / probability panel ----
        ax_info = fig.add_subplot(gs[-1])
        ax_info.set_facecolor(bg_panel)
        ax_info.set_xlim(0, 1)
        ax_info.set_ylim(0, 1)
        ax_info.axis("off")

        band_color = {"High": "#e05252", "Moderate": "#e08c40", "Low": "#7ab7e8"}
        accent_band = band_color.get(prediction["confidence_band"], "#aaaaaa")

        # Verdict text
        ax_info.text(
            0.50, 0.78,
            f"Verdict:  {prediction['predicted_label']}   ·   "
            f"{prediction['probability_pct']}   ·   "
            f"{prediction['confidence_band']} confidence",
            ha="center", va="center",
            fontsize=12, fontweight="bold", color=accent_band,
        )

        # Probability bar — data coords (xlim=[0,1], ylim=[0,1])
        p_real = prediction["prob_real"]
        p_gen  = prediction["prob_generated"]
        bar_y, bar_h, bar_x0 = 0.36, 0.24, 0.03
        bar_w = 0.94   # total bar width

        ax_info.barh(bar_y, p_real * bar_w, height=bar_h,
                     left=bar_x0, color="#52b052", align="center")
        ax_info.barh(bar_y, p_gen * bar_w, height=bar_h,
                     left=bar_x0 + p_real * bar_w, color="#e05252", align="center")

        if p_real > 0.12:
            ax_info.text(
                bar_x0 + (p_real * bar_w) / 2, bar_y,
                f"Real  {p_real * 100:.1f}%",
                ha="center", va="center",
                fontsize=9, color="white", fontweight="bold",
            )
        if p_gen > 0.12:
            ax_info.text(
                bar_x0 + p_real * bar_w + (p_gen * bar_w) / 2, bar_y,
                f"Generated  {p_gen * 100:.1f}%",
                ha="center", va="center",
                fontsize=9, color="white", fontweight="bold",
            )

        ax_info.text(
            0.50, 0.04,
            "⚠  Importance scores are model-estimated approximations, not verified evidence. "
            "Interpret results alongside other signals.",
            ha="center", va="bottom",
            fontsize=7.5, color="#666666", style="italic",
        )

        # ---- Global title ----
        fig.suptitle(
            f"Deepfake Detection  —  {video_name}",
            color="#ffffff", fontsize=14, fontweight="bold", y=0.97,
        )

        plt.savefig(output_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f"Plot saved  ->  {output_path}")


# ---------------------------------------------------------------------------
# Console summary helper
# ---------------------------------------------------------------------------

def _print_summary(video_name, prediction, top_k_indices, top_k_timestamps,
                   top_k_scores, plot_path, json_path):
    sep = "=" * 64
    print(f"\n{sep}")
    print(f"  EXPLANATION  --  {video_name}")
    print(sep)
    verdict = prediction['summary'].replace('\u2014', '--')
    print(f"  Verdict    : {verdict}")
    print(f"  Probability: Real {prediction['prob_real'] * 100:.1f}%  "
          f"|  Generated {prediction['prob_generated'] * 100:.1f}%")
    print()
    print(f"  Top-{len(top_k_indices)} key frames:")
    for rank, (idx, ts, sc) in enumerate(
            zip(top_k_indices, top_k_timestamps, top_k_scores)):
        print(f"    #{rank + 1:02d}  frame {idx:04d}  @  {ts:.2f}s  "
              f"(importance {sc:.4f})")
    print()
    print(f"  Plot  ->  {plot_path}")
    print(f"  JSON  ->  {json_path}")
    print(f"{sep}\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="explainability_toolkit.py",
        description=(
            "Generate per-frame explainability for a deepfake detection video.\n"
            "Produces a matplotlib figure and a JSON summary."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model-path",   required=True,
                   help="Path to trained .pth checkpoint.")
    p.add_argument("--embeddings",   required=True,
                   help="Path to .npy DINOv3 embeddings for the video to explain.")
    p.add_argument("--method",       default="both",
                   choices=["occlusion", "gradient", "both"],
                   help="Explanation method.")
    p.add_argument("--top-k",        type=int, default=DEFAULT_TOP_K,
                   help="Number of key frames to highlight.")
    p.add_argument("--frame-dir",    default=None,
                   help="Folder containing frame_*.png images (for thumbnails).")
    p.add_argument("--no-cleanup",   action="store_true",
                   help="Keep --frame-dir after thumbnail extraction.")
    p.add_argument("--output-dir",   default="explanations",
                   help="Folder to write the JSON and plot into.")
    p.add_argument("--video-name",   default=None,
                   help="Display name for the video (inferred from filename if omitted).")
    p.add_argument("--model-type",   default="auto",
                   choices=["auto", "transformer", "cnn"],
                   help="Temporal head architecture.")
    p.add_argument("--num-frames",   type=int, default=DEFAULT_NUM_FRAMES,
                   help="Frames the model expects.")
    p.add_argument("--emb-dim",      type=int, default=DEFAULT_EMB_DIM,
                   help="Embedding dimension.")
    p.add_argument("--duration",     type=float, default=DEFAULT_DURATION,
                   help="Clip duration in seconds (for timestamp labels).")
    p.add_argument("--device",       default="auto",
                   choices=["auto", "cuda", "cpu"],
                   help="Compute device.")
    return p


def main():
    args = _build_parser().parse_args()

    if not os.path.exists(args.model_path):
        print(f"Error: model checkpoint not found: {args.model_path}")
        sys.exit(1)
    if not os.path.exists(args.embeddings):
        print(f"Error: embeddings file not found: {args.embeddings}")
        sys.exit(1)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    toolkit = ExplainabilityToolkit(
        model_path=args.model_path,
        model_type=args.model_type,
        num_frames=args.num_frames,
        emb_dim=args.emb_dim,
        device=device,
        duration=args.duration,
    )

    toolkit.explain(
        embeddings_path=args.embeddings,
        method=args.method,
        top_k=args.top_k,
        frame_dir=args.frame_dir,
        output_dir=args.output_dir,
        video_name=args.video_name,
        cleanup_frames=not args.no_cleanup,
    )


if __name__ == "__main__":
    main()
