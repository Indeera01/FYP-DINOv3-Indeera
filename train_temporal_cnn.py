import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score
from sklearn.utils.class_weight import compute_class_weight

# -------------------------------
# Configuration
# -------------------------------
TRAIN_FOLDER = "embeddings-train"
VAL_FOLDER = "embeddings-validation"
BATCH_SIZE = 8
EPOCHS = 25
LR = 1e-4
WEIGHT_DECAY = 1e-4
DROPOUT = 0.3
LABEL_SMOOTHING = 0.1
MIXUP_ALPHA = 0.2
NOISE_STD = 0.01
FRAME_DROPOUT_P = 0.15
EARLY_STOP_PATIENCE = 7
NUM_FRAMES = 125
EMB_DIM = 384
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Model architecture — "transformer" (default) or "cnn" (multi-scale CNN)
MODEL_TYPE = "transformer"

# Transformer head hyperparameters (used when MODEL_TYPE = "transformer")
TRANSFORMER_HEADS = 8      # attention heads; EMB_DIM must be divisible by this
TRANSFORMER_LAYERS = 2     # number of stacked TransformerEncoderLayer blocks
TRANSFORMER_FFN_DIM = 512  # feed-forward hidden dimension inside each layer
TRANSFORMER_ATTN_DROPOUT = 0.1

print("=" * 60)
print("🚀 Temporal CNN Training for Deepfake Detection")
print("=" * 60)
print(f"📁 Training folder: {TRAIN_FOLDER}")
print(f"📁 Validation folder: {VAL_FOLDER}")
print(f"🖥️  Device: {DEVICE}")
print(f"📊 Batch size: {BATCH_SIZE}, Epochs: {EPOCHS}, LR: {LR}, Weight decay: {WEIGHT_DECAY}")
print(f"🎬 Expected frames per video: {NUM_FRAMES}, Embedding dim: {EMB_DIM}")
print(f"🛡️  Regularization: dropout={DROPOUT}, label_smoothing={LABEL_SMOOTHING}, class-weighted loss")
print(f"🔀 Augmentation: noise_std={NOISE_STD}, frame_dropout={FRAME_DROPOUT_P}, mixup_alpha={MIXUP_ALPHA}")
print(f"⏹️  Early stopping patience: {EARLY_STOP_PATIENCE} epochs")
if MODEL_TYPE == "transformer":
    print(f"🤖 Model: Transformer | heads={TRANSFORMER_HEADS}, layers={TRANSFORMER_LAYERS}, ffn={TRANSFORMER_FFN_DIM}")
else:
    print(f"🤖 Model: Multi-scale CNN | branches=3 (k=3,5,7)")
print("=" * 60)

# -------------------------------
# Dataset
# -------------------------------
class EmbeddingDataset(Dataset):
    def __init__(self, folder, augment=False):
        self.files = [f for f in os.listdir(folder) if f.endswith(".npy")]
        self.paths = [os.path.join(folder, f) for f in self.files]
        self.labels = [1 if "generated" in f else 0 for f in self.files]
        self.augment = augment

        print(f"📂 Found {len(self.files)} embedding files {'[augmented]' if augment else ''}")
        print(f"   Real videos: {self.labels.count(0)}")
        print(f"   Generated videos: {self.labels.count(1)}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        x = np.load(self.paths[idx])  # Shape: (NUM_FRAMES, EMB_DIM)

        # Validate shape (preprocess_videos.py ensures exactly NUM_FRAMES frames)
        if x.shape != (NUM_FRAMES, EMB_DIM):
            raise ValueError(
                f"Expected shape ({NUM_FRAMES}, {EMB_DIM}), got {x.shape} in {self.files[idx]}"
            )

        x = torch.tensor(x, dtype=torch.float32)

        if self.augment:
            # Gaussian noise — simulates DINOv3 encoder distribution shift
            x = x + torch.randn_like(x) * NOISE_STD
            # Temporal frame dropout — zero out ~FRAME_DROPOUT_P of the frame slots
            keep = torch.rand(NUM_FRAMES) > FRAME_DROPOUT_P
            x = x * keep.unsqueeze(-1)

        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y


# -------------------------------
# Temporal CNN Model
# -------------------------------
class TemporalCNN(nn.Module):
    def __init__(self, emb_dim=EMB_DIM, num_classes=2, dropout=DROPOUT):
        super().__init__()

        # Three parallel temporal convolution branches — short / mid / long patterns
        self.branch3 = nn.Sequential(
            nn.Conv1d(emb_dim, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
        )
        self.branch5 = nn.Sequential(
            nn.Conv1d(emb_dim, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
        )
        self.branch7 = nn.Sequential(
            nn.Conv1d(emb_dim, 128, kernel_size=7, padding=3),
            nn.BatchNorm1d(128),
            nn.ReLU(),
        )

        # Fuse concatenated branch outputs (128*3 = 384 channels)
        self.merge = nn.Sequential(
            nn.Conv1d(128 * 3, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        # x: (B, T, D) → (B, D, T)
        x = x.transpose(1, 2)
        x = torch.cat([self.branch3(x), self.branch5(x), self.branch7(x)], dim=1)
        x = self.merge(x).squeeze(-1)
        return self.classifier(x)


# -------------------------------
# Transformer Temporal Head
# -------------------------------
class TemporalTransformer(nn.Module):
    """Multi-head self-attention over the frame-embedding sequence.

    A learnable CLS token is prepended and its output feeds the classifier.
    Learnable positional encodings are added to the frame embeddings.
    Uses pre-norm (norm_first=True) for more stable training.
    """

    def __init__(self, emb_dim=EMB_DIM, num_classes=2,
                 num_heads=TRANSFORMER_HEADS, num_layers=TRANSFORMER_LAYERS,
                 dim_feedforward=TRANSFORMER_FFN_DIM,
                 attn_dropout=TRANSFORMER_ATTN_DROPOUT,
                 classifier_dropout=DROPOUT, max_frames=NUM_FRAMES):
        super().__init__()

        self.cls_token = nn.Parameter(torch.randn(1, 1, emb_dim) * 0.02)
        self.pos_embedding = nn.Parameter(torch.randn(1, max_frames, emb_dim) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=emb_dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=attn_dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(emb_dim)

        self.classifier = nn.Sequential(
            nn.Dropout(classifier_dropout),
            nn.Linear(emb_dim, num_classes),
        )

    def forward(self, x):
        # x: (B, T, D)
        B = x.size(0)
        x = x + self.pos_embedding                         # (B, T, D)
        cls_tokens = self.cls_token.expand(B, -1, -1)      # (B, 1, D)
        x = torch.cat([cls_tokens, x], dim=1)              # (B, T+1, D)
        x = self.transformer(x)
        x = self.norm(x[:, 0])                             # CLS output: (B, D)
        return self.classifier(x)


def build_model(emb_dim: int = EMB_DIM) -> nn.Module:
    """Instantiate the temporal head selected by MODEL_TYPE."""
    if MODEL_TYPE == "transformer":
        return TemporalTransformer(emb_dim=emb_dim)
    return TemporalCNN(emb_dim=emb_dim)


# -------------------------------
# Prepare data
# -------------------------------
train_dataset = EmbeddingDataset(TRAIN_FOLDER, augment=True)
val_dataset = EmbeddingDataset(VAL_FOLDER, augment=False)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"\n📊 Dataset summary:")
print(f"   Training samples: {len(train_dataset)} ({train_dataset.labels.count(0)} real, {train_dataset.labels.count(1)} generated)")
print(f"   Validation samples: {len(val_dataset)} ({val_dataset.labels.count(0)} real, {val_dataset.labels.count(1)} generated)")
print(f"   Train batches: {len(train_loader)}, Validation batches: {len(val_loader)}")
print()

# Compute class weights from training label distribution
_cw = compute_class_weight(
    class_weight="balanced",
    classes=np.array([0, 1]),
    y=np.array(train_dataset.labels)
)
class_weights = torch.tensor(_cw, dtype=torch.float32).to(DEVICE)
print(f"⚖️  Class weights — real: {_cw[0]:.4f}, generated: {_cw[1]:.4f}")
print()

# -------------------------------
# Training setup
# -------------------------------
model = build_model().to(DEVICE)
_n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"🏗️  {MODEL_TYPE.upper()} head — trainable parameters: {_n_params:,}")
print()
criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=LABEL_SMOOTHING)
optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

best_val_loss = float("inf")
early_stop_counter = 0
best_epoch = 0

# -------------------------------
# Training loop
# -------------------------------
print("🏋️  Starting training...\n")

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for x, y in train_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)

        # Mixup augmentation on embedding sequences
        lam = float(np.random.beta(MIXUP_ALPHA, MIXUP_ALPHA))
        idx = torch.randperm(x.size(0), device=DEVICE)
        x_mix = lam * x + (1 - lam) * x[idx]
        y_a, y_b = y, y[idx]

        optimizer.zero_grad()
        outputs = model(x_mix)
        loss = lam * criterion(outputs, y_a) + (1 - lam) * criterion(outputs, y_b)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)

    # ---------------------------
    # Validation
    # ---------------------------
    model.eval()
    preds, targets = [], []
    val_loss_total = 0

    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            outputs = model(x)
            val_loss_total += criterion(outputs, y).item()
            pred = torch.argmax(outputs, dim=1).cpu().numpy()
            preds.extend(pred)
            targets.extend(y.cpu().numpy())

    acc = accuracy_score(targets, preds)
    avg_val_loss = val_loss_total / len(val_loader)
    current_lr = scheduler.get_last_lr()[0]

    print(f"Epoch {epoch+1:02d}/{EPOCHS} | Train: {avg_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Acc: {acc:.4f} | LR: {current_lr:.2e}")

    scheduler.step()

    # Early stopping — save only when val loss improves
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        early_stop_counter = 0
        best_epoch = epoch + 1
        torch.save(model.state_dict(), "temporal_cnn_dino_125.pth")
    else:
        early_stop_counter += 1
        if early_stop_counter >= EARLY_STOP_PATIENCE:
            print(f"\n⏹️  Early stopping at epoch {epoch+1} — no val loss improvement for {EARLY_STOP_PATIENCE} epochs")
            print(f"   Best epoch: {best_epoch}  |  Best val loss: {best_val_loss:.4f}")
            break

# -------------------------------
# Final Validation Results
# -------------------------------
print("\n" + "=" * 60)
print("📊 FINAL VALIDATION RESULTS")
print("=" * 60)
print(f"   Loading best checkpoint (epoch {best_epoch}, val loss {best_val_loss:.4f})")
model.load_state_dict(torch.load("temporal_cnn_dino_125.pth", map_location=DEVICE))
model.eval()
all_preds, all_targets = [], []

with torch.no_grad():
    for x, y in val_loader:
        x = x.to(DEVICE)
        outputs = model(x)
        pred = torch.argmax(outputs, dim=1).cpu().numpy()
        all_preds.extend(pred)
        all_targets.extend(y.numpy())

# Calculate detailed metrics
all_preds = np.array(all_preds)
all_targets = np.array(all_targets)

overall_acc = accuracy_score(all_targets, all_preds)

# Per-class accuracy
real_mask = all_targets == 0
generated_mask = all_targets == 1

real_correct = np.sum((all_preds[real_mask] == 0))
real_total = np.sum(real_mask)
real_acc = real_correct / real_total if real_total > 0 else 0

generated_correct = np.sum((all_preds[generated_mask] == 1))
generated_total = np.sum(generated_mask)
generated_acc = generated_correct / generated_total if generated_total > 0 else 0

print(f"Overall Validation Accuracy: {overall_acc * 100:.2f}%")
print(f"  ✓ Correctly classified: {np.sum(all_preds == all_targets)}/{len(all_targets)} videos")
print(f"  ✗ Misclassified: {np.sum(all_preds != all_targets)}/{len(all_targets)} videos")
print()
print(f"Real Videos (Class 0):")
print(f"  ✓ Correctly identified as real: {real_correct}/{real_total} ({real_acc * 100:.2f}%)")
print(f"  ✗ Misclassified as generated: {real_total - real_correct}/{real_total}")
print()
print(f"Generated/Deepfake Videos (Class 1):")
print(f"  ✓ Correctly identified as generated: {generated_correct}/{generated_total} ({generated_acc * 100:.2f}%)")
print(f"  ✗ Misclassified as real: {generated_total - generated_correct}/{generated_total}")
print("=" * 60)

print(f"\n✅ Best model (epoch {best_epoch}) already saved as temporal_cnn_dino_125.pth")
