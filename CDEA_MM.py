import nltk
nltk.download('punkt',     quiet=True)
nltk.download('punkt_tab', quiet=True)
print("All necessary NLTK resources downloaded.")

import io
import re
import zipfile
import warnings
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.amp import autocast, GradScaler

import torchvision.models as models
from torchvision import transforms
from torchvision.models import DenseNet121_Weights          

from transformers import AutoModel, AutoTokenizer

import pandas as pd
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_curve, auc, precision_recall_curve, confusion_matrix,
)
from PIL import Image

torch.cuda.empty_cache()
torch.cuda.ipc_collect()
warnings.filterwarnings('ignore')
torch.manual_seed(42)
np.random.seed(42)

print("✓ All libraries imported successfully!")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available:  {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA device:     {torch.cuda.get_device_name(0)}")


# ═════════════════════════════════════════════════════════════════════
# MODEL
# ═════════════════════════════════════════════════════════════════════
class CDEAModel(nn.Module):
    """
    CDEA: Consistency Distance with Error Attribution

    Image Encoder : DenseNet-121 (ImageNet pretrained) → 512-d
    Text Encoder  : ClinicalBERT → 512-d
    Fusion        : concat (1024-d) → Linear (256-d) → ReLU → Dropout
    Classifier    : 256-d → 4  (laterality, severity, fabrication, missing)
    """

    def __init__(
        self,
        clinicalbert_name = "emilyalsentzer/Bio_ClinicalBERT",
        image_feature_dim = 512,
        text_feature_dim  = 512,
        fusion_dim        = 256,
        dropout           = 0.3,
        freeze_bert       = True,
    ):
        super().__init__()
        print("Initializing CDEA Model...")

        # ── Image encoder ─────────────────────────────────────────────
        print("  Loading DenseNet-121 (ImageNet pretrained)...")
    
        densenet = models.densenet121(
            weights=DenseNet121_Weights.IMAGENET1K_V1
        )
        self.image_encoder = nn.Sequential(*list(densenet.children())[:-1])
        self.image_projection = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(1024, image_feature_dim),
            nn.ReLU(),
        )

        # ── Text encoder ──────────────────────────────────────────────
        print("  Loading ClinicalBERT...")
        self.text_encoder = AutoModel.from_pretrained(
            clinicalbert_name, use_safetensors=True
        )
        self.text_projection = nn.Linear(768, text_feature_dim)

        if freeze_bert:
            for p in self.text_encoder.parameters():
                p.requires_grad = False
            print("  ClinicalBERT frozen (will unfreeze at BERT_UNFREEZE_EPOCH)")

        # ── Fusion + classifier ───────────────────────────────────────
        self.fusion = nn.Sequential(
            nn.Linear(image_feature_dim + text_feature_dim, fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(fusion_dim, 4)

        print("✓ CDEA Model initialized!")

    def forward(self, image, input_ids, attention_mask):
        img_feat = self.image_projection(self.image_encoder(image))
        txt_out  = self.text_encoder(
            input_ids=input_ids, attention_mask=attention_mask
        )
        txt_feat = self.text_projection(
            txt_out.last_hidden_state[:, 0, :]
        )
        fused = self.fusion(torch.cat([img_feat, txt_feat], dim=1))
        return self.classifier(fused)

    def unfreeze_bert(self):
        for p in self.text_encoder.parameters():
            p.requires_grad = True
        print("✓ ClinicalBERT unfrozen for end-to-end fine-tuning")

    
    @staticmethod
    def get_error_type(cdea_vector, threshold=0.5):
        names  = ["laterality", "severity", "fabrication", "missing"]
        errors = [names[i] for i, s in enumerate(cdea_vector)
                  if s > threshold]
        return errors if errors else ["consistent"]


class CDEALoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, predictions, targets):
        return self.bce(predictions, targets)


print("✓ Model architecture defined!")


# ═════════════════════════════════════════════════════════════════════
# ZIP INDEX  (FIX 1)
# ═════════════════════════════════════════════════════════════════════

def build_zip_index(zip_path: str) -> dict:
    """
    Build a mapping  study_id → first normalised image path in the zip.

    The MIMIC-CXR zip uses Windows backslash paths:
        files\\s50000708\\37d44011-a13c14cc-....jpg

    Steps:
      1. Replace all backslashes with forward slashes.
      2. Split on '/'.
      3. Find the component that matches s + 8-or-9 digits — that is
         the study_id (e.g. 's50000708').
      4. Keep the first image path seen for each study_id.

    The CSV image_id column contains values like 's52570791' which map
    directly to the study_id extracted here.
    """
    _STUDY_RE = re.compile(r'^s\d{8,9}$')
    index = {}
    with zipfile.ZipFile(zip_path, 'r') as z:
        for raw_name in z.namelist():
            norm  = raw_name.replace('\\', '/')
            parts = norm.split('/')
            study_id = next(
                (p for p in parts if _STUDY_RE.match(p)), None
            )
            if study_id is None:
                continue
            if study_id not in index:          # keep first image per study
                index[study_id] = norm
    print(f"  Zip index built: {len(index):,} unique study_ids")
    return index


# ═════════════════════════════════════════════════════════════════════
# DATASET
# ═════════════════════════════════════════════════════════════════════

_TOKENIZER = None

def get_tokenizer():
    global _TOKENIZER
    if _TOKENIZER is None:
        _TOKENIZER = AutoTokenizer.from_pretrained(
            "emilyalsentzer/Bio_ClinicalBERT"
        )
    return _TOKENIZER


class CDEASyntheticDataset(Dataset):
    """
    Reads chest X-rays directly from mimic_500.zip without extraction.

    image_id in the CSV is a study_id like 's52570791'. The zip_index
    maps that to the full normalised path inside the zip.

    Each DataLoader worker opens its own zip handle (lazy, per-process).
    """

    def __init__(
        self,
        csv_path,
        zip_path,
        zip_index,                    
        transform      = None,
        max_seq_length = 512,         
    ):
        self.csv_path       = str(csv_path)
        self.zip_path       = str(zip_path)
        self.zip_index      = zip_index
        self.max_seq_length = max_seq_length
        self._zip_handle    = None

        self.data = pd.read_csv(self.csv_path)
        required  = ["image_id", "text", "consistent",
                     "laterality", "severity", "fabrication", "missing"]
        missing_c = [c for c in required if c not in self.data.columns]
        if missing_c:
            raise ValueError(
                f"CSV {csv_path} is missing columns: {missing_c}. "
                f"Found: {list(self.data.columns)}"
            )

        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.Grayscale(num_output_channels=3),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std =[0.229, 0.224, 0.225],
                ),
            ])
        else:
            self.transform = transform

        self.tokenizer = get_tokenizer()

        print(f"✓ Dataset: {len(self.data):,} samples  ← {Path(csv_path).name}")
        self._show_label_distribution()

    def _show_label_distribution(self):
        total = max(len(self.data), 1)
        for col in ['consistent', 'laterality', 'severity',
                    'fabrication', 'missing']:
            n = int(self.data[col].sum())
            print(f"    {col:<12}: {n:6,}  ({100*n/total:5.1f}%)")

    # ── Lazy zip handle (one per worker process) ──────────────────────
    def _get_zip(self):
        if self._zip_handle is None:
            self._zip_handle = zipfile.ZipFile(self.zip_path, 'r')
        return self._zip_handle

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row      = self.data.iloc[idx]
        study_id = str(row['image_id'])

        # ── Resolve zip entry via index ──────────────────────────────
        
        zip_entry = self.zip_index.get(study_id)
        if zip_entry is None:
            raise FileNotFoundError(
                f"study_id '{study_id}' not found in zip index. "
                f"Check that mimic_500.zip contains this study."
            )

        # ── Load image ────────────────────────────────────────────────
        try:
            with self._get_zip().open(zip_entry) as f:
                img_bytes = f.read()
            image = Image.open(io.BytesIO(img_bytes)).convert('L')
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load '{zip_entry}' from zip: {exc}"
            ) from exc

        if self.transform:
            image = self.transform(image)

        # ── Tokenise report text ──────────────────────────────────────
        sentence = str(row['text'])
        encoding = self.tokenizer(
            sentence,
            max_length     = self.max_seq_length,
            padding        = 'max_length',
            truncation     = True,
            return_tensors = 'pt',
        )

        # ── Labels ────────────────────────────────────────────────────
        label = torch.tensor(
            [row['laterality'], row['severity'],
             row['fabrication'], row['missing']],
            dtype=torch.float32,
        )

        return {
            'image':          image,
            'input_ids':      encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'label':          label,
            'sentence':       sentence,
        }

    def __del__(self):
        if self._zip_handle is not None:
            try:
                self._zip_handle.close()
            except Exception:
                pass


print("✓ Dataset class defined!")


# ═════════════════════════════════════════════════════════════════════
# METRICS
# ═════════════════════════════════════════════════════════════════════

def compute_metrics(predictions, labels, threshold=0.5):
    pred_bin = (predictions > threshold).float()
    metrics  = {}
    dims     = ['laterality', 'severity', 'fabrication', 'missing']
    for i, name in enumerate(dims):
        p = pred_bin[:, i].numpy()
        l = labels[:,   i].numpy()
        metrics[name] = {
            'accuracy':  accuracy_score( l, p),
            'precision': precision_score(l, p, zero_division=0),
            'recall':    recall_score(   l, p, zero_division=0),
            'f1':        f1_score(        l, p, zero_division=0),
        }
    all_correct = (pred_bin == labels).all(dim=1).float().mean().item()
    metrics['overall'] = {'accuracy': all_correct}
    return metrics


# ═════════════════════════════════════════════════════════════════════
# TRAIN / VALIDATE  — AMP + gradient accumulation
# ═════════════════════════════════════════════════════════════════════

def train_one_epoch(
    model, dataloader, criterion, optimizer, device,
    epoch, num_epochs, scaler,
    grad_accum_steps=1, use_amp=True,
):
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()

    bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")
    for step, batch in enumerate(bar):
        images         = batch['image'].to(device,          non_blocking=True)
        input_ids      = batch['input_ids'].to(device,      non_blocking=True)
        attention_mask = batch['attention_mask'].to(device, non_blocking=True)
        labels         = batch['label'].to(device,          non_blocking=True)

        with autocast(device_type='cuda', enabled=use_amp):
            logits = model(images, input_ids, attention_mask)
            loss   = criterion(logits, labels) / grad_accum_steps

        if use_amp:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if (step + 1) % grad_accum_steps == 0:
            if use_amp:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=1.0
                )
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=1.0
                )
                optimizer.step()
            optimizer.zero_grad()

        actual_loss = loss.item() * grad_accum_steps
        total_loss += actual_loss
        bar.set_postfix({'loss': f'{actual_loss:.4f}'})

    return total_loss / len(dataloader)


def validate(
    model, dataloader, criterion, device,
    epoch, num_epochs, use_amp=True,
):
    model.eval()
    total_loss      = 0.0
    all_predictions = []
    all_labels      = []

    bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]")
    with torch.no_grad():
        for batch in bar:
            images         = batch['image'].to(device,          non_blocking=True)
            input_ids      = batch['input_ids'].to(device,      non_blocking=True)
            attention_mask = batch['attention_mask'].to(device, non_blocking=True)
            labels         = batch['label'].to(device,          non_blocking=True)

            with autocast(device_type='cuda', enabled=use_amp):
                logits = model(images, input_ids, attention_mask)
            logits = logits.float()
            loss   = criterion(logits, labels)
            probs  = torch.sigmoid(logits)

            total_loss += loss.item()
            all_predictions.append(probs.cpu())
            all_labels.append(labels.cpu())
            bar.set_postfix({'loss': f'{loss.item():.4f}'})

    avg_loss    = total_loss / len(dataloader)
    predictions = torch.cat(all_predictions, dim=0)
    labels_cat  = torch.cat(all_labels,      dim=0)
    return avg_loss, compute_metrics(predictions, labels_cat)


print("✓ Training functions defined!")


# ═════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═════════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    # ── Paths ─────────────────────────────────────────────────────────
    DATA_DIR  = "/home/hussnain/working/cdea/out/dataset"
    TRAIN_CSV = f"{DATA_DIR}/train.csv"
    VAL_CSV   = f"{DATA_DIR}/val.csv"
    TEST_CSV  = f"{DATA_DIR}/test.csv"
    ZIP_PATH  = "/home/hussnain/working/MIMIC-CXR/mimic_500.zip"

    # ── Hyperparameters (unchanged from your app.py) ──────────────────
    BATCH_SIZE          = 32      
    GRAD_ACCUM_STEPS    = 2       # effective batch = 32 * 2 = 64
    NUM_EPOCHS          = 10
    LEARNING_RATE       = 2e-5
    BERT_UNFREEZE_EPOCH = 3
    NUM_WORKERS         = 4
    USE_AMP             = True
    MAX_SEQ_LEN         = 512     

    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f"\n{'='*70}")
    print("Training Configuration:")
    print(f"{'='*70}")
    print(f"  Device               : {DEVICE}")
    print(f"  Per-step batch size  : {BATCH_SIZE}")
    print(f"  Grad accum steps     : {GRAD_ACCUM_STEPS}")
    print(f"  Effective batch size : {BATCH_SIZE * GRAD_ACCUM_STEPS}")
    print(f"  AMP                  : {USE_AMP}")
    print(f"  Learning rate        : {LEARNING_RATE}")
    print(f"  Epochs               : {NUM_EPOCHS}")
    print(f"  BERT unfreeze epoch  : {BERT_UNFREEZE_EPOCH}")
    print(f"  Max seq length       : {MAX_SEQ_LEN}")
    print(f"  DataLoader workers   : {NUM_WORKERS}")
    print(f"  Data dir             : {DATA_DIR}")
    print(f"  Zip                  : {ZIP_PATH}")
    print(f"{'='*70}\n")

    # ──  build zip index once at startup ────────────────────────
    print("Building zip index  (study_id → image path inside zip)...")
    zip_index = build_zip_index(ZIP_PATH)
    print()

    # ── Datasets ──────────────────────────────────────────────────────
    print("Loading datasets...\n")
    train_dataset = CDEASyntheticDataset(
        TRAIN_CSV, ZIP_PATH, zip_index, max_seq_length=MAX_SEQ_LEN
    )
    print()
    val_dataset = CDEASyntheticDataset(
        VAL_CSV, ZIP_PATH, zip_index, max_seq_length=MAX_SEQ_LEN
    )
    print()
    test_dataset = CDEASyntheticDataset(
        TEST_CSV, ZIP_PATH, zip_index, max_seq_length=MAX_SEQ_LEN
    )
    print()

    pin_mem      = (DEVICE == 'cuda')
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=pin_mem,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=pin_mem,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=pin_mem,
    )

    print(f"{'='*70}")
    print("Dataloaders created:")
    print(f"  Train : {len(train_loader)} batches  ({len(train_dataset):,} samples)")
    print(f"  Val   : {len(val_loader)} batches  ({len(val_dataset):,} samples)")
    print(f"  Test  : {len(test_loader)} batches  ({len(test_dataset):,} samples)")
    print(f"{'='*70}\n")

    # ── Model ──────────────────────────────────────────────────────────
    model = CDEAModel(freeze_bert=True).to(DEVICE)

    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters()
                           if p.requires_grad)
    print(f"\n{'='*70}")
    print("Model Statistics:")
    print(f"  Total parameters     : {total_params:,}")
    print(f"  Trainable parameters : {trainable_params:,}")
    print(f"  Frozen parameters    : {total_params - trainable_params:,}")
    print(f"{'='*70}\n")

    criterion = CDEALoss()
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE, weight_decay=0.01,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
    scaler    = GradScaler(enabled=USE_AMP)
    print("✓ Loss, optimizer, scheduler, scaler ready!")

    # ── Training loop ──────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("STARTING CDEA TRAINING")
    print(f"{'='*70}\n")

    history       = {'train_loss': [], 'val_loss': [], 'val_metrics': []}
    best_val_loss = float('inf')

    for epoch in range(NUM_EPOCHS):

        # Unfreeze BERT at the chosen epoch
        if epoch == BERT_UNFREEZE_EPOCH:
            print(f"\n{'='*70}")
            print(f"Unfreezing ClinicalBERT at epoch {epoch+1}")
            print(f"{'='*70}\n")
            model.unfreeze_bert()
            optimizer = AdamW(
                model.parameters(), lr=LEARNING_RATE, weight_decay=0.01
            )
            torch.cuda.empty_cache()

        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, DEVICE,
            epoch, NUM_EPOCHS,
            scaler=scaler,
            grad_accum_steps=GRAD_ACCUM_STEPS,
            use_amp=USE_AMP,
        )
        val_loss, val_metrics = validate(
            model, val_loader, criterion, DEVICE,
            epoch, NUM_EPOCHS, use_amp=USE_AMP,
        )
        scheduler.step()

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_metrics'].append(val_metrics)

        print(f"\n{'='*70}")
        print(f"Epoch {epoch+1}/{NUM_EPOCHS} Summary:")
        print(f"{'='*70}")
        print(f"  Train Loss       : {train_loss:.4f}")
        print(f"  Val Loss         : {val_loss:.4f}")
        print(f"  Overall Accuracy : {val_metrics['overall']['accuracy']:.4f}")
        print(f"\n  Per-dimension Metrics:")
        print(f"  {'Dimension':<12} {'Accuracy':>9} {'Precision':>10} "
              f"{'Recall':>8} {'F1':>8}")
        print(f"  {'-'*55}")
        for dim in ['laterality', 'severity', 'fabrication', 'missing']:
            m = val_metrics[dim]
            print(f"  {dim:<12} {m['accuracy']:>9.4f} {m['precision']:>10.4f} "
                  f"{m['recall']:>8.4f} {m['f1']:>8.4f}")
        print(f"{'='*70}\n")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch':                epoch,
                'model_state_dict':     model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scaler_state_dict':    scaler.state_dict(),
                'val_loss':             val_loss,
                'val_metrics':          val_metrics,
            }, 'best_cdea_model.pt')
            print(f"✅ Best model saved  (val_loss: {val_loss:.4f})\n")

    print(f"\n{'='*70}")
    print("✅ TRAINING COMPLETE!")
    print(f"  Best validation loss : {best_val_loss:.4f}")
    print(f"  Checkpoint           : best_cdea_model.pt")
    print(f"{'='*70}")

    # ── Training curves ───────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    axes[0].plot(history['train_loss'], label='Train Loss', marker='o')
    axes[0].plot(history['val_loss'],   label='Val Loss',   marker='s')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training & Validation Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    for dim in ['laterality', 'severity', 'fabrication', 'missing']:
        f1s = [m[dim]['f1'] for m in history['val_metrics']]
        axes[1].plot(f1s, label=dim, marker='o')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('F1 Score')
    axes[1].set_title('Per-Dimension F1 Scores')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ training_curves.png saved")

    # ── Test set evaluation ───────────────────────────────────────────
    print(f"\n{'='*70}")
    print("EVALUATING ON TEST SET")
    print(f"{'='*70}")

    checkpoint = torch.load('best_cdea_model.pt')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    all_predictions, all_labels, all_sentences = [], [], []
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Testing"):
            images         = batch['image'].to(DEVICE,          non_blocking=True)
            input_ids      = batch['input_ids'].to(DEVICE,      non_blocking=True)
            attention_mask = batch['attention_mask'].to(DEVICE, non_blocking=True)
            labels         = batch['label']

            with autocast(device_type='cuda', enabled=USE_AMP):
                logits = model(images, input_ids, attention_mask)
            probs = torch.sigmoid(logits.float())

            all_predictions.append(probs.cpu())
            all_labels.append(labels)
            all_sentences.extend(batch['sentence'])

    predictions  = torch.cat(all_predictions, dim=0)
    labels_all   = torch.cat(all_labels,      dim=0)
    test_metrics = compute_metrics(predictions, labels_all)

    print(f"\n{'='*70}")
    print("TEST SET RESULTS")
    print(f"{'='*70}")
    print(f"\nOverall Accuracy: {test_metrics['overall']['accuracy']:.4f}")
    print(f"\nPer-Dimension Metrics:")
    print(f"{'Dimension':<15} {'Acc':>8} {'Prec':>8} {'Rec':>8} {'F1':>8}")
    print("-" * 55)
    for dim in ['laterality', 'severity', 'fabrication', 'missing']:
        m = test_metrics[dim]
        print(f"{dim:<15} {m['accuracy']:>8.4f} {m['precision']:>8.4f} "
              f"{m['recall']:>8.4f} {m['f1']:>8.4f}")
    print(f"{'='*70}")

    # ── Confusion matrices ────────────────────────────────────────────
    fig, axes  = plt.subplots(2, 2, figsize=(14, 12))
    axes       = axes.flatten()
    dim_names  = ['Laterality', 'Severity', 'Fabrication', 'Missing']
    preds_np   = predictions.numpy()
    labels_np  = labels_all.numpy()

    for i, name in enumerate(dim_names):
        pred_b = (preds_np[:, i] > 0.5).astype(int)
        lbl_b  = labels_np[:, i].astype(int)
        cm     = confusion_matrix(lbl_b, pred_b)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i],
                    xticklabels=['Consistent', 'Error'],
                    yticklabels=['Consistent', 'Error'])
        axes[i].set_title(f'Confusion Matrix — {name}')
        axes[i].set_ylabel('True Label')
        axes[i].set_xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ confusion_matrices.png saved")

    # ── ROC curves ────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes      = axes.flatten()
    for i, name in enumerate(dim_names):
        fpr, tpr, _ = roc_curve(labels_np[:, i], preds_np[:, i])
        roc_auc     = auc(fpr, tpr)
        axes[i].plot(fpr, tpr, label=f'AUC = {roc_auc:.3f}', linewidth=2)
        axes[i].plot([0, 1], [0, 1], 'k--', linewidth=1)
        axes[i].set_xlabel('False Positive Rate')
        axes[i].set_ylabel('True Positive Rate')
        axes[i].set_title(f'ROC Curve — {name}')
        axes[i].legend()
        axes[i].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('roc_curves.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ roc_curves.png saved")

    # ── Example predictions ───────────────────────────────────────────
    print(f"\n{'='*70}")
    print("EXAMPLE CDEA PREDICTIONS")
    print(f"{'='*70}")
    indices = np.random.choice(
        len(predictions), size=min(10, len(predictions)), replace=False
    )
    for idx in indices:
        sentence    = all_sentences[idx]
        pred        = predictions[idx]
        lbl         = labels_all[idx]
        # FIX 4: call as static method — no model wrapper issues
        pred_errors = CDEAModel.get_error_type(pred)
        true_errors = CDEAModel.get_error_type(lbl)
        match       = "✓ CORRECT" if pred_errors == true_errors else "✗ WRONG"
        print(f"\nReport (first 80 chars): {sentence[:80]}...")
        print(f"  True label      : {true_errors}")
        print(f"  CDEA prediction : {pred_errors}")
        print(f"  CDEA vector     : [{pred[0]:.2f}, {pred[1]:.2f}, "
              f"{pred[2]:.2f}, {pred[3]:.2f}]")
        print(f"  True vector     : [{lbl[0]:.0f}, {lbl[1]:.0f}, "
              f"{lbl[2]:.0f}, {lbl[3]:.0f}]")
        print(f"  {match}")
    print(f"\n{'='*70}")
