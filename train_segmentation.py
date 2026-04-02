"""
Segmentation Training Script - DeepLabV3 ResNet50
Trains DeepLabV3 on Offroad Segmentation Dataset.
Includes:
  - Weighted CrossEntropy Loss (for class imbalance)
  - Gradient Clipping (prevents exploding gradients)
  - Gradient Accumulation (simulates larger batch size)
  - Confusion Matrix + Per-class IoU Analytics
  - Data Augmentation (improves generalisation)
  - Auto-Checkpointing (saves best model and resumes training)
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from PIL import Image
import os
import random
from tqdm import tqdm
from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large, DeepLabV3_MobileNet_V3_Large_Weights
import warnings
import pickle
warnings.filterwarnings("ignore")

# Allow torch.load for HuggingFace model weights (PyTorch 2.7 security patch)
os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "0"
os.environ["KMP_DUPLICATE_LIB_OK"]           = "TRUE"

# Set matplotlib to non-interactive backend
plt.switch_backend('Agg')


# ============================================================================
# Class Names & Color Palette
# ============================================================================

class_names = [
    'Background', 'Trees', 'Lush Bushes', 'Dry Grass', 'Dry Bushes',
    'Ground Clutter', 'Flowers', 'Logs', 'Rocks', 'Landscape', 'Sky'
]

color_palette = np.array([
    [0,   0,   0  ],   # Background   - black
    [34,  139, 34 ],   # Trees        - forest green
    [0,   255, 0  ],   # Lush Bushes  - lime
    [210, 180, 140],   # Dry Grass    - tan
    [139, 90,  43 ],   # Dry Bushes   - brown
    [128, 128, 0  ],   # Ground Clutter - olive
    [255, 105, 180],   # Flowers      - deep pink (NEW)
    [139, 69,  19 ],   # Logs         - saddle brown
    [128, 128, 128],   # Rocks        - gray
    [160, 82,  45 ],   # Landscape    - sienna
    [135, 206, 235],   # Sky          - sky blue
], dtype=np.uint8)


# ============================================================================
# Mask Conversion
# ============================================================================

value_map = {
    0:     0,   # background
    100:   1,   # Trees
    200:   2,   # Lush Bushes
    300:   3,   # Dry Grass
    500:   4,   # Dry Bushes
    550:   5,   # Ground Clutter
    600:   6,   # Flowers
    700:   7,   # Logs
    800:   8,   # Rocks
    7100:  9,   # Landscape
    10000: 10   # Sky
}
n_classes = len(value_map)


def convert_mask(mask):
    """Convert raw mask pixel values to class IDs 0-10."""
    arr = np.array(mask)
    new_arr = np.zeros_like(arr, dtype=np.uint8)
    for raw_value, new_value in value_map.items():
        new_arr[arr == raw_value] = new_value
    return Image.fromarray(new_arr)


# ============================================================================
# Dataset with Data Augmentation
# ============================================================================

class MaskDataset(Dataset):
    def __init__(self, data_dir, img_size=(512, 512), augment=False):
        self.image_dir = os.path.join(data_dir, 'Color_Images')
        self.masks_dir = os.path.join(data_dir, 'Segmentation')
        self.img_size  = img_size
        self.augment   = augment
        self.data_ids  = sorted(os.listdir(self.image_dir))

        self.img_transform = transforms.Compose([
            transforms.Resize(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std =[0.229, 0.224, 0.225])
        ])
        self.mask_resize = transforms.Resize(
            img_size, interpolation=transforms.InterpolationMode.NEAREST)

    def __len__(self):
        return len(self.data_ids)

    def __getitem__(self, idx):
        data_id = self.data_ids[idx]
        img_path  = os.path.join(self.image_dir, data_id)
        mask_path = os.path.join(self.masks_dir, data_id)

        image = Image.open(img_path).convert("RGB")
        mask  = Image.open(mask_path)
        mask  = convert_mask(mask)

        # --- Joint augmentation (image + mask transformed identically) ---
        if self.augment:
            # Random horizontal flip
            if random.random() > 0.5:
                image = TF.hflip(image)
                mask  = TF.hflip(mask)
            # Random vertical flip
            if random.random() > 0.3:
                image = TF.vflip(image)
                mask  = TF.vflip(mask)
            # Random rotation ±15 degrees
            angle = random.uniform(-15, 15)
            image = TF.rotate(image, angle)
            mask  = TF.rotate(mask, angle)
            # Color jitter on image only
            image = transforms.ColorJitter(
                brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1)(image)

        # Resize and convert to tensor
        image = self.img_transform(image)

        mask = self.mask_resize(mask)
        mask = torch.from_numpy(np.array(mask)).long()  # (H, W), values 0-10

        return image, mask


# ============================================================================
# Class Weight Computation (for Weighted Loss)
# ============================================================================

def compute_class_weights(data_loader, n_classes, device, max_batches=50):
    """
    Scan a few batches to count pixels per class.
    Returns inverse-frequency weights to boost rare classes.
    This DIRECTLY improves accuracy on small objects like Logs & Rocks.
    """
    print("Computing class weights for weighted loss...")
    counts = torch.zeros(n_classes)
    for i, (_, labels) in enumerate(data_loader):
        if i >= max_batches:
            break
        for c in range(n_classes):
            counts[c] += (labels == c).sum().item()

    # Avoid division by zero
    counts = counts.clamp(min=1)
    # ⚖️ Damped Inverse Frequency (Median Frequency Balancing)
    # Using sqrt(counts) ensures infrequent classes get boosted, but 
    # frequent classes don't get completely ignored.
    weights = 1.0 / (counts.clamp(min=1) ** 0.5)
    
    # Normalize to keep loss scale stable
    weights = weights / weights.sum() * n_classes   
    print("Class weights:")
    for i, (name, w) in enumerate(zip(class_names, weights)):
        print(f"  {name:<20}: {w:.4f}")
    return weights.to(device)


# ============================================================================
# Metrics
# ============================================================================

def compute_iou(pred, target, num_classes=10, ignore_index=255):
    """Return (mean_iou, per_class_iou_list)."""
    pred = torch.argmax(pred, dim=1)
    pred, target = pred.view(-1), target.view(-1)
    iou_per_class = []
    for c in range(num_classes):
        if c == ignore_index:
            continue
        pi = pred == c
        ti = target == c
        inter = (pi & ti).sum().float()
        union = (pi | ti).sum().float()
        iou_per_class.append(float('nan') if union == 0
                              else (inter / union).item())
    return np.nanmean(iou_per_class), iou_per_class


def compute_dice(pred, target, num_classes=10, smooth=1e-6):
    pred = torch.argmax(pred, dim=1)
    pred, target = pred.view(-1), target.view(-1)
    dice_per_class = []
    for c in range(num_classes):
        pi = pred == c
        ti = target == c
        inter = (pi & ti).sum().float()
        dice = (2. * inter + smooth) / (pi.sum().float() + ti.sum().float() + smooth)
        dice_per_class.append(dice.item())
    return np.mean(dice_per_class)


def compute_pixel_accuracy(pred, target):
    pred_classes = torch.argmax(pred, dim=1)
    return (pred_classes == target).float().mean().item()


def compute_confusion_matrix(pred, target, num_classes):
    """Compute a confusion matrix (num_classes x num_classes)."""
    pred   = torch.argmax(pred, dim=1).view(-1).cpu().numpy()
    target = target.view(-1).cpu().numpy()
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(target, pred):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t][p] += 1
    return cm


def evaluate_metrics(model, data_loader, device, num_classes=10):
    """Full evaluation: returns (mean_iou, mean_dice, pixel_acc, confusion_matrix)."""
    iou_scores, dice_scores, pixel_accs = [], [], []
    total_cm = np.zeros((num_classes, num_classes), dtype=np.int64)

    model.eval()
    with torch.no_grad():
        for imgs, labels in tqdm(data_loader, desc="Evaluating", leave=False):
            imgs, labels = imgs.to(device), labels.to(device)

            # DeepLabV3 returns a dict {'out': logits, 'aux': aux_logits}
            output = model(imgs)
            outputs = output['out']

            iou, _  = compute_iou(outputs, labels, num_classes)
            dice    = compute_dice(outputs, labels, num_classes)
            pix_acc = compute_pixel_accuracy(outputs, labels)

            total_cm += compute_confusion_matrix(outputs, labels, num_classes)
            iou_scores.append(iou)
            dice_scores.append(dice)
            pixel_accs.append(pix_acc)

    model.train()
    return (np.nanmean(iou_scores),
            np.mean(dice_scores),
            np.mean(pixel_accs),
            total_cm)


# ============================================================================
# Gradient Analysis Helper
# ============================================================================

def get_gradient_stats(model):
    """Return (mean_grad_norm, max_grad_norm) across all parameters."""
    norms = []
    for p in model.parameters():
        if p.grad is not None:
            norms.append(p.grad.detach().norm().item())
    if not norms:
        return 0.0, 0.0
    return np.mean(norms), np.max(norms)


# ============================================================================
# Plotting & Saving
# ============================================================================

def save_per_class_iou_chart(class_iou_history, output_dir):
    """Bar chart of the FINAL per-class IoU from the last epoch."""
    if not class_iou_history:
        return
    last = class_iou_history[-1]
    valid_iou = [v if not (isinstance(v, float) and np.isnan(v)) else 0
                 for v in last]

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(range(n_classes), valid_iou,
                  color=[color_palette[i] / 255.0 for i in range(n_classes)],
                  edgecolor='black')
    ax.set_xticks(range(n_classes))
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.set_ylabel('IoU')
    ax.set_ylim(0, 1)
    mean_iou = np.nanmean(valid_iou)
    ax.axhline(y=mean_iou, color='red', linestyle='--',
               label=f'Mean IoU: {mean_iou:.4f}')
    ax.set_title('Per-Class IoU (Final Epoch)')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    # Label bars with values
    for bar, v in zip(bars, valid_iou):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f'{v:.2f}', ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    out = os.path.join(output_dir, 'per_class_iou.png')
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved per-class IoU chart to '{out}'")


def save_confusion_matrix(cm, output_dir):
    """Save a colour-coded confusion matrix image."""
    fig, ax = plt.subplots(figsize=(10, 8))
    # Normalise rows to [0,1]
    row_sums = cm.sum(axis=1, keepdims=True).clip(min=1)
    cm_norm  = cm.astype(float) / row_sums

    im = ax.imshow(cm_norm, interpolation='nearest', cmap='Blues')
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(n_classes))
    ax.set_yticks(range(n_classes))
    ax.set_xticklabels(class_names, rotation=45, ha='right', fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title('Normalised Confusion Matrix')

    thresh = cm_norm.max() / 2
    for i in range(n_classes):
        for j in range(n_classes):
            ax.text(j, i, f'{cm_norm[i,j]:.2f}',
                    ha='center', va='center', fontsize=6,
                    color='white' if cm_norm[i, j] > thresh else 'black')

    plt.tight_layout()
    out = os.path.join(output_dir, 'confusion_matrix.png')
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved confusion matrix to '{out}'")


def save_gradient_plot(grad_history, output_dir):
    """Plot mean and max gradient norms over training steps."""
    if not grad_history['mean']:
        return
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(grad_history['mean'], label='Mean Grad Norm')
    ax.plot(grad_history['max'],  label='Max Grad Norm', alpha=0.6)
    ax.set_xlabel('Batch Step')
    ax.set_ylabel('Gradient Norm')
    ax.set_title('Gradient Analysis')
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    out = os.path.join(output_dir, 'gradient_analysis.png')
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved gradient analysis plot to '{out}'")


def save_training_plots(history, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0,0].plot(history['train_loss'], label='train')
    axes[0,0].plot(history['val_loss'],   label='val')
    axes[0,0].set_title('Loss vs Epoch')
    axes[0,0].set_xlabel('Epoch'); axes[0,0].set_ylabel('Loss')
    axes[0,0].legend(); axes[0,0].grid(True)

    axes[0,1].plot(history['train_iou'], label='train')
    axes[0,1].plot(history['val_iou'],   label='val')
    axes[0,1].set_title('Mean IoU vs Epoch')
    axes[0,1].set_xlabel('Epoch'); axes[0,1].set_ylabel('IoU')
    axes[0,1].legend(); axes[0,1].grid(True)

    axes[1,0].plot(history['train_dice'], label='train')
    axes[1,0].plot(history['val_dice'],   label='val')
    axes[1,0].set_title('Dice Score vs Epoch')
    axes[1,0].set_xlabel('Epoch'); axes[1,0].set_ylabel('Dice')
    axes[1,0].legend(); axes[1,0].grid(True)

    axes[1,1].plot(history['train_pixel_acc'], label='train')
    axes[1,1].plot(history['val_pixel_acc'],   label='val')
    axes[1,1].set_title('Pixel Accuracy vs Epoch')
    axes[1,1].set_xlabel('Epoch'); axes[1,1].set_ylabel('Accuracy')
    axes[1,1].legend(); axes[1,1].grid(True)

    plt.tight_layout()
    out = os.path.join(output_dir, 'all_metrics_curves.png')
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved training curves to '{out}'")


def save_history_to_file(history, output_dir):
    # Save history as pickle for high speed and precision
    with open(os.path.join(output_dir, "history_data.pkl"), "wb") as f:
        pickle.dump({"history": history, "class_iou": class_iou_history}, f)
    
    print(f"--> Saved metrics data to Pickle")
    filepath = os.path.join(output_dir, 'evaluation_metrics.txt')
    with open(filepath, 'w') as f:
        f.write("TRAINING RESULTS\n" + "=" * 60 + "\n\n")
        f.write("Final Metrics:\n")
        f.write(f"  Final Train Loss:     {history['train_loss'][-1]:.4f}\n")
        f.write(f"  Final Val Loss:       {history['val_loss'][-1]:.4f}\n")
        f.write(f"  Final Train IoU:      {history['train_iou'][-1]:.4f}\n")
        f.write(f"  Final Val IoU:        {history['val_iou'][-1]:.4f}\n")
        f.write(f"  Final Train Dice:     {history['train_dice'][-1]:.4f}\n")
        f.write(f"  Final Val Dice:       {history['val_dice'][-1]:.4f}\n")
        f.write(f"  Final Train Accuracy: {history['train_pixel_acc'][-1]:.4f}\n")
        f.write(f"  Final Val Accuracy:   {history['val_pixel_acc'][-1]:.4f}\n")
        f.write("=" * 60 + "\n\nBest Results:\n")
        f.write(f"  Best Val IoU:      {max(history['val_iou']):.4f} (Epoch {np.argmax(history['val_iou'])+1})\n")
        f.write(f"  Best Val Dice:     {max(history['val_dice']):.4f} (Epoch {np.argmax(history['val_dice'])+1})\n")
        f.write(f"  Best Val Accuracy: {max(history['val_pixel_acc']):.4f} (Epoch {np.argmax(history['val_pixel_acc'])+1})\n")
        f.write(f"  Lowest Val Loss:   {min(history['val_loss']):.4f} (Epoch {np.argmin(history['val_loss'])+1})\n")
        f.write("=" * 60 + "\n\nPer-Epoch History:\n" + "-" * 100 + "\n")
        headers = ['Epoch','Train Loss','Val Loss','Train IoU','Val IoU',
                   'Train Dice','Val Dice','Train Acc','Val Acc']
        f.write("{:<8} {:<12} {:<12} {:<12} {:<12} {:<12} {:<12} {:<12} {:<12}\n".format(*headers))
        f.write("-" * 100 + "\n")
        for i in range(len(history['train_loss'])):
            f.write("{:<8} {:<12.4f} {:<12.4f} {:<12.4f} {:<12.4f} {:<12.4f} {:<12.4f} {:<12.4f} {:<12.4f}\n".format(
                i+1,
                history['train_loss'][i], history['val_loss'][i],
                history['train_iou'][i],  history['val_iou'][i],
                history['train_dice'][i], history['val_dice'][i],
                history['train_pixel_acc'][i], history['val_pixel_acc'][i]))
    print(f"Saved evaluation metrics to {filepath}")


# ============================================================================
# Checkpointing
# ============================================================================

def save_checkpoint(model, optimizer, epoch, best_iou, history,
                    class_iou_history, output_dir, filename="checkpoint.pth"):
    checkpoint = {
        'epoch':                epoch,
        'model_state_dict':     model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_iou':             best_iou,
        'history':              history,
        'class_iou_history':    class_iou_history,
    }
    torch.save(checkpoint, os.path.join(output_dir, filename))
    # Save history and class_iou_history to pickle files
    with open(os.path.join(output_dir, f"{filename.split('.')[0]}_history.pkl"), "wb") as f:
        pickle.dump({"history": history, "class_iou_history": class_iou_history}, f)
    if filename == "checkpoint_best.pth":
        print(f"  --> Saved BEST model  |  Val IoU: {best_iou:.4f}")
    else:
        print(f"  --> Checkpoint saved  |  Epoch {epoch+1}")


def load_checkpoint(model, optimizer, checkpoint_path, device):
    if not os.path.exists(checkpoint_path):
        return 0, 0.0, None, []
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    model.to(device)
    epoch             = checkpoint['epoch']
    best_iou          = checkpoint['best_iou']
    history           = checkpoint['history']
    class_iou_history = checkpoint.get('class_iou_history', [])
    print(f"Resumed from epoch {epoch+1}  |  Best IoU so far: {best_iou:.4f}")
    return epoch + 1, best_iou, history, class_iou_history


# ============================================================================
# Main Training Function
# ============================================================================

def main():
    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------
    # Device selection: AMD GPU (DirectML) > NVIDIA GPU (CUDA) > CPU
    try:
        import torch_directml
        device = torch_directml.device()
        print(f"Using device: AMD GPU via DirectML (RX 6500M) 🚀")
    except ImportError:
        if torch.cuda.is_available():
            device = torch.device('cuda')
            print(f"Using device: NVIDIA CUDA GPU — {torch.cuda.get_device_name(0)}")
        else:
            device = torch.device('cpu')
            print("Using device: CPU (slow — run 'pip install torch-directml' to use AMD GPU)")

    # Hyperparameters  ── FAST Setup (3 Epochs) ──
    batch_size          = 8       # MobileNetV3 fits 8 samples easily
    accum_steps         = 1       
    h, w                = 256, 256 
    lr                  = 2e-4    # Lower LR for stable fine-tuning of small objects
    n_epochs            = 30
    grad_clip_norm      = 1.0     
    eval_every_n        = 1       # Eval every epoch for such short run
    resume_training     = True    

    script_dir  = os.path.dirname(os.path.abspath(__file__))
    output_dir  = os.path.join(script_dir, 'runs')
    os.makedirs(output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Dataset paths (try local, then parent)
    # ------------------------------------------------------------------
    data_dir = os.path.join(script_dir, 'Offroad_Segmentation_Training_Dataset', 'train')
    val_dir  = os.path.join(script_dir, 'Offroad_Segmentation_Training_Dataset', 'val')
    if not os.path.exists(data_dir):
        data_dir = os.path.join(script_dir, '..', 'Offroad_Segmentation_Training_Dataset', 'train')
        val_dir  = os.path.join(script_dir, '..', 'Offroad_Segmentation_Training_Dataset', 'val')

    # ------------------------------------------------------------------
    # Datasets & Loaders
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # Datasets: Combine Train + Val for ALL-IN Training
    # ------------------------------------------------------------------
    # Load both folders
    train_root = MaskDataset(data_dir, img_size=(h, w), augment=True)
    val_root   = MaskDataset(val_dir,  img_size=(h, w), augment=True) # Augment val too as it's now training data
    
    combined_set = torch.utils.data.ConcatDataset([train_root, val_root])
    
    # Create a small 5% split for monitoring progress
    val_size   = int(0.05 * len(combined_set)) 
    train_size = len(combined_set) - val_size
    train_subset, val_subset = torch.utils.data.random_split(
        combined_set, [train_size, val_size], 
        generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=False, drop_last=True)
    val_loader   = DataLoader(val_subset, batch_size=batch_size, shuffle=False,
                              num_workers=0, pin_memory=False)

    print(f"Total Combined Samples: {len(combined_set)}")
    print(f"Training on:          {len(train_subset)}")
    print(f"Validating on (5%):   {len(val_subset)}")

    # ------------------------------------------------------------------
    # Compute Class Weights (Accuracy Booster)
    # ------------------------------------------------------------------
    print("Computing class weights to focus on small objects...")
    class_weights = compute_class_weights(train_loader, n_classes, device)
    
    # Loss: Weighted CrossEntropy (to give small objects a voice)
    loss_fct = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)

    # ------------------------------------------------------------------
    # Model: DeepLabV3 MobileNetV3 (Lighter & Faster)
    # ------------------------------------------------------------------
    print("Loading DeepLabV3 MobileNetV3 (Speed Master)...")
    
    # Load pretrained weights
    model = deeplabv3_mobilenet_v3_large(weights=DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT)
    
    # Adjust the classifier head for our number of classes (11)
    model.classifier[4] = nn.Conv2d(256, n_classes, kernel_size=(1, 1))
    
    # Disable auxiliary classifier to maximize speed
    model.aux_classifier = None
        
    model.to(device)
    print("DeepLabV3 ResNet50 ready!")


    # ------------------------------------------------------------------
    # Optimizer & Scheduler
    # ------------------------------------------------------------------
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    # Adding a quick warm-up for better stability
    from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
    warmup_iters  = 1 # Start small to stabilize early gradients
    warmup_sch    = LinearLR(optimizer, start_factor=0.1, total_iters=warmup_iters)
    cosine_sch    = CosineAnnealingLR(optimizer, T_max=n_epochs - warmup_iters)
    scheduler     = SequentialLR(optimizer, schedulers=[warmup_sch, cosine_sch], milestones=[warmup_iters])

    # ------------------------------------------------------------------
    # History & Checkpoint Resume
    # ------------------------------------------------------------------
    start_epoch = 0
    best_iou    = 0.0
    history = {
        'train_loss': [], 'val_loss': [],
        'train_iou':  [], 'val_iou':  [],
        'train_dice': [], 'val_dice': [],
        'train_pixel_acc': [], 'val_pixel_acc': []
    }
    class_iou_history = []
    grad_history = {'mean': [], 'max': []}

    ckpt_path = os.path.join(output_dir, "checkpoint.pth")
    if resume_training and os.path.exists(ckpt_path):
        start_epoch, best_iou, loaded_hist, loaded_ciou = \
            load_checkpoint(model, optimizer, ckpt_path, device)
        if loaded_hist:
            history           = loaded_hist
            class_iou_history = loaded_ciou

    # ------------------------------------------------------------------
    # Training Loop
    # ------------------------------------------------------------------
    print("\nStarting training...")
    print("=" * 80)
    print(f"  Epochs:              {n_epochs}")
    print(f"  Batch size:          {batch_size}  (effective {batch_size * accum_steps} with accumulation)")
    print(f"  Learning rate:       {lr}")
    print(f"  Gradient clipping:   {grad_clip_norm}")
    print(f"  Augmentation:        ON")
    print("=" * 80)

    step = 0  # global step counter for gradient logging

    for epoch in range(start_epoch, n_epochs):
        model.train()
        train_losses  = []
        optimizer.zero_grad()

        train_pbar = tqdm(train_loader,
                          desc=f"Epoch {epoch+1}/{n_epochs} [Train]",
                          leave=False, unit="batch")

        for batch_idx, (imgs, labels) in enumerate(train_pbar):
            imgs, labels = imgs.to(device), labels.to(device)

            # Forward
            output = model(imgs)
            outputs = output['out']
            loss = loss_fct(outputs, labels)
            
            # If auxiliary loss is enabled and present
            if 'aux' in output:
                aux_loss = loss_fct(output['aux'], labels)
                loss = loss + 0.5 * aux_loss

            # Scale loss for gradient accumulation
            loss = loss / accum_steps
            loss.backward()

            # Accumulate gradients, update every `accum_steps` batches
            if (batch_idx + 1) % accum_steps == 0 or (batch_idx + 1) == len(train_loader):
                # --- Gradient Analysis ---
                mean_g, max_g = get_gradient_stats(model)
                grad_history['mean'].append(mean_g)
                grad_history['max'].append(max_g)

                # --- Gradient Clipping (Accuracy Improvement #3) ---
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)

                optimizer.step()
                optimizer.zero_grad()
                step += 1

            train_losses.append(loss.item() * accum_steps)   # unscale for logging
            train_pbar.set_postfix(loss=f"{loss.item() * accum_steps:.4f}")

        # Learning rate step
        scheduler.step()

        # ------------------------------------------------------------------
        # Validation
        # ------------------------------------------------------------------
        model.eval()
        val_losses = []
        val_pbar = tqdm(val_loader,
                        desc=f"Epoch {epoch+1}/{n_epochs} [Val]",
                        leave=False, unit="batch")
        with torch.no_grad():
            for imgs, labels in val_pbar:
                imgs, labels = imgs.to(device), labels.to(device)
                output  = model(imgs)
                outputs = output['out']
                loss = loss_fct(outputs, labels)
                val_losses.append(loss.item())
                val_pbar.set_postfix(loss=f"{loss.item():.4f}")

        # ------------------------------------------------------------------
        # Full Metric Evaluation (every 5 epochs + final epoch)
        # Val-only evaluation — skips train eval entirely to save time
        # ------------------------------------------------------------------
        do_full_eval = ((epoch + 1) % eval_every_n == 0) or (epoch == n_epochs - 1)

        if do_full_eval:
            print(f"  [Evaluating metrics for epoch {epoch+1}...]")
            # Val only (skip train eval — saves 60% of eval time)
            val_iou, val_dice, val_pix, val_cm = evaluate_metrics(
                model, val_loader, device, n_classes)
            train_iou  = history['train_iou'][-1]  if history['train_iou']  else 0.0
            train_dice = history['train_dice'][-1] if history['train_dice'] else 0.0
            train_pix  = history['train_pixel_acc'][-1] if history['train_pixel_acc'] else 0.0

            # Per-class IoU from a single val batch (fast)
            val_imgs, val_lbls = next(iter(val_loader))
            val_imgs, val_lbls = val_imgs.to(device), val_lbls.to(device)
            with torch.no_grad():
                val_out = model(val_imgs)['out']
            _, per_class_iou = compute_iou(val_out, val_lbls, num_classes=n_classes)
            class_iou_history.append(per_class_iou)
        else:
            # Skip heavy evaluation — carry forward last known values
            train_iou  = history['train_iou'][-1]  if history['train_iou']  else 0.0
            train_dice = history['train_dice'][-1] if history['train_dice'] else 0.0
            train_pix  = history['train_pixel_acc'][-1] if history['train_pixel_acc'] else 0.0
            val_iou    = history['val_iou'][-1]    if history['val_iou']    else 0.0
            val_dice   = history['val_dice'][-1]   if history['val_dice']   else 0.0
            val_pix    = history['val_pixel_acc'][-1] if history['val_pixel_acc'] else 0.0
            val_cm     = np.zeros((n_classes, n_classes), dtype=np.int64)


        # ------------------------------------------------------------------
        # Log history
        # ------------------------------------------------------------------
        history['train_loss'].append(np.mean(train_losses))
        history['val_loss'].append(np.mean(val_losses))
        history['train_iou'].append(train_iou)
        history['val_iou'].append(val_iou)
        history['train_dice'].append(train_dice)
        history['val_dice'].append(val_dice)
        history['train_pixel_acc'].append(train_pix)
        history['val_pixel_acc'].append(val_pix)

        current_lr = optimizer.param_groups[0]['lr']
        print(f"\nEpoch {epoch+1}/{n_epochs}")
        print(f"  LR: {current_lr:.2e}  |  Train Loss: {history['train_loss'][-1]:.4f}  |  Val Loss: {np.mean(val_losses):.4f}")
        print(f"  Train IoU: {train_iou:.4f}  |  Val IoU: {val_iou:.4f}")
        print(f"  Train Acc: {train_pix:.4f}  |  Val Acc: {val_pix:.4f}")

        # Per-class breakdown
        print("  Per-class Val IoU:")
        with torch.no_grad():
            p_out = model(imgs.to(device))['out']
        _, pcls = compute_iou(p_out, labels.to(device), num_classes=n_classes)
        for name, iou_val in zip(class_names, pcls):
            iou_str = f"{iou_val:.4f}" if not np.isnan(iou_val) else "N/A"
            print(f"    {name:<20}: {iou_str}")

        # Checkpoints
        save_checkpoint(model, optimizer, epoch, best_iou, history,
                        class_iou_history, output_dir)
        if val_iou > best_iou:
            best_iou = val_iou
            save_checkpoint(model, optimizer, epoch, best_iou, history,
                            class_iou_history, output_dir, filename="checkpoint_best.pth")

    # ------------------------------------------------------------------
    # Final Outputs
    # ------------------------------------------------------------------    # Saving final analytics data (No slow Matplotlib plots as requested)
    print("Saving final results with Pickle...")
    final_data = {
        "history": history,
        "class_iou_history": class_iou_history,
        "best_iou": best_iou,
        "final_epoch": epoch + 1
    }
    with open(os.path.join(output_dir, "final_analytics.pkl"), "wb") as f:
        pickle.dump(final_data, f)
    
    print(f"Saved analytics to: {os.path.join(output_dir, 'final_analytics.pkl')}")

    # Save final weights
    final_path = os.path.join(script_dir, "segmentation_head_deeplabv3.pth")
    torch.save(model.state_dict(), final_path)
    print(f"Saved final model to '{final_path}'")
    print("\n✓ Training complete!")
    print(f"  Best Val IoU reached: {best_iou:.4f}")
    print(f"  All outputs saved to: {output_dir}/")


if __name__ == "__main__":
    main()
