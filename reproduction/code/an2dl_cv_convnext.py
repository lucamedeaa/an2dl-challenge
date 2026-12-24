"""AN2DL CV member for timm backbones (ConvNeXt), trained on one cross-validation fold.

Same training protocol as an2dl_cv_member.py (head warm-up, full fine-tuning, AdamW,
cosine schedule, best checkpoint by validation weighted F1, resumable checkpoints).
Defaults reproduce the N02 recipe: ConvNeXt Base IN22K at 384 px, D4 augmentation,
backbone LR 1e-5, head LR 3e-4, weight decay 0.01, dropout 0.2, gradient clipping 1.0,
label smoothing 0.05, no class weights, effective batch 16.
Additions for large backbones:
  * timm models with ImageNet-22K weights (--model);
  * gradient accumulation (--accum-steps) to keep the effective batch size on small GPUs;
  * optional gradient checkpointing and stochastic depth (--drop-path);
  * test probabilities of the selected checkpoint (test_standard.csv, optional test_tta.csv);
  * optional self-training (--pseudo-dir): during fine-tuning every real mini-batch is
    followed by a mini-batch of test images with the soft labels of the fold's teacher
    (pseudo_fold_k.csv from an2dl_cv_teacher.py), weighted by teacher reliability and
    shown with a stronger augmentation than the real images (noisy student);
  * optional backbone initialization from a continued-pretraining checkpoint (--init-weights,
    e.g. backbone.pt from an2dl_diet_cp.py); only the classifier stays newly initialized;
  * optional continuous rotation (augmentation profiles ending in "rot", e.g. d4rot and
    standardrot): the profile without the suffix plus a uniform random angle in [0, 360),
    applied with mirror padding so that no empty corners appear;
  * optional brightness-invariant arcsinh stretch (--stretch-k > 0), applied to EVERY image
    (training, pseudo-labelled, validation and test) so that faint spiral arms gain contrast;
  * optional bulge masking (--bulge-mask-p > 0), training images only (real and pseudo-labelled):
    the bright core is sometimes hidden so the network must also use the arms.
  With both options at 0 (default) the behaviour is identical to the previous version.

Example:
    python -u an2dl_cv_convnext.py --root . --fold 0 --out results/cv_convnext_base/fold_0 --amp --tta
"""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torchvision
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF


class RandomQuarterTurn:
    def __call__(self, image):
        return TF.rotate(image, 90 * random.randrange(4))


class RandomContinuousRotation:
    """Rotation by a uniform random angle in [0, 360) degrees without empty corners.

    The image is first mirror-padded (reflect) by enough pixels that, after a bilinear
    rotation about its centre, the central crop of the original size contains only image
    content; that crop is returned. No black triangles appear in the corners.
    """

    def __call__(self, image):
        w, h = image.size
        # Half-diagonal of the output: the farthest corner from the centre at any angle.
        r = math.hypot(w, h) / 2
        px, py = math.ceil(r - w / 2) + 2, math.ceil(r - h / 2) + 2
        padded = TF.pad(image, [px, py, px, py], padding_mode='reflect')
        rotated = TF.rotate(padded, random.uniform(0.0, 360.0), interpolation=InterpolationMode.BILINEAR)
        return TF.center_crop(rotated, [h, w])


class RelativeAsinhStretch:
    """Arcsinh stretch of a [0, 1] tensor (C, H, W), relative to the image's own sky level.

    m = median of all RGB values (the sky, since most pixels are background),
    p = 99.5th percentile (the bright core). Output: asinh((x - m)+ / (k m)) / asinh((p - m) / (k m)).
    Multiplying the whole image by a constant c multiplies x, m and p by c, so the output does
    not change: global brightness differences between train and test are removed, while faint
    structure (the arms) gains contrast relative to the core. Smaller k = stronger stretch.
    """

    def __init__(self, k, quantile=0.995):
        self.k, self.quantile = k, quantile

    def __call__(self, x):
        m = x.median().clamp_min(1 / 255)
        p = torch.quantile(x.flatten(), self.quantile)
        scale = self.k * m
        y = torch.asinh((x - m).clamp_min(0) / scale) / torch.asinh((p - m).clamp_min(1 / 255) / scale)
        return y.clamp(0, 1)


class BulgeMask:
    """With probability p, cover the galaxy core with a disk of the per-channel median (background) colour.

    Centre: brightest point (7x7 smoothed) in the central half of the image.
    Radius: 1.2 x radius of the region above 70% of the core brightness, but at most 45% of the
    galaxy radius (region above 10%) and at most 10% of the image side, so that the arms (and most
    of a compact galaxy) always stay visible. Applied to training images only.
    """

    def __init__(self, p, core=0.7, scale=1.2, max_galaxy=0.45, max_side=0.10):
        self.p, self.core, self.scale, self.max_galaxy, self.max_side = p, core, scale, max_galaxy, max_side

    def __call__(self, x):
        if random.random() >= self.p:
            return x
        _, h, w = x.shape
        gray = x.mean(0)
        h0, w0 = h // 4, w // 4
        window = nn.functional.avg_pool2d(gray[h0:h - h0, w0:w - w0][None, None], 7, stride=1, padding=3)[0, 0]
        cy, cx = divmod(int(window.argmax()), window.shape[1])
        cy, cx = cy + h0, cx + w0
        sky, peak = gray.median(), window.max()
        r_core = math.sqrt((window > sky + self.core * (peak - sky)).sum().item() / math.pi)
        r_galaxy = math.sqrt((window > sky + 0.1 * (peak - sky)).sum().item() / math.pi)
        r = min(self.scale * r_core, self.max_galaxy * r_galaxy, self.max_side * min(h, w))
        if r < 3:
            return x
        yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
        disk = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
        x = x.clone()
        x[:, disk] = x.flatten(1).median(1).values[:, None]
        return x


def get_transforms(size, mean, std, profile="d4", interpolation="bicubic", stretch_k=0.0, mask_p=0.0):
    # Resize and normalization follow the pretrained weights; "d4" uses only the eight
    # flips/quarter turns of the square, the other profiles match the shared trainer.
    # A "rot" suffix (d4rot, standardrot) adds a continuous random rotation after the quarter turn.
    # stretch_k > 0: relative arcsinh stretch on every image (train AND val/test, so they stay consistent).
    # mask_p > 0: bulge masking, training transform only (applied after the stretch, before Normalize).
    rotate = profile.endswith("rot")
    if rotate:
        profile = profile[:-len("rot")]
    spin = [RandomContinuousRotation()] if rotate else []
    mode = InterpolationMode.BICUBIC if interpolation == "bicubic" else InterpolationMode.BILINEAR
    resize = transforms.Resize((size, size), interpolation=mode, antialias=True)
    stretch = [RelativeAsinhStretch(stretch_k)] if stretch_k > 0 else []
    mask = [BulgeMask(mask_p)] if mask_p > 0 else []
    normalize = [transforms.Normalize(mean, std)]
    common = [transforms.ToTensor(), *stretch, *mask, *normalize]
    val = transforms.Compose([resize, transforms.ToTensor(), *stretch, *normalize])
    if profile == "d4":
        train = transforms.Compose([resize, transforms.RandomHorizontalFlip(), RandomQuarterTurn(), *spin, *common])
        return train, val
    stronger = profile == "zoom"
    train = transforms.Compose([
        resize,
        transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
        RandomQuarterTurn(), *spin,
        transforms.RandomApply([transforms.RandomAffine(
            degrees=15 if stronger else 10, translate=(0.05, 0.05) if stronger else (0.03, 0.03),
            scale=(0.90, 1.10) if stronger else (0.97, 1.03),
            interpolation=InterpolationMode.BILINEAR)], p=0.5),
        transforms.RandomApply([transforms.ColorJitter(brightness=0.1, contrast=0.1)], p=0.5),
        *common,
        *([transforms.RandomErasing(p=0.15, scale=(0.005, 0.025), ratio=(0.5, 2.0), value=0)] if profile == "erase" else []),
    ])
    return train, val


class PseudoImages(Dataset):
    """Test images with soft targets and per-image weights from a fold-wise teacher."""

    def __init__(self, folder, frame, transform):
        self.folder, self.transform = folder, transform
        self.ids = frame.id.tolist()
        self.targets = torch.tensor(frame[[f'p_{i}' for i in range(10)]].to_numpy(), dtype=torch.float32)
        self.weights = torch.tensor(frame.weight.to_numpy(), dtype=torch.float32)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        with Image.open(self.folder / f'{self.ids[index]}.png') as image:
            return self.transform(image.convert('RGB')), self.targets[index], self.weights[index]


def endless(make_loader):
    epoch = 0
    while True:
        for batch in make_loader(epoch):
            yield batch
        epoch += 1


def build_model(name, classes, dropout, drop_path, pretrained):
    model = timm.create_model(name, pretrained=pretrained, num_classes=classes,
                              drop_rate=dropout, drop_path_rate=drop_path)
    # The head module holds dropout and the new linear layer; its final norm stays with the
    # backbone, so only the linear layer is trained during the head warm-up.
    head = model.head if isinstance(getattr(model, 'head', None), nn.Module) else model.get_classifier()
    blocks = [model.stages[-1]] if hasattr(model, 'stages') else []
    return model, head, blocks


def head_parameters(model, head):
    return list(model.get_classifier().parameters())


def seed_all(seed, deterministic):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic)


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def metrics(y, pred, labels):
    return {'accuracy': float(accuracy_score(y, pred)),
            'macro_f1': float(f1_score(y, pred, labels=labels, average='macro', zero_division=0)),
            'weighted_f1': float(f1_score(y, pred, labels=labels, average='weighted', zero_division=0))}


def run_epoch(model, head, blocks, loader, criterion, device, labels, phase,
              optimizer=None, scaler=None, amp=False, accum_steps=1, grad_clip=0.0, max_batches=None,
              pseudo=None, pseudo_weight=1.0):
    training = optimizer is not None
    model.train(training)
    if training and phase != 'fine_tune':
        model.eval()
        head.train()
        if phase == 'partial':
            for block in blocks:
                block.train()
    total_loss, n = torch.zeros((), device=device), 0
    ys, preds = [], []
    steps = len(loader) if max_batches is None else min(len(loader), max_batches)
    if training:
        optimizer.zero_grad(set_to_none=True)
    with torch.set_grad_enabled(training):
        for i, (x, y) in enumerate(loader):
            x = x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=amp and training):
                logits = model(x)
                loss = criterion(logits, y)
            if training:
                # Gradients of accum_steps mini-batches are summed before each update.
                scaler.scale(loss / accum_steps).backward()
                if pseudo is not None:
                    # Separate backward pass: memory stays that of one mini-batch.
                    xp, qp, wp = next(pseudo)
                    xp = xp.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
                    qp, wp = qp.to(device, non_blocking=True), wp.to(device, non_blocking=True)
                    with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=amp):
                        soft = -(qp * torch.log_softmax(model(xp).float(), 1)).sum(1)
                        pseudo_loss = (wp * soft).sum() / wp.sum().clamp_min(1e-6)
                    scaler.scale(pseudo_weight * pseudo_loss / accum_steps).backward()
                if (i + 1) % accum_steps == 0 or i + 1 == steps:
                    if grad_clip > 0:
                        scaler.unscale_(optimizer)
                        nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g['params']], grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
            total_loss += loss.detach().float() * len(y)
            n += len(y)
            ys.append(y.detach())
            preds.append(logits.detach().argmax(1))
            if training and (i + 1) % 50 == 0:
                running = (total_loss/n).item()
                if not np.isfinite(running):
                    raise RuntimeError('Non-finite loss; last committed checkpoint retained.')
                print(f'  batch {i+1}/{len(loader)} | loss {running:.4f}', flush=True)
            if i + 1 >= steps:
                break
    mean_loss = (total_loss/n).item()
    if not np.isfinite(mean_loss):
        raise RuntimeError('Non-finite loss; last committed checkpoint retained.')
    return {'loss': mean_loss, **metrics(torch.cat(ys).cpu().numpy(), torch.cat(preds).cpu().numpy(), labels)}


@torch.inference_mode()
def predict(model, loader, device, tta=False, max_batches=None):
    """Softmax probabilities (standard and optional 8-view D4 TTA) and the loader targets."""
    model.eval()
    targets, standard, augmented = [], [], []
    for i, (x, t) in enumerate(loader):
        x = x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
        p = model(x).float().softmax(1)
        standard.append(p.cpu().numpy())
        if tta:
            # The identity is already evaluated. Seven additional views only.
            q = p.clone()
            for flip in (False, True):
                z = x.flip(-1) if flip else x
                for k in range(4):
                    if not flip and k == 0:
                        continue
                    q.add_(model(torch.rot90(z, k, (-2, -1))).float().softmax(1))
            augmented.append((q / 8).cpu().numpy())
        targets.extend(t.tolist() if torch.is_tensor(t) else list(t))
        if max_batches is not None and i + 1 >= max_batches:
            break
    result = {'standard': np.concatenate(standard)}
    if augmented:
        result['tta'] = np.concatenate(augmented)
    return targets, result


class TestImages(Dataset):
    def __init__(self, folder, ids, transform):
        self.folder, self.ids, self.transform = folder, ids, transform

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        with Image.open(self.folder / f'{self.ids[index]}.png') as image:
            return self.transform(image.convert('RGB')), self.ids[index]


def check_probs(p, n):
    if p.shape[0] != n or not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1, atol=1e-4):
        raise ValueError('Invalid probability matrix.')


def atomic_write(path, writer):
    # Same-directory temporary file: previous committed checkpoint is kept until replacement.
    tmp = path.with_name(path.name + '.tmp')
    writer(tmp)
    os.replace(tmp, path)


def save_torch(path, payload):
    atomic_write(path, lambda tmp: torch.save(payload, tmp))


def save_json(path, payload):
    atomic_write(path, lambda tmp: tmp.write_text(json.dumps(payload, indent=2)))


def save_csv(path, df, index=False):
    atomic_write(path, lambda tmp: df.to_csv(tmp, index=index))


def load_torch(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def fingerprint(dataset):
    cols = ['id', 'label'] + (['group_id'] if 'group_id' in dataset.samples else [])
    return hashlib.sha256(dataset.samples[cols].to_csv(index=False).encode()).hexdigest()


def configure_phase(model, head, blocks, phase, args, epochs, amp):
    trainable_head = head_parameters(model, head)
    for param in model.parameters():
        param.requires_grad_(phase == 'fine_tune')
    for param in trainable_head:
        param.requires_grad_(True)
    if phase == 'partial':
        for block in blocks:
            for param in block.parameters():
                param.requires_grad_(True)
    head_ids = {id(p) for p in trainable_head}
    if phase == 'head':
        groups = [{'params': trainable_head, 'lr': args.head_lr}]
    else:
        groups = [{'params': [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids],
                   'lr': args.backbone_lr},
                  {'params': trainable_head, 'lr': args.fine_head_lr}]
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    scheduler = None if phase == 'head' else torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    return optimizer, scheduler, scaler


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', type=Path, default=Path.cwd())
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--fold', type=int, required=True, choices=range(5), help='Validation fold; the other four are used for training')
    p.add_argument('--folds-file', type=str, default='data/cv_folds.csv', help='Fold manifest, relative to --root')
    p.add_argument('--model', default='convnext_base.fb_in22k_ft_in1k_384', help='timm model name with pretrained tag')
    p.add_argument('--metric', choices=['macro_f1', 'weighted_f1', 'accuracy'], default='weighted_f1')
    p.add_argument('--batch-size', type=int, default=8, help='Mini-batch size per forward pass')
    p.add_argument('--accum-steps', type=int, default=2, help='Mini-batches per optimizer step; effective batch = batch-size x accum-steps')
    p.add_argument('--size', type=int, default=384)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--head-epochs', type=int, default=3)
    p.add_argument('--partial-epochs', type=int, default=0, help='Optional extra last-stage-only phase before full fine-tuning')
    p.add_argument('--epochs', type=int, default=20, help='Full fine-tuning epochs')
    p.add_argument('--head-lr', type=float, default=3e-4)
    p.add_argument('--backbone-lr', type=float, default=1e-5)
    p.add_argument('--fine-head-lr', type=float, default=3e-4)
    p.add_argument('--weight-decay', type=float, default=.01)
    p.add_argument('--dropout', type=float, default=.2)
    p.add_argument('--drop-path', type=float, default=0.0, help='Stochastic depth rate of the backbone')
    p.add_argument('--label-smoothing', type=float, default=.05)
    p.add_argument('--grad-clip', type=float, default=1.0, help='Max gradient norm; zero disables clipping')
    p.add_argument('--patience', type=int, default=7)
    p.add_argument('--augmentation', choices=['d4', 'standard', 'zoom', 'erase', 'd4rot', 'standardrot'], default='d4')
    p.add_argument('--weighted', action='store_true', help='Inverse square-root frequency weights in training loss')
    p.add_argument('--amp', action='store_true', help='CUDA FP16 training; evaluation always FP32')
    p.add_argument('--grad-checkpoint', action='store_true', help='Recompute activations in backward to save GPU memory')
    p.add_argument('--deterministic', action='store_true')
    p.add_argument('--tta', action='store_true', help='Also export 8-view TTA validation predictions')
    p.add_argument('--test-modes', choices=['none', 'standard', 'both'], default='standard',
                   help='Test probabilities exported with the selected checkpoint')
    p.add_argument('--pseudo-dir', type=Path, default=None, help='Folder with pseudo_fold_k.csv from an2dl_cv_teacher.py')
    p.add_argument('--pseudo-ratio', type=float, default=1.0, help='Pseudo-labelled images per real image in each step')
    p.add_argument('--pseudo-weight', type=float, default=1.0, help='Weight of the pseudo-label loss')
    p.add_argument('--pseudo-min-conf', type=float, default=0.0, help='Drop pseudo-labels below this teacher confidence')
    p.add_argument('--pseudo-augmentation', choices=['d4', 'standard', 'zoom', 'erase', 'd4rot', 'standardrot'], default='standard',
                   help='Augmentation of the pseudo-labelled images (stronger than the real ones: noisy student)')
    p.add_argument('--init-weights', type=Path, default=None,
                   help='Backbone weights to start from (a torch file with a "model" state dict, e.g. from an2dl_diet_cp.py)')
    p.add_argument('--stretch-k', type=float, default=0.0,
                   help='Relative arcsinh stretch on all images (train, val, test); 0 disables, e.g. 2')
    p.add_argument('--bulge-mask-p', type=float, default=0.0,
                   help='Probability of hiding the galaxy core in training images; 0 disables, e.g. 0.3')
    p.add_argument('--checkpoint-every', type=int, default=3)
    p.add_argument('--resume', action='store_true', help='Resume same config from last.pt; if training finished, regenerate missing exports')
    p.add_argument('--max-epochs-this-run', type=int, default=0, help='Stop cleanly after N completed epochs; zero = unlimited')
    p.add_argument('--smoke', action='store_true', help='One epoch and a few batches per phase, timing and memory only')
    p.add_argument('--random-init', action='store_true', help='Offline smoke testing only')
    args = p.parse_args()
    if args.random_init and not args.smoke:
        p.error('--random-init requires --smoke')
    if min(args.batch_size, args.accum_steps, args.size, args.head_epochs, args.epochs, args.patience, args.checkpoint_every) < 1 \
            or min(args.workers, args.partial_epochs, args.max_epochs_this_run) < 0:
        p.error('Invalid training configuration')
    if not all(np.isfinite(x) and x > 0 for x in (args.head_lr, args.backbone_lr, args.fine_head_lr)) \
            or not 0 <= args.dropout < 1 or not 0 <= args.drop_path < 1 or not 0 <= args.label_smoothing <= 1 \
            or not np.isfinite(args.weight_decay) or args.weight_decay < 0 or args.grad_clip < 0 \
            or args.pseudo_ratio <= 0 or args.pseudo_weight < 0 or not 0 <= args.pseudo_min_conf < 1 \
            or not (np.isfinite(args.stretch_k) and args.stretch_k >= 0) or not 0 <= args.bulge_mask_p <= 1:
        p.error('Invalid learning rate or regularization')
    return args


def load_folds(root, args, train_transform, val_transform):
    from src.data import GalaxyDataset
    folds_path = root / args.folds_file
    folds = pd.read_csv(folds_path)
    manifest = pd.read_csv(root / 'data/train_manifest.csv')
    clean_ids = set(manifest.loc[manifest['keep_clean'], 'id'])
    if not folds['id'].is_unique or set(folds['id']) != clean_ids:
        raise ValueError('cv_folds.csv does not match the clean images of the manifest.')
    if set(folds['fold']) != set(range(5)):
        raise ValueError('cv_folds.csv must contain exactly folds 0-4.')
    train = GalaxyDataset(root, 'train', policy='clean', transform=train_transform)
    val = GalaxyDataset(root, 'validation', policy='clean', transform=val_transform)
    cols = ['id', 'label', 'group_id']
    train.samples = folds.loc[folds['fold'] != args.fold, cols].reset_index(drop=True)
    val.samples = folds.loc[folds['fold'] == args.fold, cols].reset_index(drop=True)
    if set(train.samples.id) & set(val.samples.id):
        raise ValueError('Training and validation IDs overlap.')
    if set(train.samples.group_id) & set(val.samples.group_id):
        raise ValueError('Training and validation groups overlap.')
    if len(train) + len(val) != len(folds):
        raise ValueError('Training and validation do not cover all fold images.')
    return folds_path, train, val


def export_test(model, root, out, transform, device, args, signature):
    sample = pd.read_csv(root / 'data/raw/sample_submission.csv', dtype={'id': str})
    ids = sample.id.tolist()
    if len(ids) != len(set(ids)):
        raise ValueError('Invalid sample_submission.csv')
    if args.smoke:
        ids = ids[:2 * args.batch_size]
    loader = DataLoader(TestImages(root / 'data/raw/test', ids, transform), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.workers, pin_memory=device.type == 'cuda')
    start = time.monotonic()
    _, probs = predict(model, loader, device, tta=args.test_modes == 'both')
    print(f'Test inference: {len(ids)} images | {time.monotonic()-start:.1f}s', flush=True)
    for mode, p in probs.items():
        check_probs(p, len(ids))
        if args.smoke:
            continue
        df = pd.DataFrame(p, columns=[f'p_{i}' for i in range(p.shape[1])])
        df.insert(0, 'id', ids)
        save_csv(out / f'test_{mode}.csv', df)
        save_json(out / f'test_{mode}_metadata.json',
                  {**signature, 'mode': mode, 'ids': hashlib.sha256('\n'.join(ids).encode()).hexdigest()})


def train_member():
    args = parse_args()
    if args.deterministic:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    root = args.root.resolve()
    out = args.out.resolve()
    sys.path.insert(0, str(root))
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    if args.amp and device.type != 'cuda':
        raise SystemExit('--amp requires CUDA')
    seed_all(args.seed, args.deterministic)

    # Normalization statistics belong to the pretrained weights, not to the dataset.
    data_cfg = timm.get_pretrained_cfg(args.model)
    data_cfg = data_cfg.to_dict() if data_cfg is not None else {}
    mean, std = list(data_cfg.get('mean', (0.485, 0.456, 0.406))), list(data_cfg.get('std', (0.229, 0.224, 0.225)))
    interpolation = data_cfg.get('interpolation', 'bicubic')
    train_transform, val_transform = get_transforms(args.size, mean, std, args.augmentation, interpolation,
                                                    args.stretch_k, args.bulge_mask_p)
    folds_path, train, val = load_folds(root, args, train_transform, val_transform)

    labels = sorted(train.samples['label'].astype(int).unique().tolist())
    if labels != list(range(len(labels))) or set(val.samples['label'].astype(int)) != set(labels):
        raise ValueError('Expected contiguous class IDs starting at zero and all classes in validation.')
    counts = train.samples.label.value_counts().reindex(labels).to_numpy()
    print(f'Device: {device} | Fold {args.fold} | Train: {len(train)} | Validation: {len(val)}', flush=True)
    print('Training class counts:', dict(zip(labels, counts.tolist())), flush=True)

    stages = [('head', args.head_epochs)] + ([('partial', args.partial_epochs)] if args.partial_epochs else []) + [('fine_tune', args.epochs)]
    if args.smoke:
        stages = [(name, 1) for name, _ in stages]
    # Session-specific arguments are excluded from the resume identity.
    identity = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
                if k not in ('root', 'out', 'resume', 'max_epochs_this_run', 'checkpoint_every', 'workers', 'test_modes')}
    # The new options enter the identity only when enabled, so runs made with the previous
    # version of this script can still be resumed.
    for key in ('stretch_k', 'bulge_mask_p'):
        if not identity[key]:
            identity.pop(key)
    pseudo_frame = None
    if args.pseudo_dir is not None:
        pseudo_path = args.pseudo_dir.resolve() / f'pseudo_fold_{args.fold}.csv'
        pseudo_frame = pd.read_csv(pseudo_path, dtype={'id': str})
        pseudo_frame = pseudo_frame[pseudo_frame.confidence >= args.pseudo_min_conf].reset_index(drop=True)
        identity['pseudo_sha256'] = sha256(pseudo_path)
        print(f'Pseudo-labels: {len(pseudo_frame)} test images | mean weight {pseudo_frame.weight.mean():.3f}', flush=True)
    if args.init_weights is not None:
        identity['init_sha256'] = sha256(args.init_weights.resolve())
    identity.update({'schema': 1, 'folds_sha256': sha256(folds_path),
                     'train_fingerprint': fingerprint(train), 'val_fingerprint': fingerprint(val),
                     'labels': labels, 'class_counts': counts.tolist(), 'train_samples': len(train),
                     'val_samples': len(val), 'device': device.type, 'mean': mean, 'std': std,
                     'interpolation': interpolation})
    environment = {'torch': str(torch.__version__), 'torchvision': str(torchvision.__version__), 'timm': str(timm.__version__),
                   'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else None}

    last = out / 'last.pt'
    state = None
    finished = (out / 'best.pt').is_file() and (out / 'metrics.json').is_file()
    if args.resume and not finished:
        if not last.is_file():
            raise FileNotFoundError(f'No committed checkpoint at {last}. Use a new output directory if no epoch completed.')
        state = load_torch(last)
        if state['identity'] != identity:
            diff = {k: (state['identity'].get(k), v) for k, v in identity.items() if state['identity'].get(k) != v}
            raise ValueError(f'Resume configuration mismatch: {diff}')
        if state['environment'] != environment:
            print(f'WARNING: environment changed: {state["environment"]} -> {environment}', flush=True)
        if not (out / state['best_file']).is_file():
            raise FileNotFoundError('Best checkpoint referenced by last.pt is missing.')
    elif not args.resume and out.exists():
        if (out / 'metrics.json').exists() or (out / 'history.csv').exists() or last.exists():
            raise FileExistsError(f'{out} already contains committed results. Use --resume or a new directory.')
        cfg_path = out / 'config.json'
        if cfg_path.exists():
            previous = json.loads(cfg_path.read_text())
            if any(previous.get(k) != v for k, v in identity.items()):
                raise ValueError('Uncommitted run has a different configuration.')
        elif any(out.iterdir()):
            raise FileExistsError(f'Unrecognized files in {out}. Use a new directory.')
        print('Restarting before first committed epoch.', flush=True)
    elif not out.exists():
        out.mkdir(parents=True)

    model, head, blocks = build_model(args.model, len(labels), args.dropout, args.drop_path,
                                      pretrained=state is None and not finished and not args.random_init)
    if args.init_weights is not None and state is None and not finished:
        weights = load_torch(args.init_weights.resolve())['model']
        head_ids = {id(q) for q in model.get_classifier().parameters()}
        classifier = {name for name, param in model.named_parameters() if id(param) in head_ids}
        weights = {k: v for k, v in weights.items() if k not in classifier}
        missing, unexpected = model.load_state_dict(weights, strict=False)
        if set(missing) != classifier or unexpected:
            raise ValueError(f'Backbone weights do not match the model: missing {missing}, unexpected {unexpected}')
        print(f'Backbone initialized from {args.init_weights} ({len(weights)} tensors)', flush=True)
    if args.grad_checkpoint:
        model.set_grad_checkpointing(True)
    model.to(device).to(memory_format=torch.channels_last)
    params = sum(x.numel() for x in model.parameters())
    print(f'{args.model} | {params:,} parameters | {args.size}px | batch {args.batch_size} x {args.accum_steps} | AMP={args.amp}', flush=True)

    pin = device.type == 'cuda'

    def loader(dataset, shuffle, seed):
        return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle,
                          generator=torch.Generator().manual_seed(seed), worker_init_fn=seed_worker,
                          num_workers=args.workers, pin_memory=pin, persistent_workers=False)

    if finished:
        # Training already completed: only regenerate missing test exports.
        model.load_state_dict(load_torch(out / 'best.pt')['model'])
        signature = {'checkpoint': sha256(out / 'best.pt'), 'config': sha256(out / 'config.json'), 'model': args.model}
        if args.test_modes != 'none':
            export_test(model, root, out, val_transform, device, args, signature)
        return

    if state is None:
        save_json(out / 'config.json', {**identity, **environment, 'root': str(root), 'out': str(out), 'parameters': params,
                                        'optimizer': 'AdamW', 'effective_batch': args.batch_size * args.accum_steps,
                                        'stages': stages})
    weights = None
    if args.weighted:
        w = 1 / np.sqrt(counts)
        weights = torch.tensor(w/w.mean(), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=args.label_smoothing)
    val_criterion = nn.CrossEntropyLoss()

    pseudo_iter = None
    if pseudo_frame is not None:
        pseudo_tf, _ = get_transforms(args.size, mean, std, args.pseudo_augmentation, interpolation,
                                      args.stretch_k, args.bulge_mask_p)
        pseudo_set = PseudoImages(root / 'data/raw/test', pseudo_frame, pseudo_tf)
        pseudo_batch = max(1, round(args.batch_size * args.pseudo_ratio))
        pseudo_iter = endless(lambda e: DataLoader(pseudo_set, batch_size=pseudo_batch, shuffle=True, drop_last=True,
                                                   generator=torch.Generator().manual_seed(args.seed + 7 * e),
                                                   worker_init_fn=seed_worker, num_workers=args.workers, pin_memory=pin))
    history = state['history'] if state else []
    best = state['best'] if state else -float('inf')
    best_file = state['best_file'] if state else None
    completed = 0
    session_start = time.monotonic()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    # Random streams depend on the absolute phase/epoch, so a restart replays the same epoch.
    start_stage = state['stage'] + int(state['phase_done']) if state else 0
    if state:
        save_csv(out / 'history.csv', pd.DataFrame(history))
        print(f'Resuming after {state["phase"]} epoch {state["epoch"]}; best={best:.4f}', flush=True)
    for stage_idx in range(start_stage, len(stages)):
        phase, epochs = stages[stage_idx]
        continuing = state is not None and stage_idx == state['stage'] and not state['phase_done']
        if continuing:
            model.load_state_dict(state['model'])
        elif best_file:
            model.load_state_dict(load_torch(out / best_file)['model'])
        optimizer, scheduler, scaler = configure_phase(model, head, blocks, phase, args, epochs, args.amp)
        if continuing:
            optimizer.load_state_dict(state['optimizer'])
            if scheduler is not None:
                scheduler.load_state_dict(state['scheduler'])
            scaler.load_state_dict(state['scaler'])
            stale, start_epoch = state['stale'], state['epoch'] + 1
        else:
            stale, start_epoch = 0, 1
        state = None
        print(f'Phase {phase} | trainable={sum(p.numel() for p in model.parameters() if p.requires_grad):,}', flush=True)
        for epoch in range(start_epoch, epochs + 1):
            start = time.monotonic()
            epoch_seed = args.seed + 100000 * (stage_idx + 1) + epoch
            seed_all(epoch_seed, args.deterministic)
            cap = 2 * args.accum_steps if args.smoke else None
            train_stats = run_epoch(model, head, blocks, loader(train, True, epoch_seed), criterion, device, labels, phase,
                                    optimizer, scaler, args.amp, args.accum_steps, args.grad_clip, cap,
                                    pseudo_iter if phase == 'fine_tune' else None, args.pseudo_weight)
            val_stats = run_epoch(model, head, blocks, loader(val, False, epoch_seed + 50000), val_criterion, device,
                                  labels, phase, max_batches=cap)
            score = val_stats[args.metric]
            improved = score > best
            if improved:
                best, stale = score, 0
                best_file = f'best_{stage_idx}_{epoch:03d}.pt'
                save_torch(out / best_file, {'model': model.state_dict(), 'phase': phase, 'epoch': epoch, 'score': score})
            else:
                stale += 1
            row = {'phase': phase, 'epoch': epoch, 'seconds': round(time.monotonic()-start, 2),
                   'lr': optimizer.param_groups[0]['lr'], 'head_lr': optimizer.param_groups[-1]['lr'], 'best': improved,
                   **{'train_'+k: v for k, v in train_stats.items()}, **{'val_'+k: v for k, v in val_stats.items()}}
            history.append(row)
            if scheduler is not None:
                scheduler.step()
            phase_done = epoch == epochs or (phase == 'fine_tune' and stale >= args.patience)
            pause = bool(args.max_epochs_this_run and completed + 1 >= args.max_epochs_this_run)
            commit = epoch == 1 or epoch % args.checkpoint_every == 0 or phase_done or pause
            if commit:
                save_torch(last, {'identity': identity, 'environment': environment, 'stage': stage_idx, 'phase': phase,
                                  'epoch': epoch, 'phase_done': phase_done, 'model': model.state_dict(),
                                  'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict() if scheduler else None,
                                  'scaler': scaler.state_dict(), 'stale': stale, 'best': best, 'best_file': best_file,
                                  'history': history})
                for obsolete in out.glob('best_*_*.pt'):
                    if obsolete.name != best_file:
                        obsolete.unlink(missing_ok=True)
                save_csv(out / 'history.csv', pd.DataFrame(history))
            memory = f' | {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB' if device.type == 'cuda' else ''
            print(f'{phase} {epoch:02d} | train loss {train_stats["loss"]:.4f} | train acc {train_stats["accuracy"]:.4f} | '
                  f'val loss {val_stats["loss"]:.4f} | acc {val_stats["accuracy"]:.4f} | macro F1 {val_stats["macro_f1"]:.4f} | '
                  f'weighted F1 {val_stats["weighted_f1"]:.4f} | {row["seconds"]:.1f}s{memory}'
                  + (' | BEST' if improved else '') + (' | CHECKPOINT' if commit else ''), flush=True)
            completed += 1
            if args.max_epochs_this_run and completed >= args.max_epochs_this_run:
                print('Paused at committed epoch. Re-run with --resume.', flush=True)
                return
            if phase_done:
                if epoch < epochs:
                    print('Early stopping.', flush=True)
                break

    best_state = load_torch(out / best_file)
    model.load_state_dict(best_state['model'])
    if args.smoke:
        # Timing of a full epoch can be estimated from the seconds per mini-batch.
        per_batch = history[-1]['seconds'] / (2 * 2 * args.accum_steps)
        estimate = per_batch * (np.ceil(len(train) / args.batch_size) + np.ceil(len(val) / args.batch_size))
        print(f'Approximate seconds per full epoch: {estimate:.0f}', flush=True)
        _, probs = predict(model, loader(val, False, args.seed), device, args.tta, max_batches=2)
        for p in probs.values():
            check_probs(p, len(p))
        export_test(model, root, out, val_transform, device, args, {})
        for f in out.glob('*.pt'):
            f.unlink(missing_ok=True)
        print('SMOKE PASSED: partial-batch metrics are not performance estimates.', flush=True)
        return

    summary = {'fold': args.fold, 'model': args.model, 'selected_by': args.metric, 'best_phase': best_state['phase'],
               'best_epoch': best_state['epoch'], 'parameters': params,
               'training_seconds': round(sum(r['seconds'] for r in history), 2), 'best_checkpoint': 'best.pt'}
    if device.type == 'cuda':
        summary['peak_memory_gib'] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    save_torch(out / 'best.pt', best_state)
    ys, probs = predict(model, loader(val, False, args.seed), device, args.tta)
    for name, p in probs.items():
        pred = p.argmax(1)
        summary[name] = metrics(ys, pred, labels)
        save_csv(out / f'{name}_class_report.csv', pd.DataFrame(classification_report(ys, pred, labels=labels, output_dict=True, zero_division=0)).T, index=True)
        save_csv(out / f'{name}_confusion.csv', pd.DataFrame(confusion_matrix(ys, pred, labels=labels), index=labels, columns=labels), index=True)
        predictions = pd.DataFrame({'id': val.samples.id.to_numpy(), 'label': ys, 'pred': pred})
        for i in labels:
            predictions[f'p_{i}'] = p[:, i]
        save_csv(out / f'{name}_predictions.csv', predictions)
    summary['current_session_wall_seconds'] = round(time.monotonic()-session_start, 2)
    save_json(out / 'metrics.json', summary)
    last.unlink(missing_ok=True)
    (out / best_file).unlink(missing_ok=True)
    print(json.dumps(summary, indent=2), flush=True)

    if args.test_modes != 'none':
        signature = {'checkpoint': sha256(out / 'best.pt'), 'config': sha256(out / 'config.json'), 'model': args.model}
        export_test(model, root, out, val_transform, device, args, signature)


if __name__ == '__main__':
    train_member()
