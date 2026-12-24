"""AN2DL CV member, training di rete su fold di cross-validation. 
         copia di train_member da an2dl_cnn_ensemble_lean.py; train/validation da data/cv_folds.csv.
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.models import (ResNet50_Weights, resnet50, Inception_V3_Weights,
                                inception_v3, EfficientNet_B0_Weights, efficientnet_b0,
                                EfficientNet_B2_Weights, efficientnet_b2,
                                EfficientNet_B3_Weights, efficientnet_b3,
                                DenseNet121_Weights, densenet121,
                                ResNeXt50_32X4D_Weights, resnext50_32x4d)
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF


class RandomQuarterTurn:
    def __call__(self, image):
        return TF.rotate(image, 90 * random.randrange(4))


def get_transforms(size, profile="standard"):
    # Same train/validation transforms as R01.
    common = [transforms.ToTensor(), transforms.Normalize(
        [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    stronger = profile == "zoom"
    train = transforms.Compose([
        transforms.Resize((size, size), antialias=True),
        transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
        RandomQuarterTurn(),
        transforms.RandomApply([transforms.RandomAffine(
            degrees=15 if stronger else 10, translate=(0.05, 0.05) if stronger else (0.03, 0.03),
            scale=(0.90, 1.10) if stronger else (0.97, 1.03),
            interpolation=InterpolationMode.BILINEAR)], p=0.5),
        transforms.RandomApply([transforms.ColorJitter(brightness=0.1, contrast=0.1)], p=0.5),
        *common,
        *([transforms.RandomErasing(p=0.15, scale=(0.005, 0.025), ratio=(0.5, 2.0), value=0)] if profile == "erase" else []),
    ])
    val = transforms.Compose([transforms.Resize((size, size), antialias=True), *common])
    return train, val


def build_model(arch, classes, dropout, pretrained):
    if arch == 'resnet50':
        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, classes))
        return model, model.fc, [model.layer4]
    if arch == 'inception_v3':
        # torchvision requires aux_logits during pretrained weight loading.
        model = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1 if pretrained else None,
                             transform_input=True, init_weights=False)
        model.aux_logits = False
        model.AuxLogits = None
        model.dropout = nn.Identity()
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, classes))
        return model, model.fc, [model.Mixed_7a, model.Mixed_7b, model.Mixed_7c]
    efficientnets = {
        'efficientnet_b0': (efficientnet_b0, EfficientNet_B0_Weights.IMAGENET1K_V1),
        'efficientnet_b2': (efficientnet_b2, EfficientNet_B2_Weights.IMAGENET1K_V1),
        'efficientnet_b3': (efficientnet_b3, EfficientNet_B3_Weights.IMAGENET1K_V1),
    }
    if arch in efficientnets:
        constructor, weights = efficientnets[arch]
        model = constructor(weights=weights if pretrained else None)
        model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.classifier[-1].in_features, classes))
        return model, model.classifier, list(model.features.children())[-2:]
    if arch == 'densenet121':
        model = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
        model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.classifier.in_features, classes))
        return model, model.classifier, [model.features.denseblock4, model.features.norm5]
    if arch == 'resnext50':
        model = resnext50_32x4d(weights=ResNeXt50_32X4D_Weights.IMAGENET1K_V2 if pretrained else None)
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, classes))
        return model, model.fc, [model.layer4]
    raise ValueError(arch)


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
              optimizer=None, scaler=None, amp=False, freeze_bn=False, max_batches=None):
    training = optimizer is not None
    model.train(training)
    if training and phase != 'fine_tune':
        model.eval()
        head.train()
        if phase == 'partial':
            for block in blocks:
                block.train()
    if training and freeze_bn:
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
    total_loss, n = torch.zeros((), device=device), 0
    ys, preds = [], []
    with torch.set_grad_enabled(training):
        for i, (x, y) in enumerate(loader):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=amp and training):
                logits = model(x)
                loss = criterion(logits, y)
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.detach().float() * len(y)
            n += len(y)
            ys.append(y.detach())
            preds.append(logits.detach().argmax(1))
            if training and (i + 1) % 25 == 0:
                running = (total_loss/n).item()
                if not np.isfinite(running):
                    raise RuntimeError('Non-finite loss; last committed checkpoint retained.')
                print(f'  batch {i+1}/{len(loader)} | loss {running:.4f}', flush=True)
            if max_batches is not None and i + 1 >= max_batches:
                break
    mean_loss = (total_loss/n).item()
    if not np.isfinite(mean_loss):
        raise RuntimeError('Non-finite loss; last committed checkpoint retained.')
    return {'loss': mean_loss, **metrics(torch.cat(ys).cpu().numpy(), torch.cat(preds).cpu().numpy(), labels)}


@torch.inference_mode()
def evaluate_both(model, loader, device, labels, tta=False):
    model.eval()
    ys, standard, augmented = [], [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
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
        ys.extend(y.tolist())
    result = {}
    for name, chunks in [('standard', standard), ('tta', augmented)]:
        if chunks:
            probs = np.concatenate(chunks)
            pred = probs.argmax(1)
            result[name] = (metrics(ys, pred, labels), ys, pred, probs)
    return result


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


def fingerprint(dataset):
    cols = ['id', 'label'] + (['group_id'] if 'group_id' in dataset.samples else [])
    return hashlib.sha256(dataset.samples[cols].to_csv(index=False).encode()).hexdigest()


def configure_phase(model, head, blocks, phase, args, epochs, amp):
    for param in model.parameters():
        param.requires_grad_(phase == 'fine_tune')
    for param in head.parameters():
        param.requires_grad_(True)
    if phase == 'partial':
        for block in blocks:
            for param in block.parameters():
                param.requires_grad_(True)
    head_ids = {id(p) for p in head.parameters()}
    if phase == 'head':
        groups = [{'params': list(head.parameters()), 'lr': args.head_lr}]
    else:
        groups = [{'params': [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids],
                   'lr': args.backbone_lr},
                  {'params': list(head.parameters()), 'lr': args.fine_head_lr}]
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    scheduler = None if phase == 'head' else torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    return optimizer, scheduler, scaler


def train_member():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path.cwd())
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--arch', choices=['resnet50', 'inception_v3', 'efficientnet_b0', 'efficientnet_b2', 'efficientnet_b3', 'densenet121', 'resnext50'], default='resnet50')
    p.add_argument('--policy', choices=['clean', 'strict_clean'], default='clean')
    p.add_argument('--metric', choices=['macro_f1', 'weighted_f1', 'accuracy'], default='weighted_f1')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--size', type=int, default=None, help='Default: 299 for Inception, 224 otherwise')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--head-epochs', type=int, default=3)
    p.add_argument('--partial-epochs', type=int, default=0, help='Optional extra last-block-only phase before full fine-tuning')
    p.add_argument('--epochs', type=int, default=25, help='Full fine-tuning epochs')
    p.add_argument('--head-lr', type=float, default=1e-3)
    p.add_argument('--backbone-lr', type=float, default=1e-5)
    p.add_argument('--fine-head-lr', type=float, default=1e-4)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--dropout', type=float, default=.3)
    p.add_argument('--label-smoothing', type=float, default=.05)
    p.add_argument('--patience', type=int, default=7)
    p.add_argument("--augmentation", choices=["standard", "zoom", "erase"], default="standard")
    p.add_argument('--weighted', action='store_true', help='Inverse square-root frequency weights in training loss')
    p.add_argument('--freeze-bn', action='store_true', help='Freeze BN running statistics in all training phases')
    p.add_argument('--amp', action='store_true', help='CUDA FP16 training; evaluation always FP32')
    p.add_argument('--deterministic', action='store_true', help='Require deterministic algorithms; may be slower or fail on unsupported ops')
    p.add_argument('--tta', action='store_true')
    p.add_argument('--checkpoint-every', type=int, default=3, help='Full resume checkpoint interval; phase boundaries always saved')
    p.add_argument('--resume', action='store_true', help='Resume same config from last.pt; if training finished, regenerate missing final exports')
    p.add_argument('--max-epochs-this-run', type=int, default=0, help='Stop cleanly after N completed epochs, for testing/resume; zero = unlimited')
    p.add_argument('--smoke', action='store_true', help='One epoch, two batches per phase; no performance estimates')
    p.add_argument('--random-init', action='store_true', help='Offline smoke testing only')
    p.add_argument('--fold', type=int, required=True, choices=range(5),
                   help='Fold usato come validation (0-4); gli altri 4 fanno da train')
    p.add_argument('--folds-file', type=str, default='data/cv_folds.csv',
                   help='Fold manifest, percorso relativo a --root')
    args = p.parse_args()
    if args.policy != 'clean':
        p.error('La cross-validation usa solo la policy clean (vedi piano)')
    args.size = args.size or (299 if args.arch == 'inception_v3' else 224)
    if args.random_init and not args.smoke:
        p.error('--random-init requires --smoke')
    if min(args.batch_size, args.size, args.head_epochs, args.epochs, args.patience, args.checkpoint_every) < 1 or min(args.workers, args.partial_epochs, args.max_epochs_this_run) < 0:
        p.error('Invalid training configuration')
    if args.arch == 'inception_v3' and args.size < 75:
        p.error('Inception requires size >= 75')
    if not all(np.isfinite(x) and x > 0 for x in (args.head_lr, args.backbone_lr, args.fine_head_lr)) or not 0 <= args.dropout < 1 or not 0 <= args.label_smoothing <= 1 or not np.isfinite(args.weight_decay) or args.weight_decay < 0:
        p.error('Invalid learning rate or regularization')
    if args.deterministic:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    root = args.root.resolve()
    out = args.out.resolve()
    sys.path.insert(0, str(root))
    from src.data import GalaxyDataset
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    if args.amp and device.type != 'cuda':
        p.error('--amp requires CUDA')
    seed_all(args.seed, args.deterministic)
    train_transform, val_transform = get_transforms(args.size, args.augmentation)
    
    # --- Cross-validation: train = fold != k, validation = fold == k ---
    folds_path = root / args.folds_file
    folds = pd.read_csv(folds_path)
    manifest = pd.read_csv(root / 'data/train_manifest.csv')
    clean_ids = set(manifest.loc[manifest['keep_clean'], 'id'])
    if not folds['id'].is_unique or set(folds['id']) != clean_ids:
        raise ValueError('cv_folds.csv non corrisponde alle immagini clean del manifest.')
    if set(folds['fold']) != set(range(5)):
        raise ValueError('cv_folds.csv deve contenere esattamente i fold 0-4.')
    train = GalaxyDataset(root, 'train', policy='clean', transform=train_transform)
    val = GalaxyDataset(root, 'validation', policy='clean', transform=val_transform)
    cols = ['id', 'label', 'group_id']
    train.samples = folds.loc[folds['fold'] != args.fold, cols].reset_index(drop=True)
    val.samples = folds.loc[folds['fold'] == args.fold, cols].reset_index(drop=True)

    labels = sorted(train.samples['label'].astype(int).unique().tolist())
    if labels != list(range(len(labels))) or set(val.samples['label'].astype(int)) != set(labels):
        raise ValueError('Expected contiguous class IDs starting at zero and all classes in validation.')
    if set(train.samples.id) & set(val.samples.id):
        raise ValueError('Training and validation IDs overlap.')
    if 'group_id' in train.samples and 'group_id' in val.samples and set(train.samples.group_id) & set(val.samples.group_id):
        raise ValueError('Training and validation groups overlap.')
    counts = train.samples.label.value_counts().reindex(labels).to_numpy()
    print(f'Device: {device} | Train: {len(train)} | Validation: {len(val)} | Classes: {labels}', flush=True)
    print('Training class counts:', dict(zip(labels, counts.tolist())), flush=True)
    if len(train) + len(val) != len(folds):
        raise ValueError('Train e validation non coprono tutte le immagini dei fold.')
    stages = [('head', args.head_epochs)] + ([('partial', args.partial_epochs)] if args.partial_epochs else []) + [('fine_tune', args.epochs)]
    if args.smoke:
        stages = [(name, 1) for name, _ in stages]
    # Exclude session-specific arguments from resume identity; enforce identical data and hyperparameters.
    identity = {k: v for k, v in vars(args).items() if k not in ('root', 'out', 'resume', 'max_epochs_this_run', 'checkpoint_every')}
    identity.update({'schema': 2, 'folds_sha256': hashlib.sha256(folds_path.read_bytes()).hexdigest(),
                     'train_fingerprint': fingerprint(train), 'val_fingerprint': fingerprint(val),
                     'labels': labels, 'class_counts': counts.tolist(), 'train_samples': len(train), 'val_samples': len(val), 'device': device.type})
    environment = {'torch': str(torch.__version__), 'torchvision': str(torchvision.__version__),
                   'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else None}
    last = out / 'last.pt'
    state = None
    if args.resume:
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
    elif out.exists():
        # Restart a run interrupted before its first committed epoch only.
        cfg_path = out / 'config.json'
        if (out / 'metrics.json').exists() or (out / 'history.csv').exists() or last.exists():
            raise FileExistsError(f'{out} already contains committed results. Use --resume or a new directory.')
        if cfg_path.exists():
            previous = json.loads(cfg_path.read_text())
            if any(previous.get(k) != v for k, v in identity.items()):
                raise ValueError('Uncommitted run has a different configuration.')
        elif any(out.iterdir()):
            raise FileExistsError(f'Unrecognized files in {out}. Use a new directory.')
        print('Restarting before first committed epoch.', flush=True)
    else:
        out.mkdir(parents=True)
    model, head, blocks = build_model(args.arch, len(labels), args.dropout, pretrained=state is None and not args.random_init)
    model.to(device)
    params = sum(x.numel() for x in model.parameters())
    print(f'{args.arch} | {params:,} parameters | {args.size}px | AMP={args.amp}', flush=True)
    if state is None:
        save_json(out / 'config.json', {**identity, **environment, 'root': str(root), 'out': str(out), 'parameters': params,
                   'optimizer': 'AdamW', 'augmentation': args.augmentation, 'normalization': 'ImageNet', 'stages': stages})
    weights = None
    if args.weighted:
        w = 1 / np.sqrt(counts)
        weights = torch.tensor(w/w.mean(), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=args.label_smoothing)
    val_criterion = nn.CrossEntropyLoss()
    pin = device.type == 'cuda'
    def loader(dataset, shuffle, seed):
        return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle,
                          generator=torch.Generator().manual_seed(seed), worker_init_fn=seed_worker,
                          num_workers=args.workers, pin_memory=pin, persistent_workers=False)
    history = state['history'] if state else []
    best = state['best'] if state else -float('inf')
    best_file = state['best_file'] if state else None
    completed = 0
    session_start = time.monotonic()
    # An epoch's random streams depend on its absolute phase/epoch, not process lifetime.
    # This enables restart at epoch boundaries without serializing DataLoader worker state.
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
        state = None  # release CPU checkpoint tensors
        print(f'Phase {phase} | trainable={sum(p.numel() for p in model.parameters() if p.requires_grad):,}', flush=True)
        for epoch in range(start_epoch, epochs + 1):
            start = time.monotonic()
            epoch_seed = args.seed + 100000 * (stage_idx + 1) + epoch
            seed_all(epoch_seed, args.deterministic)
            cap = 2 if args.smoke else None
            train_stats = run_epoch(model, head, blocks, loader(train, True, epoch_seed), criterion, device, labels, phase,
                                    optimizer, scaler, args.amp, args.freeze_bn, cap)
            val_stats = run_epoch(model, head, blocks, loader(val, False, epoch_seed + 50000), val_criterion, device, labels, phase, max_batches=cap)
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
            # Save full optimizer state only at recovery boundaries. Keep all best files
            # until last.pt safely references the newest best. An abrupt disconnect may
            # replay up to checkpoint_every-1 completed epochs.
            pause = bool(args.max_epochs_this_run and completed + 1 >= args.max_epochs_this_run)
            commit = epoch == 1 or epoch % args.checkpoint_every == 0 or phase_done or pause
            if commit:
                save_torch(last, {'identity': identity, 'environment': environment, 'stage': stage_idx, 'phase': phase,
                              'epoch': epoch, 'phase_done': phase_done, 'model': model.state_dict(),
                              'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict() if scheduler else None,
                              'scaler': scaler.state_dict(), 'stale': stale, 'best': best, 'best_file': best_file, 'history': history})
                for obsolete in out.glob('best_*_*.pt'):
                    if obsolete.name != best_file:
                        obsolete.unlink(missing_ok=True)
                save_csv(out / 'history.csv', pd.DataFrame(history))
            print(f'{phase} {epoch:02d} | train loss {train_stats["loss"]:.4f} | train acc {train_stats["accuracy"]:.4f} | '
                  f'val loss {val_stats["loss"]:.4f} | acc {val_stats["accuracy"]:.4f} | macro F1 {val_stats["macro_f1"]:.4f} | '
                  f'weighted F1 {val_stats["weighted_f1"]:.4f} | {row["seconds"]:.1f}s'+(' | BEST' if improved else '')+(' | CHECKPOINT' if commit else ''), flush=True)
            completed += 1
            if args.max_epochs_this_run and completed >= args.max_epochs_this_run:
                print('Paused at committed epoch. Re-run with --resume.', flush=True)
                return
            if phase_done:
                if epoch < epochs:
                    print('Early stopping.', flush=True)
                break
    if args.smoke:
        print('SMOKE PASSED: partial-batch metrics are not performance estimates.', flush=True)
        return
    best_state = load_torch(out / best_file)
    model.load_state_dict(best_state['model'])
    summary = {'selected_by': args.metric, 'best_phase': best_state['phase'], 'best_epoch': best_state['epoch'],
               'parameters': params, 'training_seconds': round(sum(r['seconds'] for r in history), 2), 'best_checkpoint': 'best.pt'}
    save_torch(out / 'best.pt', best_state)
    for name, (scores, ys, pred, probs) in evaluate_both(model, loader(val, False, args.seed), device, labels, args.tta).items():
        summary[name] = scores
        save_csv(out / f'{name}_class_report.csv', pd.DataFrame(classification_report(ys, pred, labels=labels, output_dict=True, zero_division=0)).T, index=True)
        save_csv(out / f'{name}_confusion.csv', pd.DataFrame(confusion_matrix(ys, pred, labels=labels), index=labels, columns=labels), index=True)
        predictions = pd.DataFrame({'id': val.samples.id.to_numpy(), 'label': ys, 'pred': pred})
        for i in labels:
            predictions[f'p_{i}'] = probs[:, i]
        save_csv(out / f'{name}_predictions.csv', predictions)
    summary['current_session_wall_seconds'] = round(time.monotonic()-session_start,2)
    save_json(out / 'metrics.json', summary)
    # Final best.pt is self-contained for inference; no further resume needed.
    last.unlink(missing_ok=True)
    (out / best_file).unlink(missing_ok=True)
    print(json.dumps(summary, indent=2), flush=True)






if __name__=='__main__':
    train_member()