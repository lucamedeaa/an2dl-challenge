"""Grad-CAM maps for any trained run of the challenge (shared trainer, CV trainers, timm backbones).

The run folder must contain config.json and best.pt. The model is rebuilt from the config:
  * configs with "model" (timm name, e.g. ConvNeXt or SigLIP) -> timm.create_model;
  * configs with "arch" (torchvision families of the shared trainer) -> build_model of the trainer.
The target layer is found automatically: the last spatial feature map of a CNN, or the
last transformer block (patch tokens reshaped to a grid) of a ViT. Use --layer to override.

Images are chosen from a predictions CSV (id,label,pred,p_0..p_9), for example the run's
tta_predictions.csv, by (true, predicted) pairs. For each image the figure shows the input,
the map for the predicted class and the map for the true class.

Example:
    python an2dl_gradcam.py --root . --run results/cv_convnext_base/fold_0 \
        --predictions results/cv_convnext_base/fold_0/tta_predictions.csv \
        --pairs 6:5 5:6 5:5 6:6 0:7 7:7 --per-pair 4 --out figures/gradcam_convnext_fold0.png
"""
import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torchvision import transforms
from torchvision.transforms import InterpolationMode

CLASSES = ['Disturbed', 'Merging', 'Round smooth', 'In-between', 'Cigar',
           'Barred spiral', 'Tight spiral', 'Loose spiral', 'Edge-on no bulge', 'Edge-on bulge']
TRAINERS = ('an2dl_cnn_ensemble_lean', 'an2dl_cv_member')


def build_from_config(cfg, root):
    if 'model' in cfg:
        import timm
        model = timm.create_model(cfg['model'], pretrained=False, num_classes=len(cfg.get('labels', range(10))),
                                  drop_rate=cfg.get('dropout', 0.0), drop_path_rate=cfg.get('drop_path', 0.0))
        return model
    sys.path.insert(0, str(root))
    for name in TRAINERS:
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        model, _, _ = module.build_model(cfg['arch'], len(cfg.get('labels', range(10))), cfg.get('dropout', 0.3), pretrained=False)
        return model
    raise ImportError('No trainer with build_model found in --root.')


def preprocessing(cfg):
    size = cfg.get('size', 224)
    mode = InterpolationMode.BICUBIC if cfg.get('interpolation') == 'bicubic' else InterpolationMode.BILINEAR
    mean = cfg.get('mean', [0.485, 0.456, 0.406])
    std = cfg.get('std', [0.229, 0.224, 0.225])
    return transforms.Compose([transforms.Resize((size, size), interpolation=mode, antialias=True),
                               transforms.ToTensor(), transforms.Normalize(mean, std)])


def find_target_layer(model, x, name=None):
    """Return (module name, kind): kind 'map' for B,C,H,W outputs, 'tokens' for B,N,C outputs."""
    modules = dict(model.named_modules())
    if name:
        return name, None
    if hasattr(model, 'blocks') and isinstance(model.blocks, nn.Sequential) and len(model.blocks):
        return f'blocks.{len(model.blocks) - 1}', 'tokens'
    seen = []
    hooks = [m.register_forward_hook(lambda mod, inp, out, n=n: seen.append((n, out)))
             for n, m in modules.items() if n]
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    maps = [n for n, out in seen if torch.is_tensor(out) and out.ndim == 4 and out.shape[-1] > 1 and out.shape[-2] > 1]
    if not maps:
        raise RuntimeError('No spatial feature map found; pass --layer.')
    return maps[-1], 'map'


class GradCAM:
    def __init__(self, model, layer, kind, prefix_tokens=0):
        self.model, self.kind, self.prefix = model, kind, prefix_tokens
        module = dict(model.named_modules())[layer]
        module.register_forward_hook(self._keep)

    def _keep(self, module, inp, out):
        out.retain_grad()
        self.activation = out

    def __call__(self, x, classes):
        """One map per requested class, for a single image x of shape 1,C,H,W."""
        logits = self.model(x)
        probs = logits.softmax(1)[0].detach()
        maps = []
        for c in classes:
            self.model.zero_grad(set_to_none=True)
            if self.activation.grad is not None:
                self.activation.grad = None
            logits[0, c].backward(retain_graph=True)
            a, g = self.activation.detach(), self.activation.grad.detach()
            if self.kind == 'tokens' or a.ndim == 3:
                a, g = a[:, self.prefix:], g[:, self.prefix:]
                side = int(round(a.shape[1] ** 0.5))
                a = a.transpose(1, 2).reshape(1, -1, side, side)
                g = g.transpose(1, 2).reshape(1, -1, side, side)
            weights = g.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((weights * a).sum(1, keepdim=True))
            cam = F.interpolate(cam, size=x.shape[-2:], mode='bilinear', align_corners=False)[0, 0]
            cam = cam / cam.max() if cam.max() > 0 else cam
            maps.append(cam.cpu().numpy())
        return maps, probs.cpu().numpy()


def select_images(df, pairs, per_pair, groups=None):
    probs = df.filter(like='p_').to_numpy()
    df = df.assign(conf=probs.max(1))
    if groups is not None:
        # Near-duplicates share a group: keep one image per group, so a figure is not
        # filled with copies of the same galaxy.
        df = df.assign(group=df.id.map(groups)).sort_values('conf', ascending=False).drop_duplicates('group')
    chosen = []
    for pair in pairs:
        true, pred = (int(v) for v in pair.split(':'))
        rows = df[(df.label == true) & (df.pred == pred)]
        # Confident errors and confident hits are the most informative examples.
        chosen.append(rows.sort_values('conf', ascending=False).head(per_pair))
    return pd.concat(chosen)


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', type=Path, default=Path.cwd())
    ap.add_argument('--run', type=Path, required=True, help='Folder with config.json and best.pt')
    ap.add_argument('--predictions', type=Path, required=True, help='CSV with id,label,pred,p_0..p_9')
    ap.add_argument('--pairs', nargs='+', default=['6:5', '5:6', '5:5', '6:6'], help='true:predicted pairs')
    ap.add_argument('--per-pair', type=int, default=4)
    ap.add_argument('--layer', default=None, help='Module name of the target layer (default: automatic)')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--out', type=Path, required=True, help='Output PNG')
    a = ap.parse_args()

    cfg = json.loads((a.run / 'config.json').read_text())
    model = build_from_config(cfg, a.root.resolve())
    model.load_state_dict(torch.load(a.run / 'best.pt', map_location='cpu', weights_only=True)['model'])
    model.to(a.device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tf = preprocessing(cfg)
    manifest = a.root / 'data/train_manifest.csv'
    groups = pd.read_csv(manifest).set_index('id')['group_id'] if manifest.is_file() else None
    rows = select_images(pd.read_csv(a.predictions), a.pairs, a.per_pair, groups)
    folder = a.root / 'data/raw/train'

    probe = tf(Image.new('RGB', (256, 256))).unsqueeze(0).to(a.device)
    layer, kind = find_target_layer(model, probe, a.layer)
    cam = GradCAM(model, layer, kind, getattr(model, 'num_prefix_tokens', 0))
    print(f'{cfg.get("model", cfg.get("arch"))} | target layer: {layer} | {len(rows)} images', flush=True)

    fig, axes = plt.subplots(len(rows), 3, figsize=(9, 3 * len(rows)))
    axes = np.atleast_2d(axes)
    for ax_row, (_, r) in zip(axes, rows.iterrows()):
        with Image.open(folder / f'{r.id}.png') as im:
            image = im.convert('RGB')
        x = tf(image).unsqueeze(0).to(a.device).requires_grad_(True)
        true, pred = int(r.label), int(r.pred)
        (m_pred, m_true), probs = cam(x, [pred, true])
        shown = np.asarray(image.resize(m_pred.shape[::-1]))
        ax_row[0].imshow(shown)
        ax_row[0].set_title(f'{r.id}\ntrue {true} {CLASSES[true]}', fontsize=8)
        for ax, m, c in [(ax_row[1], m_pred, pred), (ax_row[2], m_true, true)]:
            ax.imshow(shown)
            ax.imshow(m, cmap='jet', alpha=0.45)
            ax.set_title(f'map for class {c} ({CLASSES[c]})\np = {probs[c]:.2f}', fontsize=8)
        for ax in ax_row:
            ax.axis('off')
    fig.suptitle(f'Grad-CAM, {a.run.name}  |  columns: input, predicted class, true class',
                 fontsize=10, y=1 - 0.2 / fig.get_figheight())
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / fig.get_figheight()))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=110)
    print(f'Saved {a.out}', flush=True)


if __name__ == '__main__':
    main()
