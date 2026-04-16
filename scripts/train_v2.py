#!/usr/bin/env python3
"""
MatCLIP Training v2 - Anti-Overfitting Edition

Fixes applied:
  1. Data augmentation: XRD noise + Gaussian jitter, text dropout
  2. Stronger regularization: higher dropout, weight decay, label smoothing
  3. Early stopping on val loss with patience
  4. Reduced model capacity (fewer unfrozen BERT layers)
  5. Larger batch size for better negative sampling
"""

import argparse
import json
import logging
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Data, Batch
from torch_geometric.nn import MessagePassing, global_mean_pool
from transformers import AutoModel, AutoTokenizer
from sklearn.manifold import TSNE
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger('train_v2')

# ============================================================
# CONFIG
# ============================================================
CONFIG = {
    'data_dir': './data',
    'checkpoint_dir': './checkpoints_v2',
    'results_dir': './results_v2',
    # Model (slightly smaller to reduce overfitting)
    'crystal_hidden': 256,
    'num_conv': 3,           # Reduced from 4
    'xrd_hidden': [64, 128, 256],
    'shared_dim': 256,
    'proj_hidden': 512,
    'text_model': 'm3rg-iitd/matscibert',
    'text_freeze': 10,       # Freeze more layers (10 of 12) vs 8 before
    # Training
    'epochs': 200,
    'batch_size': 64,
    'lr': 1e-4,              # Lower LR (was 3e-4)
    'weight_decay': 5e-4,    # 5x stronger (was 1e-4)
    'warmup_epochs': 10,
    'grad_clip': 1.0,
    'temperature': 0.07,
    # Regularization
    'dropout': 0.3,          # Higher dropout (was 0.1)
    'label_smoothing': 0.1,  # New: label smoothing on contrastive loss
    # Data augmentation
    'xrd_noise_std': 0.05,   # Gaussian noise on XRD
    'xrd_shift_max': 3,      # Random 2-theta shift (points)
    'xrd_scale_range': [0.8, 1.2],  # Random intensity scaling
    'text_word_dropout': 0.15,       # Drop 15% of words randomly
    # Early stopping
    'patience': 25,          # Stop if val loss doesn't improve for 25 epochs
    'eval_every': 3,         # Validate more often (was 5)
    'seed': 42,
}

# ============================================================
# DATA AUGMENTATION
# ============================================================
def augment_xrd(xrd, noise_std=0.05, shift_max=3, scale_range=(0.8, 1.2)):
    """Add noise, random shift, and random scaling to XRD pattern."""
    # Gaussian noise
    xrd = xrd + torch.randn_like(xrd) * noise_std
    # Random intensity scaling
    scale = random.uniform(scale_range[0], scale_range[1])
    xrd = xrd * scale
    # Random circular shift (simulates slight 2-theta calibration error)
    shift = random.randint(-shift_max, shift_max)
    if shift != 0:
        xrd = torch.roll(xrd, shifts=shift, dims=0)
    # Clamp to [0, 1]
    xrd = torch.clamp(xrd, 0, 1)
    return xrd


def augment_text(text, word_dropout=0.15):
    """Randomly drop words from text description."""
    words = text.split()
    if len(words) <= 3:
        return text
    kept = [w for w in words if random.random() > word_dropout]
    if len(kept) < 3:
        return text
    return ' '.join(kept)


# ============================================================
# DATASET
# ============================================================
class MatCLIPDatasetV2(Dataset):
    def __init__(self, data_dir, split='train', augment=False, cutoff=8.0, max_neighbors=12):
        self.split = split
        self.augment = augment
        self.cutoff = cutoff
        self.max_neighbors = max_neighbors

        proc = Path(data_dir) / 'processed'
        with open(proc / f'{split}.json') as f:
            self.materials = json.load(f)
        xrd_file = proc / f'{split}_xrd.npy'
        self.xrd_patterns = np.load(xrd_file) if xrd_file.exists() else None
        logger.info(f'{split}: {len(self.materials)} samples, augment={augment}')

    def __len__(self):
        return len(self.materials)

    def __getitem__(self, idx):
        from pymatgen.core import Structure
        mat = self.materials[idx]

        # Crystal graph
        structure = Structure.from_dict(mat['structure_dict'])
        atomic_numbers = torch.tensor([site.specie.Z for site in structure], dtype=torch.long)
        neighbors = structure.get_all_neighbors(self.cutoff)
        src, dst, dist = [], [], []
        for si, nbrs in enumerate(neighbors):
            nbrs = sorted(nbrs, key=lambda x: x.nn_distance)[:self.max_neighbors]
            for n in nbrs:
                src.append(si); dst.append(n.index); dist.append(n.nn_distance)
        edge_index = torch.tensor([src, dst], dtype=torch.long) if src else torch.zeros(2, 0, dtype=torch.long)
        edge_attr = torch.tensor(dist, dtype=torch.float32).unsqueeze(-1) if dist else torch.zeros(0, 1)
        graph = Data(x=atomic_numbers, edge_index=edge_index, edge_attr=edge_attr, num_nodes=len(structure))

        # XRD
        xrd = torch.tensor(self.xrd_patterns[idx], dtype=torch.float32) if self.xrd_patterns is not None else torch.zeros(512)
        if self.augment:
            xrd = augment_xrd(xrd)

        # Text
        text = mat.get('text_description', mat.get('formula', '?'))
        if self.augment:
            text = augment_text(text)

        props = {k: mat.get(k) for k in ['material_id', 'formula', 'band_gap', 'is_metal', 'crystal_system']}
        return {'crystal_graph': graph, 'xrd': xrd, 'text': text, 'properties': props}


def collate_fn(batch):
    return {
        'crystal_graph': Batch.from_data_list([b['crystal_graph'] for b in batch]),
        'xrd': torch.stack([b['xrd'] for b in batch]),
        'text': [b['text'] for b in batch],
        'properties': [b['properties'] for b in batch],
    }


# ============================================================
# MODEL (reuse encoders but with more dropout)
# ============================================================
class GaussianExpansion(nn.Module):
    def __init__(self, dmin=0.0, dmax=8.0, num_gaussians=41):
        super().__init__()
        offset = torch.linspace(dmin, dmax, num_gaussians)
        self.register_buffer('offset', offset)
        self.gamma = 1.0 / (offset[1] - offset[0]).item()
    def forward(self, d):
        return torch.exp(-self.gamma * (d - self.offset) ** 2)


class CGCNNConv(MessagePassing):
    def __init__(self, dim, edge_dim):
        super().__init__(aggr='add', node_dim=0)
        self.fc = nn.Linear(2*dim + edge_dim, 2*dim)
        self.bn1 = nn.BatchNorm1d(2*dim)
        self.bn2 = nn.BatchNorm1d(dim)
    def forward(self, x, edge_index, edge_attr):
        out = self.propagate(edge_index, x=x, edge_attr=edge_attr)
        return x + self.bn2(out)
    def message(self, x_i, x_j, edge_attr):
        z = self.bn1(self.fc(torch.cat([x_i, x_j, edge_attr], -1)))
        f, c = z.chunk(2, -1)
        return torch.sigmoid(f) * F.softplus(c)


class CrystalEncoder(nn.Module):
    def __init__(self, hidden=256, n_conv=3, n_gauss=41, cutoff=8.0, dropout=0.1):
        super().__init__()
        self.emb = nn.Embedding(119, hidden)
        self.dist_exp = GaussianExpansion(0, cutoff, n_gauss)
        self.convs = nn.ModuleList([CGCNNConv(hidden, n_gauss) for _ in range(n_conv)])
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Sequential(nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, hidden))
    def forward(self, data):
        x = self.emb(data.x)
        ea = self.dist_exp(data.edge_attr)
        for conv in self.convs:
            x = self.dropout(conv(x, data.edge_index, ea))
        x = global_mean_pool(x, data.batch)
        return self.out(x)


class ResBlock1D(nn.Module):
    def __init__(self, in_ch, out_ch, ks=3):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, ks, padding=ks//2)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, ks, padding=ks//2)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.skip = nn.Sequential(nn.Conv1d(in_ch, out_ch, 1), nn.BatchNorm1d(out_ch)) if in_ch != out_ch else nn.Identity()
    def forward(self, x):
        return F.relu(self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x))))) + self.skip(x))


class XRDEncoder(nn.Module):
    def __init__(self, dims=[64,128,256], out=256, dropout=0.2):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(1, dims[0], 7, padding=3), nn.BatchNorm1d(dims[0]), nn.ReLU(), nn.MaxPool1d(2))
        layers = []
        in_ch = dims[0]
        for d in dims:
            layers += [ResBlock1D(in_ch, d), ResBlock1D(d, d), nn.MaxPool1d(2)]
            in_ch = d
        self.res = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(dims[-1], out), nn.LayerNorm(out), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(out, out))
    def forward(self, x):
        return self.head(self.res(self.stem(x.unsqueeze(1))))


class TextEncoder(nn.Module):
    def __init__(self, model_name, freeze_layers=10, max_len=256):
        super().__init__()
        self.max_len = max_len
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.bert = AutoModel.from_pretrained(model_name)
        self.output_dim = self.bert.config.hidden_size
        for p in self.bert.embeddings.parameters(): p.requires_grad = False
        for i, layer in enumerate(self.bert.encoder.layer):
            if i < freeze_layers:
                for p in layer.parameters(): p.requires_grad = False
    def forward(self, texts):
        enc = self.tokenizer(texts, padding=True, truncation=True, max_length=self.max_len, return_tensors='pt')
        dev = next(self.bert.parameters()).device
        enc = {k: v.to(dev) for k, v in enc.items()}
        return self.bert(**enc).last_hidden_state[:, 0, :]


class ProjectionHead(nn.Module):
    def __init__(self, in_dim, hid=512, out=256, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid), nn.BatchNorm1d(hid), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hid, out))
    def forward(self, x):
        return F.normalize(self.net(x), p=2, dim=-1)


class MatCLIPv2(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.crystal_enc = CrystalEncoder(cfg['crystal_hidden'], cfg['num_conv'], dropout=cfg['dropout'])
        self.xrd_enc = XRDEncoder(cfg['xrd_hidden'], cfg['crystal_hidden'], dropout=cfg['dropout'])
        self.text_enc = TextEncoder(cfg['text_model'], cfg['text_freeze'])
        self.crystal_proj = ProjectionHead(cfg['crystal_hidden'], cfg['proj_hidden'], cfg['shared_dim'], cfg['dropout'])
        self.xrd_proj = ProjectionHead(cfg['crystal_hidden'], cfg['proj_hidden'], cfg['shared_dim'], cfg['dropout'])
        self.text_proj = ProjectionHead(self.text_enc.output_dim, cfg['proj_hidden'], cfg['shared_dim'], cfg['dropout'])
        self.log_temp = nn.Parameter(torch.tensor(cfg['temperature']).log())

    @property
    def temperature(self): return self.log_temp.exp()

    def encode_crystal(self, data): return self.crystal_proj(self.crystal_enc(data))
    def encode_xrd(self, xrd): return self.xrd_proj(self.xrd_enc(xrd))
    def encode_text(self, texts): return self.text_proj(self.text_enc(texts))

    def forward(self, crystal, xrd, texts):
        return {
            'c': self.encode_crystal(crystal), 'x': self.encode_xrd(xrd),
            't': self.encode_text(texts), 'temp': self.temperature,
        }


# ============================================================
# LOSS WITH LABEL SMOOTHING
# ============================================================
def info_nce_loss(a, b, temp, label_smoothing=0.0):
    """InfoNCE with optional label smoothing to prevent overconfidence."""
    B = a.shape[0]
    logits = (a @ b.T) / temp
    labels = torch.arange(B, device=logits.device)

    if label_smoothing > 0:
        # Soft targets: (1-s) on diagonal, s/(B-1) elsewhere
        targets = torch.full((B, B), label_smoothing / (B - 1), device=logits.device)
        targets.scatter_(1, labels.unsqueeze(1), 1 - label_smoothing)
        loss_ab = -(targets * F.log_softmax(logits, dim=1)).sum(1).mean()
        loss_ba = -(targets * F.log_softmax(logits.T, dim=1)).sum(1).mean()
    else:
        loss_ab = F.cross_entropy(logits, labels)
        loss_ba = F.cross_entropy(logits.T, labels)

    loss = 0.5 * (loss_ab + loss_ba)
    with torch.no_grad():
        acc = 0.5 * ((logits.argmax(1) == labels).float().mean() + (logits.T.argmax(1) == labels).float().mean())
    return loss, acc


# ============================================================
# METRICS
# ============================================================
@torch.no_grad()
def compute_metrics(q, k, ks=[1,5,10,20]):
    sim = q @ k.T
    ranks = (sim >= sim.diag().unsqueeze(1)).sum(1).float()
    m = {}
    for kk in ks: m[f'R@{kk}'] = (ranks <= kk).float().mean().item()
    m['MRR'] = (1.0/ranks).mean().item()
    return m


# ============================================================
# MAIN
# ============================================================
def main():
    cfg = CONFIG
    torch.manual_seed(cfg['seed']); np.random.seed(cfg['seed']); random.seed(cfg['seed'])

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'Device: {device}')

    Path(cfg['checkpoint_dir']).mkdir(parents=True, exist_ok=True)
    Path(cfg['results_dir']).mkdir(parents=True, exist_ok=True)

    # Data - train with augmentation, val/test without
    train_ds = MatCLIPDatasetV2(cfg['data_dir'], 'train', augment=True)
    val_ds = MatCLIPDatasetV2(cfg['data_dir'], 'val', augment=False)
    test_ds = MatCLIPDatasetV2(cfg['data_dir'], 'test', augment=False)

    train_loader = DataLoader(train_ds, batch_size=cfg['batch_size'], shuffle=True,
                              collate_fn=collate_fn, num_workers=2, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg['batch_size'], shuffle=False,
                            collate_fn=collate_fn, num_workers=2, pin_memory=True)

    # Model
    model = MatCLIPv2(cfg).to(device)
    total_p = sum(p.numel() for p in model.parameters())
    train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f'Params: {total_p:,} total, {train_p:,} trainable')

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])

    def lr_lambda(epoch):
        if epoch < cfg['warmup_epochs']:
            return epoch / cfg['warmup_epochs']
        return 0.5 * (1 + math.cos(math.pi * (epoch - cfg['warmup_epochs']) / (cfg['epochs'] - cfg['warmup_epochs'])))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler(enabled=device.type == 'cuda')

    # Training
    history = {'train_loss':[], 'val_loss':[], 'acc_ct':[], 'acc_cx':[],
               'r1_ct':[], 'r1_cx':[], 'mrr_ct':[], 'mrr_cx':[], 'lr':[], 'temp':[]}
    best_val_loss = float('inf')
    patience_counter = 0

    logger.info(f'Training for up to {cfg["epochs"]} epochs (early stopping patience={cfg["patience"]})')
    logger.info(f'Anti-overfitting: dropout={cfg["dropout"]}, wd={cfg["weight_decay"]}, '
                f'label_smooth={cfg["label_smoothing"]}, xrd_noise={cfg["xrd_noise_std"]}, '
                f'text_drop={cfg["text_word_dropout"]}, lr={cfg["lr"]}')

    for epoch in range(cfg['epochs']):
        t0 = time.time()

        # Train
        model.train()
        ep_loss, ep_ct, ep_cx, n = 0,0,0,0
        for batch in train_loader:
            crystal = batch['crystal_graph'].to(device)
            xrd = batch['xrd'].to(device)
            texts = batch['text']
            optimizer.zero_grad()
            with torch.amp.autocast(device_type='cuda', enabled=device.type=='cuda'):
                out = model(crystal, xrd, texts)
                l_ct, a_ct = info_nce_loss(out['c'], out['t'], out['temp'], cfg['label_smoothing'])
                l_cx, a_cx = info_nce_loss(out['c'], out['x'], out['temp'], cfg['label_smoothing'])
                l_xt, _ = info_nce_loss(out['x'], out['t'], out['temp'], cfg['label_smoothing'])
                loss = l_ct + l_cx + 0.5 * l_xt
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'])
            scaler.step(optimizer); scaler.update()
            ep_loss += loss.item(); ep_ct += a_ct.item(); ep_cx += a_cx.item(); n += 1

        train_loss = ep_loss/n
        history['train_loss'].append(train_loss)
        history['acc_ct'].append(ep_ct/n); history['acc_cx'].append(ep_cx/n)
        history['lr'].append(optimizer.param_groups[0]['lr'])
        history['temp'].append(model.temperature.item())
        scheduler.step()

        # Validate
        if (epoch+1) % cfg['eval_every'] == 0 or epoch == cfg['epochs']-1:
            model.eval()
            vc,vx,vt = [],[],[]
            vl, vn = 0, 0
            with torch.no_grad():
                for batch in val_loader:
                    out = model(batch['crystal_graph'].to(device), batch['xrd'].to(device), batch['text'])
                    l_ct,_ = info_nce_loss(out['c'], out['t'], out['temp'])
                    l_cx,_ = info_nce_loss(out['c'], out['x'], out['temp'])
                    l_xt,_ = info_nce_loss(out['x'], out['t'], out['temp'])
                    vl += (l_ct + l_cx + 0.5*l_xt).item(); vn += 1
                    vc.append(out['c'].cpu()); vx.append(out['x'].cpu()); vt.append(out['t'].cpu())

            val_loss = vl/max(vn,1)
            ce,xe,te = torch.cat(vc), torch.cat(vx), torch.cat(vt)
            rct = compute_metrics(ce, te); rcx = compute_metrics(ce, xe)

            history['val_loss'].append(val_loss)
            history['r1_ct'].append(rct['R@1']); history['r1_cx'].append(rcx['R@1'])
            history['mrr_ct'].append(rct['MRR']); history['mrr_cx'].append(rcx['MRR'])

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save({'epoch':epoch, 'model':model.state_dict(), 'val_loss':val_loss,
                            'history':history, 'config':cfg}, Path(cfg['checkpoint_dir'])/'best_model.pt')
                marker = ' * BEST'
            else:
                patience_counter += cfg['eval_every']
                marker = f' (patience {patience_counter}/{cfg["patience"]})'

            logger.info(f'Ep {epoch+1:3d} | Loss {train_loss:.3f} | Val {val_loss:.3f} | '
                        f'R@1 CT:{rct["R@1"]:.3f} CX:{rcx["R@1"]:.3f} | '
                        f'MRR CT:{rct["MRR"]:.3f} CX:{rcx["MRR"]:.3f} | '
                        f'T:{model.temperature.item():.4f} | {time.time()-t0:.0f}s{marker}')

            if patience_counter >= cfg['patience']:
                logger.info(f'Early stopping at epoch {epoch+1}! Best val loss: {best_val_loss:.4f}')
                break
        else:
            logger.info(f'Ep {epoch+1:3d} | Loss {train_loss:.3f} | '
                        f'Acc CT:{history["acc_ct"][-1]:.3f} CX:{history["acc_cx"][-1]:.3f} | {time.time()-t0:.0f}s')

    # Final evaluation on test set
    logger.info('Loading best model for final evaluation...')
    ckpt = torch.load(Path(cfg['checkpoint_dir'])/'best_model.pt', map_location=device)
    model.load_state_dict(ckpt['model'])
    model.eval()

    test_loader = DataLoader(test_ds, batch_size=cfg['batch_size'], shuffle=False,
                             collate_fn=collate_fn, num_workers=2)
    tc,tx,tt,tp = [],[],[],[]
    with torch.no_grad():
        for batch in test_loader:
            out = model(batch['crystal_graph'].to(device), batch['xrd'].to(device), batch['text'])
            tc.append(out['c'].cpu()); tx.append(out['x'].cpu()); tt.append(out['t'].cpu())
            tp.extend(batch['properties'])
    ce,xe,te = torch.cat(tc), torch.cat(tx), torch.cat(tt)

    logger.info('\n' + '='*70)
    logger.info('FINAL TEST RESULTS')
    logger.info('='*70)
    for name, q, k in [('Crystal->Text',ce,te),('Crystal->XRD',ce,xe),('XRD->Text',xe,te),
                        ('Text->Crystal',te,ce),('XRD->Crystal',xe,ce)]:
        m = compute_metrics(q, k)
        logger.info(f'{name:<18} R@1:{m["R@1"]:.3f}  R@5:{m["R@5"]:.3f}  R@10:{m["R@10"]:.3f}  MRR:{m["MRR"]:.3f}')

    # Save plots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes[0,0].plot(history['train_loss'], label='Train');
    ve = [(i+1)*cfg['eval_every']-1 for i in range(len(history['val_loss']))]
    axes[0,0].plot(ve, history['val_loss'], 'ro-', label='Val', ms=4)
    axes[0,0].set_title('Loss (train vs val)'); axes[0,0].legend(); axes[0,0].set_xlabel('Epoch')
    axes[0,1].plot(history['acc_ct'], label='Crystal-Text'); axes[0,1].plot(history['acc_cx'], label='Crystal-XRD')
    axes[0,1].set_title('Contrastive Accuracy'); axes[0,1].legend(); axes[0,1].set_xlabel('Epoch')
    axes[1,0].plot(ve, history['r1_ct'], 'o-', label='CT R@1'); axes[1,0].plot(ve, history['r1_cx'], 's-', label='CX R@1')
    axes[1,0].set_title('Recall@1'); axes[1,0].legend(); axes[1,0].set_xlabel('Epoch')
    axes[1,1].plot(ve, history['mrr_ct'], 'o-', label='CT MRR'); axes[1,1].plot(ve, history['mrr_cx'], 's-', label='CX MRR')
    axes[1,1].set_title('MRR'); axes[1,1].legend(); axes[1,1].set_xlabel('Epoch')
    plt.suptitle('MatCLIP v2 Training (Anti-Overfitting)', fontsize=14, fontweight='bold')
    plt.tight_layout(); plt.savefig(Path(cfg['results_dir'])/'training_curves_v2.png', dpi=200, bbox_inches='tight')
    logger.info(f'Saved training curves to {cfg["results_dir"]}/training_curves_v2.png')

    # Save results
    with open(Path(cfg['results_dir'])/'history_v2.json', 'w') as f:
        json.dump(history, f, indent=2)

    logger.info('Done!')

if __name__ == '__main__':
    main()
