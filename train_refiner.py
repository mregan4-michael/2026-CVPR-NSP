import os, time, random, argparse
import numpy as np
import torch
import torch.nn as nn
from glob import glob
from natsort import natsorted
from torch.utils.data import DataLoader

from dataloader import DatasetForValidation
from utils import batch_PSNR, batch_SSIM
from sanp import build, load_init, pd_denoise

parser = argparse.ArgumentParser()
parser.add_argument('--labels', type=str, default='/content/drive/MyDrive/nsp/labels')
parser.add_argument('--model', type=str, default='./ckpts/nsp_tbsn_noseed_it66_3712_8853.pth')
parser.add_argument('--out', type=str, default='./runs/refiner')
parser.add_argument('--weight', type=str, default='unc', choices=['unc', 'none'], help='uncertainty-weighted or plain L1')
parser.add_argument('--c', type=float, default=1.0, help='floor added to the R3 std in the weights (0-255 units)')
parser.add_argument('--ch', type=int, default=32, help='refiner width')
parser.add_argument('--iters', type=int, default=20000)
parser.add_argument('--bs', type=int, default=32)
parser.add_argument('--ps', type=int, default=128)
parser.add_argument('--lr', type=float, default=2e-4)
parser.add_argument('--val_every', type=int, default=2000)
parser.add_argument('--val_limit', type=int, default=256, help='validation images during training (0 = all)')
parser.add_argument('--eval', type=str, default='', help="only evaluate: 'nsp' (no refiner) or a checkpoint path")
parser.add_argument('--in_dir', type=str, default='./datasets/SIDD/valid_data/sidd_v_noisy/*.png')
parser.add_argument('--tg_dir', type=str, default='./datasets/SIDD/valid_data/sidd_v_clean/*.png')
parser.add_argument('--seed', type=int, default=0)
args = parser.parse_args()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class Refiner(nn.Module):
    """Sighted refiner: sees every noisy pixel (no blind spot) and NSP's output and predicts
    a correction on top of NSP. The last layer starts at zero, so it starts exactly as NSP."""
    def __init__(self, ch=32):
        super().__init__()
        def block(i, o, stride=1):
            return nn.Sequential(nn.Conv2d(i, o, 3, stride, 1), nn.GELU(), nn.Conv2d(o, o, 3, 1, 1), nn.GELU())
        self.enc1 = block(6, ch)
        self.enc2 = block(ch, ch * 2, 2)
        self.enc3 = block(ch * 2, ch * 4, 2)
        self.up3 = nn.Sequential(nn.Conv2d(ch * 4, ch * 8, 1), nn.PixelShuffle(2))
        self.dec2 = block(ch * 4, ch * 2)
        self.up2 = nn.Sequential(nn.Conv2d(ch * 2, ch * 4, 1), nn.PixelShuffle(2))
        self.dec1 = block(ch * 2, ch)
        self.out = nn.Conv2d(ch, 3, 3, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, y):  # x: noisy, y: NSP output, [B,3,H,W] in [0,255], H and W divisible by 4
        e1 = self.enc1(torch.cat([x, y], 1) / 255.0)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        d2 = self.dec2(torch.cat([self.up3(e3), e2], 1))
        d1 = self.dec1(torch.cat([self.up2(d2), e1], 1))
        return y + 255.0 * self.out(d1)


def load_labels():
    files = natsorted(glob(os.path.join(args.labels, 'labels_*.pt')))
    assert files, f'no label files in {args.labels}'
    parts = [torch.load(f, map_location='cpu', weights_only=True) for f in files]
    return {k: torch.cat([p[k] for p in parts]).to(device) for k in parts[0]}


def sample_batch(d):  # same random patch, rot90 and flip for noisy / NSP / R3 label / R3 variance
    keys = ('x', 'nsp', 'r3', 'var')
    out = {k: [] for k in keys}
    S = d['x'].shape[-1]
    for i in torch.randint(0, d['x'].shape[0], (args.bs,)).tolist():
        y0, x0 = random.randint(0, S - args.ps), random.randint(0, S - args.ps)
        rot, flip = random.randint(0, 3), random.random() < 0.5
        for k in keys:
            p = torch.rot90(d[k][i, :, y0:y0 + args.ps, x0:x0 + args.ps], rot, (1, 2))
            out[k].append(p.flip(2) if flip else p)
    return [torch.stack(out[k]).float() for k in keys]


def step_loss(model, x, y_nsp, label, var):
    err = (model(x, y_nsp) - label).abs()
    if args.weight == 'unc':  # trust pixels where the R3 passes agree, down-weight where they disagree
        w = 1.0 / (var.sqrt() + args.c)
        err = err * (w / w.mean())
    return err.mean()


@torch.no_grad()
def validate(nsp, model, tag):
    noisy, clean = natsorted(glob(args.in_dir)), natsorted(glob(args.tg_dir))
    if args.val_limit:
        noisy, clean = noisy[:args.val_limit], clean[:args.val_limit]
    loader = DataLoader(DatasetForValidation(noisy, clean, []), 1)
    if model is not None:
        model.eval()
    psnr, ssim = 0., 0.
    for x, gt, _ in loader:
        x = x.to(device) * 255.0
        y = pd_denoise(nsp, x, 2)
        if model is not None:
            y = model(x, y)
        y = torch.floor(y + 0.5).clamp(0.0, 255.0) / 255.0
        psnr += batch_PSNR(y, gt)
        ssim += batch_SSIM(y, gt)
    if model is not None:
        model.train()
    psnr, ssim = psnr / len(loader), ssim / len(loader)
    line = f'refiner weight={args.weight} {tag} limit={args.val_limit or "all"} PSNR={psnr:.4f} SSIM={ssim:.4f}'
    print('>>', line, flush=True)
    with open(os.path.join(args.out, 'log.txt'), 'a') as fh:
        fh.write(line + '\n')
    return psnr


if __name__ == '__main__':
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    nsp = build('nsp2').to(device).eval()
    skipped, new = load_init(nsp, args.model)
    assert not skipped and not new, (skipped, new)
    for p in nsp.parameters():
        p.requires_grad_(False)
    model = Refiner(args.ch).to(device)
    print(f'refiner params: {sum(p.numel() for p in model.parameters()) / 1e6:.3f}M')

    if args.eval:
        if args.eval == 'nsp':
            validate(nsp, None, 'eval=nsp_only')
        else:
            model.load_state_dict(torch.load(args.eval, map_location='cpu', weights_only=True)['model_state_dict'])
            validate(nsp, model, f'eval={os.path.basename(args.eval)}')
        raise SystemExit

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters, eta_min=1e-6)
    last = os.path.join(args.out, 'last.pth')
    it = 0
    if os.path.exists(last):
        ckpt = torch.load(last, map_location='cpu', weights_only=True)
        model.load_state_dict(ckpt['model_state_dict'])
        opt.load_state_dict(ckpt['optimizer_state_dict'])
        sched.load_state_dict(ckpt['scheduler_state_dict'])
        it = ckpt['iter']
        print(f'resumed from {last} at iter {it}')
    else:
        validate(nsp, model, 'iter=0')  # zero-init: must equal NSP alone

    data = load_labels()
    print(f"labels: {tuple(data['x'].shape)} crops; training for {args.iters} iters", flush=True)
    model.train()
    run, t0 = 0., time.time()
    while it < args.iters:
        loss = step_loss(model, *sample_batch(data))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        it += 1
        run += loss.item()
        if it % 100 == 0:
            print(f'iter {it}/{args.iters} loss={run / 100:.4f} {100 / (time.time() - t0):.1f} it/s', flush=True)
            run, t0 = 0., time.time()
        if it % args.val_every == 0 or it == args.iters:
            torch.save({'model_state_dict': model.state_dict(), 'optimizer_state_dict': opt.state_dict(),
                        'scheduler_state_dict': sched.state_dict(), 'iter': it}, last)
            validate(nsp, model, f'iter={it}')
            t0 = time.time()