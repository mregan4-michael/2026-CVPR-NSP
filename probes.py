import os, argparse, torch
import torch.nn as nn
import torch.nn.functional as F
from glob import glob
from natsort import natsorted
from tqdm import tqdm
from torch.utils.data import DataLoader

from dataloader import DatasetForValidation
from sanp import build, load_init, pd_denoise

parser = argparse.ArgumentParser()
parser.add_argument('--in_dir', type=str, default='./datasets/SIDD/valid_data/sidd_v_noisy/*.png')
parser.add_argument('--tg_dir', type=str, default='./datasets/SIDD/valid_data/sidd_v_clean/*.png')
parser.add_argument('--model', type=str, default='./ckpts/nsp_tbsn_noseed_it66_3712_8853.pth')
parser.add_argument('--limit', type=int, default=256, help='only use the first N images (0 = all)')
parser.add_argument('--only', type=str, default='all', choices=['all', 'p1', 'p2', 'p3'])
parser.add_argument('--r', type=int, default=3, help='autocorrelation radius')
args = parser.parse_args()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
os.makedirs('results', exist_ok=True)


def log(line):
    print('>>', line)
    with open('results/probe_log.txt', 'a') as f:
        f.write(line + '\n')


def psnr(y, gt):  # float PSNR on [0,255] images, no rounding
    return (10 * torch.log10(255.0 ** 2 / F.mse_loss(y.clamp(0, 255), gt))).item()


def autocorr(e, r):  # normalised spatial autocorrelation of e:[C,H,W] for offsets in [-r, r]^2
    e = e - e.mean(dim=(-2, -1), keepdim=True)
    H, W = e.shape[-2:]
    out = torch.zeros(2 * r + 1, 2 * r + 1)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            y0, y1, x0, x1 = max(0, -dy), H - max(0, dy), max(0, -dx), W - max(0, dx)
            a = e[:, y0:y1, x0:x1]
            b = e[:, y0 + dy:y1 + dy, x0 + dx:x1 + dx]
            out[dy + r, dx + r] = (a * b).mean() / e.pow(2).mean()
    return out


def p1_p2(net):
    """P1: is a coarse hop from stride-4 input cleaner than NSP's stride-2 output, at half
    resolution? P1b: does naively chaining a second unconditioned x2 hop work?
    P2: how spatially correlated is the true noise and the error NSP leaves behind?"""
    noisy, clean = natsorted(glob(args.in_dir)), natsorted(glob(args.tg_dir))
    if args.limit:
        noisy, clean = noisy[:args.limit], clean[:args.limit]
    loader = DataLoader(DatasetForValidation(noisy, clean, []), 1)
    acc = dict(full=0., half_from_full=0., half_coarse=0., chain=0.)
    ac_noise, ac_err = 0., 0.
    for x, gt, _ in tqdm(loader):
        x, gt = x.to(device) * 255.0, gt.to(device) * 255.0
        with torch.no_grad():
            y_full = pd_denoise(net, x, 2)   # NSP as published: stride 2 -> x2 -> full res
            y_half = pd_denoise(net, x, 4)   # coarse hop: stride 4 -> x2 -> half res
            y_chain = net(y_half)            # naive 2nd hop, no PD (as in Tab. 2 footnote 3)
        gt_half = F.avg_pool2d(gt, 2)
        acc['full'] += psnr(y_full, gt)
        acc['half_from_full'] += psnr(F.avg_pool2d(y_full, 2), gt_half)
        acc['half_coarse'] += psnr(y_half, gt_half)
        acc['chain'] += psnr(y_chain, gt)
        ac_noise = ac_noise + autocorr((x - gt)[0].cpu(), args.r)
        ac_err = ac_err + autocorr((y_full - gt)[0].cpu(), args.r)
    n = len(loader)
    acc = {k: v / n for k, v in acc.items()}
    log(f"P1  n={n} full-res NSP(stride2)={acc['full']:.4f} | half-res: NSP(stride2)->downsample="
        f"{acc['half_from_full']:.4f} vs coarse hop(stride4)={acc['half_coarse']:.4f} "
        f"(diff {acc['half_coarse'] - acc['half_from_full']:+.4f})")
    log(f"P1b n={n} naive chain stride4->x2->x2 (no conditioning)={acc['chain']:.4f} "
        f"vs NSP {acc['full']:.4f} (diff {acc['chain'] - acc['full']:+.4f})")

    r = args.r
    ac_noise, ac_err = ac_noise / n, ac_err / n
    log(f"P2  n={n} autocorr at offsets (0,1)/(1,0)/(1,1)/(0,2): "
        f"true noise {ac_noise[r, r+1]:.3f}/{ac_noise[r+1, r]:.3f}/{ac_noise[r+1, r+1]:.3f}/{ac_noise[r, r+2]:.3f} | "
        f"NSP error {ac_err[r, r+1]:.3f}/{ac_err[r+1, r]:.3f}/{ac_err[r+1, r+1]:.3f}/{ac_err[r, r+2]:.3f}")
    torch.save({'noise': ac_noise, 'nsp_error': ac_err}, 'results/p2_autocorr.pt')
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        for ax, m, title in zip(axes, [ac_noise, ac_err], ['true noise (noisy - GT)', 'NSP error (output - GT)']):
            m = m.clone()
            m[r, r] = float('nan')  # centre is 1 by definition
            im = ax.imshow(m, cmap='viridis', extent=[-r - .5, r + .5, r + .5, -r - .5])
            ax.set_title(title)
            ax.set_xlabel('dx')
            ax.set_ylabel('dy')
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    if dy or dx:
                        ax.text(dx, dy, f'{m[dy + r, dx + r]:.2f}', ha='center', va='center', fontsize=7, color='w')
            fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        fig.savefig('results/p2_autocorr.png', dpi=150)
        print('saved results/p2_autocorr.png')
    except ImportError:
        pass


def p3():
    """P3: blind-spot leak test. Gradient of one output block w.r.t. the input; the input
    pixel under that block and its even-offset lattice must stay (near) zero, as in NSP."""
    torch.manual_seed(0)
    sanp = build('sanp').to(device)
    load_init(sanp, args.model)
    nn.init.normal_(sanp.hop2[-1].weight, std=0.02)  # zero-init would pass trivially

    def leak(fwd, f_out, size=64, p=32):
        x = (128 + 30 * torch.randn(1, 3, size, size, device=device)).requires_grad_(True)
        y = fwd(x)
        y[..., p * f_out:(p + 1) * f_out, p * f_out:(p + 1) * f_out].sum().backward()
        g = x.grad.abs().sum(1)[0]
        g = g / g.max()
        return g[p, p].item(), g[0::2, 0::2].max().item(), g[1::2, 1::2].max().item()

    res = {}
    for name, fwd, f in [('NSP', lambda x: sanp.hops(x)[0], 2), ('SANP', lambda x: sanp.hops(x)[1], 4)]:
        own, even, odd = leak(fwd, f)
        res[name] = even
        log(f"P3  {name:4s}: own pixel={own:.2e} even-lattice max={even:.2e} (should be ~0) "
            f"odd-lattice max={odd:.2e} (visible, expected large)")
    ok = res['SANP'] <= 2 * res['NSP']  # must not leak more than the original NSP head
    log(f"P3  leakage vs NSP: {res['SANP'] / res['NSP']:.2f}x -> {'PASS' if ok else 'FAIL'}")


if __name__ == '__main__':
    if args.only in ('all', 'p3'):
        p3()
    if args.only in ('all', 'p1', 'p2'):
        net = build('nsp2').to(device).eval()
        skipped, new = load_init(net, args.model)
        assert not skipped and not new, (skipped, new)
        p1_p2(net)