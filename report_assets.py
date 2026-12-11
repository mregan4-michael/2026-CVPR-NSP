import os, sys, time, argparse
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from glob import glob
from natsort import natsorted
from tqdm import tqdm
from torch.utils.data import DataLoader

from dataloader import DatasetForValidation
from utils import batch_PSNR
from sanp import build, load_init, pd_denoise

argv, sys.argv = sys.argv, sys.argv[:1]  # both scripts parse their own args on import: give them their defaults
from train_refiner import Refiner
from make_labels import r3  # T=8, p=0.16, as in the full-set R3 run
sys.argv = argv

parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, default='./ckpts/nsp_tbsn_noseed_it66_3712_8853.pth')
parser.add_argument('--refiner', type=str, default='/content/drive/MyDrive/nsp/runs/ref_none/last.pth')
parser.add_argument('--out', type=str, default='/content/drive/MyDrive/nsp/results')
parser.add_argument('--in_dir', type=str, default='./datasets/SIDD/valid_data/sidd_v_noisy/*.png')
parser.add_argument('--tg_dir', type=str, default='./datasets/SIDD/valid_data/sidd_v_clean/*.png')
parser.add_argument('--n_time', type=int, default=100, help='images used for timing')
parser.add_argument('--n_show', type=int, default=3, help='images in the qualitative figure')
parser.add_argument('--vmax', type=float, default=15.0, help='error-map colour limit (0-255 units)')
parser.add_argument('--seed', type=int, default=0)
args = parser.parse_args()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def sync():
    if device.type == 'cuda':
        torch.cuda.synchronize()


def quantize(y):  # same rounding as the evaluation, back to [0,1]
    return torch.floor(y + 0.5).clamp(0.0, 255.0) / 255.0


def log(fh, line):
    print(line, flush=True)
    fh.write(line + '\n')


@torch.no_grad()
def cost_table(methods, xs, fh):
    """Per-image wall-clock time and peak GPU memory, one method at a time on an otherwise idle GPU."""
    base = None
    for name, (fn, passes) in methods.items():
        for x in xs[:5]:  # warm-up
            fn(x)
        sync()
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        for x in xs:
            fn(x)
        sync()
        ms = (time.time() - t0) / len(xs) * 1000
        base = base or ms
        mem = f'{torch.cuda.max_memory_allocated() / 2**20:.0f} MB' if device.type == 'cuda' else 'n/a'
        log(fh, f'{name:22s} NSP passes={passes}  {ms:7.1f} ms/img  ({ms / base:.2f}x NSP)  peak mem={mem}')


@torch.no_grad()
def per_image(nsp, ref, loader):
    rows = []
    for x, gt, _ in tqdm(loader):
        x = x.to(device) * 255.0
        y0 = pd_denoise(nsp, x, 2)
        rows.append((batch_PSNR(quantize(y0), gt), batch_PSNR(quantize(ref(x, y0)), gt)))
    return np.array(rows)


@torch.no_grad()
def figure(nsp, ref, dataset, pick, path):
    cols = ['Noisy', 'NSP', 'NSP + refiner (ours)', 'NSP + R3 (T=8)', 'Clean']
    fig, axes = plt.subplots(2 * len(pick), len(cols), figsize=(2 * len(cols), 4.3 * len(pick)), constrained_layout=True)
    for r, i in enumerate(pick):
        x, gt, _ = dataset[i]
        x, gt = torch.from_numpy(x)[None].to(device) * 255.0, torch.from_numpy(gt)[None]
        y0 = pd_denoise(nsp, x, 2)
        outs = [x / 255.0, quantize(y0), quantize(ref(x, y0)), quantize(r3(nsp, x, y0)[0]), gt]
        g = gt[0].permute(1, 2, 0).numpy()
        for c, (name, y) in enumerate(zip(cols, outs)):
            img = y[0].permute(1, 2, 0).cpu().numpy()
            top, bot = axes[2 * r, c], axes[2 * r + 1, c]
            top.imshow(img.clip(0, 1))
            top.set_title(name if c == len(cols) - 1 else f'{name}\n{batch_PSNR(y.cpu(), gt):.2f} dB', fontsize=8)
            if c < len(cols) - 1:  # error map: |output - clean| averaged over RGB, in 0-255 units
                im = bot.imshow(np.abs(img - g).mean(2) * 255.0, cmap='inferno', vmin=0, vmax=args.vmax)
            top.axis('off')
            bot.axis('off')
    fig.colorbar(im, ax=axes, location='bottom', shrink=0.5, aspect=40, label='|output - clean|, mean over RGB (0-255)')
    fig.savefig(path + '.png', dpi=200)
    fig.savefig(path + '.pdf')
    plt.close(fig)


if __name__ == '__main__':
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    nsp = build('nsp2').to(device).eval()
    skipped, new = load_init(nsp, args.model)
    assert not skipped and not new, (skipped, new)
    ref = Refiner().to(device).eval()
    ref.load_state_dict(torch.load(args.refiner, map_location='cpu', weights_only=True)['model_state_dict'])

    noisy, clean = natsorted(glob(args.in_dir)), natsorted(glob(args.tg_dir))
    assert noisy and len(noisy) == len(clean), (len(noisy), len(clean))
    loader = DataLoader(DatasetForValidation(noisy, clean, []), 1)

    fh = open(os.path.join(args.out, 'cost.txt'), 'w')
    dev = torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu'
    log(fh, f'device={dev}  NSP params={sum(p.numel() for p in nsp.parameters()) / 1e6:.3f}M  '
            f'refiner params={sum(p.numel() for p in ref.parameters()) / 1e6:.3f}M')
    if device.type == 'cuda':
        free, total = torch.cuda.mem_get_info()
        if total - free - torch.cuda.memory_reserved() > 1.5 * 2**30:
            log(fh, 'WARNING: another process is using this GPU, so these timings are not clean')
    xs = [x.to(device) * 255.0 for (x, _, _), _ in zip(loader, range(args.n_time))]
    log(fh, f'timing on {len(xs)} images of {tuple(xs[0].shape[-2:])}, batch 1')
    cost_table({
        'NSP': (lambda x: pd_denoise(nsp, x, 2), 1),
        'NSP + refiner (ours)': (lambda x: ref(x, pd_denoise(nsp, x, 2)), 1),
        'NSP + R3 (T=8)': (lambda x: r3(nsp, x, pd_denoise(nsp, x, 2))[0], 9),
    }, xs, fh)
    del xs

    p = per_image(nsp, ref, loader)
    gain = p[:, 1] - p[:, 0]
    np.savetxt(os.path.join(args.out, 'per_image_psnr.csv'), p, fmt='%.4f', delimiter=',', header='nsp,refiner', comments='')
    log(fh, f'per-image ({len(p)} images): NSP={p[:, 0].mean():.4f} refiner={p[:, 1].mean():.4f}  '
            f'improved={100 * (gain > 0).mean():.1f}%  gain median={np.median(gain):+.3f} '
            f'min={gain.min():+.3f} max={gain.max():+.3f} dB')

    pick = []  # largest gains, one block per source image (SIDD val = 40 images x 32 blocks, stored in order)
    for i in np.argsort(-gain):
        if all(i // 32 != j // 32 for j in pick):
            pick.append(int(i))
        if len(pick) == args.n_show:
            break
    log(fh, 'figure blocks: ' + ', '.join(f'#{i} ({gain[i]:+.2f} dB)' for i in pick))
    fh.close()
    figure(nsp, ref, loader.dataset, pick, os.path.join(args.out, 'qualitative'))
    print('saved', os.path.join(args.out, 'qualitative.png'))