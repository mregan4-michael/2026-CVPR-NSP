import os, math, time, argparse, torch
import torch.nn.functional as F
from glob import glob
from natsort import natsorted
from tqdm import tqdm
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from TBSN import TBSN_NSP
from dataloader import DatasetForValidation
from utils import batch_SSIM, batch_PSNR

parser = argparse.ArgumentParser()
parser.add_argument('--in_dir', type=str, default='./datasets/SIDD/valid_data/sidd_v_noisy/*.png')
parser.add_argument('--tg_dir', type=str, default='./datasets/SIDD/valid_data/sidd_v_clean/*.png')
parser.add_argument('--model', type=str, default='./ckpts/nsp_tbsn_noseed_it66_3712_8853.pth')
parser.add_argument('--ids', type=int, default=2, help='test PD stride')
parser.add_argument('--mode', type=str, default='base',
                    choices=['base', 'median', 'ens', 'double', 'r3', 'ens_r3'])
parser.add_argument('--r3_T', type=int, default=8, help='R3 iterations')
parser.add_argument('--r3_p', type=float, default=0.16, help='R3 replacement ratio')
parser.add_argument('--limit', type=int, default=0, help='only test the first N images (0 = all)')
parser.add_argument('--save', action='store_true', help='save denoised images')
parser.add_argument('--seed', type=int, default=0)
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(args.seed)


def pixel_unshuffle(x):  # [B,C,H,W] -> [B*ids*ids, C, H/ids, W/ids]
    sz = x.size()[-2:]
    p_h, p_w = [math.ceil(s / args.ids) * args.ids - s for s in sz]
    x = x if p_h == 0 and p_w == 0 else F.pad(x, (0, p_w, 0, p_h), 'reflect')
    B, C, H, W = x.size()
    h, w = H // args.ids, W // args.ids
    x = x.contiguous().view(B, C, h, args.ids, w, args.ids)
    y = x.permute(0, 3, 5, 1, 2, 4).contiguous()
    return y.view(B * args.ids * args.ids, C, h, w), sz


def fuse(x, sz, how):  # [B*ids*ids, C, H, W] -> [B, C, H, W]
    B, C, H, W = x.size()
    x = x.view(B // (args.ids * args.ids), args.ids * args.ids, C, H, W)
    x = x.median(dim=1).values if how == 'median' else x.mean(dim=1)
    return x[..., :sz[0], :sz[1]]


def nsp(x, how='mean'):  # one NSP denoising pass, x in [0,255]
    im, sz = pixel_unshuffle(x)
    return fuse(model(im), sz, how)


def ensemble(x):  # 8 dihedral transforms, batched into one forward pass
    ts = [(f, k) for f in (False, True) for k in range(4)]
    batch = torch.cat([torch.rot90(x.flip(-1) if f else x, k, (-2, -1)) for f, k in ts])
    outs = nsp(batch).chunk(len(ts))
    res = 0
    for (f, k), y in zip(ts, outs):
        y = torch.rot90(y, -k, (-2, -1))
        res = res + (y.flip(-1) if f else y)
    return res / len(ts)


def r3(x, y0):  # AP-BSN random-replacing refinement
    outs = []
    for _ in range(args.r3_T):
        mask = torch.rand_like(x) < args.r3_p
        tmp = y0.clone()
        tmp[mask] = x[mask]
        outs.append(nsp(tmp))
    return torch.stack(outs).mean(0)


def denoise(x):
    if args.mode == 'base':   return nsp(x)
    if args.mode == 'median': return nsp(x, 'median')
    if args.mode == 'ens':    return ensemble(x)
    if args.mode == 'double': return nsp(nsp(x))
    if args.mode == 'r3':     return r3(x, nsp(x))
    if args.mode == 'ens_r3': return r3(x, ensemble(x))


if __name__ == '__main__':
    model = TBSN_NSP(ids=args.ids).to(device)
    ckpt = torch.load(args.model, weights_only=True)
    model.load_state_dict(ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt)
    model.eval()

    noise_imgs = natsorted(glob(args.in_dir))
    clean_imgs = natsorted(glob(args.tg_dir))
    if args.limit:
        noise_imgs, clean_imgs = noise_imgs[:args.limit], clean_imgs[:args.limit]
    out_dir = f"results/refine_{args.mode}"
    if args.save:
        os.makedirs(out_dir, exist_ok=True)

    loader = DataLoader(DatasetForValidation(noise_imgs, clean_imgs, []), 1)
    psnr_sum, ssim_sum, t0 = 0., 0., time.time()
    for i, (noisy, clean, _) in enumerate(tqdm(loader)):
        with torch.no_grad():
            out = denoise(noisy.to(device) * 255.0)
        out = torch.floor(out + 0.5).clamp(0.0, 255.0) / 255.0
        psnr_sum += batch_PSNR(out, clean)
        ssim_sum += batch_SSIM(out, clean)
        if args.save:
            save_image(out, os.path.join(out_dir, f"{i:04d}.png"))

    n = len(loader)
    line = (f"mode={args.mode} n={n} PSNR={psnr_sum/n:.4f} SSIM={ssim_sum/n:.4f} "
            f"time={time.time()-t0:.0f}s r3_T={args.r3_T} r3_p={args.r3_p} seed={args.seed}")
    print('>>', line)
    os.makedirs("results", exist_ok=True)
    with open("results/refine_log.txt", "a") as f:
        f.write(line + "\n")