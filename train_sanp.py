import os, time, random, argparse
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from glob import glob
from natsort import natsorted

from sanp import build, test_stride, load_init, make_pairs, evaluate

parser = argparse.ArgumentParser()
parser.add_argument('--arch', type=str, default='sanp', choices=['nsp2', 'nsp4', 'sanp'])
parser.add_argument('--init', type=str, default='./ckpts/nsp_tbsn_noseed_it66_3712_8853.pth')
parser.add_argument('--out', type=str, default='./runs/sanp')
parser.add_argument('--cache', type=str, default='/content/drive/MyDrive/nsp/cache/sidd_medium_crops.npy')
parser.add_argument('--build_cache', action='store_true', help='cut random crops from SIDD Medium into --cache and exit')
parser.add_argument('--train_dir', type=str, default='./datasets/SIDD/SIDD_Medium_Srgb/Data/*/*_NOISY_*.PNG')
parser.add_argument('--crops_per_img', type=int, default=12)
parser.add_argument('--crop', type=int, default=400)
parser.add_argument('--in_dir', type=str, default='./datasets/SIDD/valid_data/sidd_v_noisy/*.png')
parser.add_argument('--tg_dir', type=str, default='./datasets/SIDD/valid_data/sidd_v_clean/*.png')
parser.add_argument('--iters', type=int, default=20000)
parser.add_argument('--bs', type=int, default=16, help='batch size (paper: 16)')
parser.add_argument('--ps', type=int, default=160, help='patch size (paper: 160)')
parser.add_argument('--tds', type=int, default=5, help='training PD factor s (paper: 5)')
parser.add_argument('--lr', type=float, default=1e-4, help='paper: 1e-4')
parser.add_argument('--lam', type=float, default=1.0, help='weight of the coarse-scale (hop 1) loss for sanp')
parser.add_argument('--val_every', type=int, default=2000)
parser.add_argument('--val_limit', type=int, default=256, help='validation images during training (0 = all)')
parser.add_argument('--eval', type=str, default='', help="only evaluate: 'init' or a checkpoint path")
parser.add_argument('--hop1', action='store_true', help='with --eval and --arch sanp: evaluate hop 1 only (stride 2)')
parser.add_argument('--seed', type=int, default=0)
args = parser.parse_args()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def build_cache():
    paths = natsorted(glob(args.train_dir))
    assert paths, f'no training images match {args.train_dir}'
    k, c = args.crops_per_img, args.crop
    cache = np.empty((len(paths) * k, c, c, 3), np.uint8)
    for i, p in enumerate(paths):
        img = cv2.imread(p)[:, :, ::-1]
        H, W = img.shape[:2]
        for j in range(k):
            y, x = np.random.randint(0, H - c + 1), np.random.randint(0, W - c + 1)
            cache[i * k + j] = img[y:y + c, x:x + c]
        print(f'{i + 1}/{len(paths)}', end='\r')
    os.makedirs(os.path.dirname(args.cache), exist_ok=True)
    np.save(args.cache, cache)
    print(f'\nsaved {cache.shape} to {args.cache}')


def sample_batch(cache):  # random patch + rot90/flip per sample, [bs,3,ps,ps] in [0,255]
    out = []
    for i in torch.randint(0, cache.shape[0], (args.bs,)).tolist():
        y, x = random.randint(0, cache.shape[1] - args.ps), random.randint(0, cache.shape[2] - args.ps)
        p = torch.rot90(cache[i, y:y + args.ps, x:x + args.ps], random.randint(0, 3), (0, 1))
        out.append(p.flip(1) if random.random() < 0.5 else p)
    return torch.stack(out).permute(0, 3, 1, 2).float()


def step_loss(model, img):
    t = 2 if args.arch == 'nsp2' else 4
    inp, tgt = make_pairs(img, args.tds, t)
    if args.arch == 'sanp':  # VAR-style: supervise every scale, coarse target = area-downsampled
        y1, y2 = model.hops(inp)
        return F.l1_loss(y2, tgt) + args.lam * F.l1_loss(y1, F.avg_pool2d(tgt, 2))
    return F.l1_loss(model(inp), tgt)


def validate(model, tag):
    model.eval()
    if args.hop1:
        fn, f = (lambda s: model.hops(s)[0]), 2
    else:
        fn, f = model, test_stride(args.arch)
    psnr, ssim = evaluate(fn, f, args.in_dir, args.tg_dir, args.val_limit, device)
    model.train()
    line = f'arch={args.arch} {tag} stride={f} limit={args.val_limit or "all"} PSNR={psnr:.4f} SSIM={ssim:.4f}'
    print('>>', line)
    with open(os.path.join(args.out, 'log.txt'), 'a') as fh:
        fh.write(line + '\n')
    return psnr


if __name__ == '__main__':
    if args.build_cache:
        build_cache()
        raise SystemExit
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    model = build(args.arch).to(device)
    skipped, new = load_init(model, args.init)
    print(f'init from {args.init} | not loaded: {skipped} | newly initialised: {new}')
    if args.arch == 'nsp2':
        assert not skipped and not new
    if args.arch == 'sanp':
        assert not skipped and all(k.startswith('hop2.') for k in new)

    if args.eval:
        if args.eval != 'init':
            model.load_state_dict(torch.load(args.eval, map_location='cpu', weights_only=True)['model_state_dict'])
        validate(model, f'eval={os.path.basename(args.eval)}')
        raise SystemExit

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    last = os.path.join(args.out, 'last.pth')
    it = 0
    if os.path.exists(last):
        ckpt = torch.load(last, map_location='cpu', weights_only=True)
        model.load_state_dict(ckpt['model_state_dict'])
        opt.load_state_dict(ckpt['optimizer_state_dict'])
        it = ckpt['iter']
        print(f'resumed from {last} at iter {it}')
    else:
        validate(model, 'iter=0')

    print(f'loading crop cache {args.cache} ...')
    cache = torch.from_numpy(np.load(args.cache)).to(device)
    print(f'cache {tuple(cache.shape)}; training {args.arch} for {args.iters} iters')

    model.train()
    run, t0 = 0., time.time()
    while it < args.iters:
        loss = step_loss(model, sample_batch(cache))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        it += 1
        run += loss.item()
        if it % 100 == 0:
            print(f'iter {it}/{args.iters} loss={run / 100:.4f} {100 / (time.time() - t0):.1f} it/s', flush=True)
            run, t0 = 0., time.time()
        if it % args.val_every == 0 or it == args.iters:
            torch.save({'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': opt.state_dict(), 'iter': it}, last)
            validate(model, f'iter={it}')
            t0 = time.time()