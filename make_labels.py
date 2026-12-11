import os, argparse
import numpy as np
import torch

from sanp import build, load_init, pd_denoise

parser = argparse.ArgumentParser()
parser.add_argument('--cache', type=str, default='/content/drive/MyDrive/nsp/cache/sidd_medium_crops.npy')
parser.add_argument('--model', type=str, default='./ckpts/nsp_tbsn_noseed_it66_3712_8853.pth')
parser.add_argument('--out', type=str, default='/content/drive/MyDrive/nsp/labels')
parser.add_argument('--n', type=int, default=1600, help='number of training crops to label')
parser.add_argument('--size', type=int, default=256, help='crop size (same as SIDD validation blocks)')
parser.add_argument('--chunk', type=int, default=200, help='crops per saved file (resumable)')
parser.add_argument('--bs', type=int, default=8)
parser.add_argument('--T', type=int, default=8, help='R3 iterations')
parser.add_argument('--p', type=float, default=0.16, help='R3 replacement ratio')
parser.add_argument('--seed', type=int, default=0)
args = parser.parse_args()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


@torch.no_grad()
def r3(nsp, x, y0):  # AP-BSN random-replacing refinement (as in test_refine.py): mean and variance over T passes
    outs = []
    for _ in range(args.T):
        mask = torch.rand_like(x) < args.p
        tmp = y0.clone()
        tmp[mask] = x[mask]
        outs.append(pd_denoise(nsp, tmp, 2))
    outs = torch.stack(outs)
    return outs.mean(0), outs.var(0)


if __name__ == '__main__':
    nsp = build('nsp2').to(device).eval()
    skipped, new = load_init(nsp, args.model)
    assert not skipped and not new, (skipped, new)

    cache = np.load(args.cache)
    rng = np.random.RandomState(args.seed)
    idx = rng.choice(len(cache), args.n, replace=False)
    ys = rng.randint(0, cache.shape[1] - args.size + 1, args.n)
    xs = rng.randint(0, cache.shape[2] - args.size + 1, args.n)
    os.makedirs(args.out, exist_ok=True)

    for c in range(0, args.n, args.chunk):
        path = os.path.join(args.out, f'labels_{c // args.chunk:03d}.pt')
        if os.path.exists(path):
            print('exists, skipping', path)
            continue
        torch.manual_seed(args.seed + c)
        sel = range(c, min(c + args.chunk, args.n))
        crops = np.stack([cache[idx[i], ys[i]:ys[i] + args.size, xs[i]:xs[i] + args.size] for i in sel])
        res = {'x': torch.from_numpy(crops).permute(0, 3, 1, 2).contiguous(), 'nsp': [], 'r3': [], 'var': []}
        for b in range(0, len(sel), args.bs):
            x = res['x'][b:b + args.bs].to(device).float()
            with torch.no_grad():
                y0 = pd_denoise(nsp, x, 2)
                m, v = r3(nsp, x, y0)
            res['nsp'].append(y0.half().cpu())
            res['r3'].append(m.half().cpu())
            res['var'].append(v.half().cpu())
        for k in ('nsp', 'r3', 'var'):
            res[k] = torch.cat(res[k])
        torch.save(res, path + '.tmp')
        os.replace(path + '.tmp', path)
        d = (res['r3'].float() - res['nsp'].float()).abs().mean().item()
        print(f'saved {path} ({len(sel)} crops)  mean|R3-NSP|={d:.3f}  mean R3 std={res["var"].float().sqrt().mean():.3f}', flush=True)
    print('done')