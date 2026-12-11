import torch
import torch.nn as nn
import torch.nn.functional as F
from glob import glob
from natsort import natsorted
from torch.utils.data import DataLoader

from TBSN import TBSN_NSP
from dataloader import DatasetForValidation
from utils import batch_PSNR, batch_SSIM


def nsp_features(net, x):  # TBSN_NSP.forward up to (not including) the output head
    if net.scale > 1:
        x = F.interpolate(x, scale_factor=net.scale, mode='bilinear', align_corners=False)
    e1 = net.encoder_level1(net.patch_embed(x))
    e2 = net.encoder_level2(net.down1_2(e1))
    lat = net.latent(net.down2_3(e2))
    d2 = net.decoder_level2(net.reduce_chan_level2(torch.cat([net.up3_2(lat), e2], 1)))
    d1 = net.decoder_level1(torch.cat([net.up2_1(d2), e1], 1))
    return net.refinement(d1)


class TBSN_SANP(TBSN_NSP):
    """Scale-autoregressive NSP. Hop 1 is the original x2 NSP head. Hop 2 predicts the
    residual detail of the next x2 scale, conditioned on hop 1 and the backbone features
    over the even-offset lattice only (dilation 2), the same lattice TBSN keeps blind,
    so the blind spot is preserved. Total scale factor x4."""
    def __init__(self, dim=48, out_ch=3, hid=64, **kwargs):
        kwargs.pop('ids', None)
        super().__init__(dim=dim, out_ch=out_ch, ids=2, **kwargs)
        c_in = dim * 2 + out_ch * 4
        self.hop2 = nn.Sequential(
            nn.Conv2d(c_in, hid, kernel_size=3, padding=2, dilation=2),
            nn.GELU(),
            nn.Conv2d(hid, hid, kernel_size=3, padding=2, dilation=2),
            nn.GELU(),
            nn.Conv2d(hid, out_ch * 16, kernel_size=1),
        )
        nn.init.zeros_(self.hop2[-1].weight)
        nn.init.zeros_(self.hop2[-1].bias)

    def hops(self, x):  # x:[B,C,h,w] in [0,255] -> y1:[B,C,2h,2w], y2:[B,C,4h,4w]
        feat = nsp_features(self, x)
        y1 = self.output(feat)
        ctx = torch.cat([feat, F.pixel_unshuffle(y1 / 255.0, 2)], 1)
        y2 = F.interpolate(y1, scale_factor=2, mode='nearest') + 255.0 * F.pixel_shuffle(self.hop2(ctx), 4)
        return y1, y2

    def forward(self, x):
        return self.hops(x)[1]


def build(arch):
    if arch == 'nsp2': return TBSN_NSP(ids=2)  # control: original single x2 hop
    if arch == 'nsp4': return TBSN_NSP(ids=4)  # control: single x4 hop (paper Tab. 4, t=4)
    if arch == 'sanp': return TBSN_SANP()      # ours: two conditioned x2 hops
    raise ValueError(arch)


def test_stride(arch):
    return 2 if arch == 'nsp2' else 4


def load_init(model, path):
    """Load every pretrained tensor whose name and shape match; return what was skipped/new."""
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    sd = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
    own = model.state_dict()
    keep = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    missing, _ = model.load_state_dict(keep, strict=False)
    return sorted(set(sd) - set(keep)), sorted(missing)


def make_pairs(img, s=5, t=2):
    """NSP cross-scale pairs (Sec. 3.3, n=1, consecutive targets), vectorised: in every
    s x s patch a random consecutive t x t block is the target and one random remaining
    pixel is the input. img:[B,C,H,W] -> inp:[B,C,H/s,W/s], tgt:[B,C,tH/s,tW/s]"""
    B, C, H, W = img.shape
    h, w = H // s, W // s
    x = img[..., :h * s, :w * s].reshape(B, C, h, s, w, s).permute(0, 1, 2, 4, 3, 5).reshape(B, C, h, w, s * s)
    r0 = torch.randint(0, s - t + 1, (B, 1, h, w, 1), device=img.device)
    c0 = torch.randint(0, s - t + 1, (B, 1, h, w, 1), device=img.device)
    ar = torch.arange(t, device=img.device)
    idx = (r0 + ar.repeat_interleave(t)) * s + c0 + ar.repeat(t)  # [B,1,h,w,t*t] row-major
    tgt = x.gather(4, idx.expand(B, C, h, w, t * t))
    tgt = tgt.view(B, C, h, w, t, t).permute(0, 1, 2, 4, 3, 5).reshape(B, C, h * t, w * t)
    score = torch.rand(B, 1, h, w, s * s, device=img.device).scatter_(4, idx, -1.0)
    pick = score.argmax(4, keepdim=True)  # random pixel outside the target block
    inp = x.gather(4, pick.expand(B, C, h, w, 1)).squeeze(4)
    return inp, tgt


def pd_denoise(fn, x, f):
    """NSP inference (Eq. 6-8): split into f*f sub-images, denoise each, average."""
    B, C, H, W = x.shape
    assert H % f == 0 and W % f == 0
    sub = x.view(B, C, H // f, f, W // f, f).permute(0, 3, 5, 1, 2, 4).reshape(B * f * f, C, H // f, W // f)
    y = fn(sub)
    return y.view(B, f * f, *y.shape[1:]).mean(1)


@torch.no_grad()
def evaluate(fn, f, in_glob, gt_glob, limit=0, device='cuda'):
    noisy, clean = natsorted(glob(in_glob)), natsorted(glob(gt_glob))
    if limit:
        noisy, clean = noisy[:limit], clean[:limit]
    loader = DataLoader(DatasetForValidation(noisy, clean, []), 1)
    psnr, ssim = 0., 0.
    for x, gt, _ in loader:
        y = pd_denoise(fn, x.to(device) * 255.0, f)
        y = torch.floor(y + 0.5).clamp(0.0, 255.0) / 255.0
        psnr += batch_PSNR(y, gt)
        ssim += batch_SSIM(y, gt)
    return psnr / len(loader), ssim / len(loader)