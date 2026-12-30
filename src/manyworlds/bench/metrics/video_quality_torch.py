"""Torch (GPU) implementation of ``video_quality.fidelity_curves`` / ``temporal_curves`` for the production pass: the
same definitions (Gaussian SSIM window with OpenCV's kernel size and reflect-101 border, bilinear backward warp with
replicated border), equal to the numpy reference within float32 tolerance (tests/bench/test_video_quality.py)."""

from __future__ import annotations

import numpy as np

from . import video_quality as VQ


class TorchVQ:
    def __init__(self, device: str = "cuda"):
        import torch
        import torch.nn.functional as F

        self.torch, self.F, self.device = torch, F, device
        r = int(round(VQ.SSIM_SIGMA * 4 * 2 + 1)) // 2
        x = np.arange(-r, r + 1, dtype=np.float64)
        k = np.exp(-x * x / (2 * VQ.SSIM_SIGMA ** 2))
        self.k = torch.tensor(k / k.sum(), dtype=torch.float64, device=device)
        self.r = r

    def t(self, x: np.ndarray, dtype=None):
        return self.torch.from_numpy(np.ascontiguousarray(x)).to(self.device, dtype or self.torch.float32)

    def _blur(self, x):
        F, r, k = self.F, self.r, self.k.to(x.dtype)
        x = F.pad(x[:, None], (r, r, r, r), mode="reflect")
        x = F.conv2d(x, k.view(1, 1, 1, -1))
        return F.conv2d(x, k.view(1, 1, -1, 1))[:, 0]

    def _mmean(self, x, m, ok):
        s = (x * m).flatten(1).sum(1) / m.flatten(1).sum(1).clamp(min=1)
        return self.torch.where(ok, s, self.torch.full_like(s, float("nan")))

    @staticmethod
    def _gray(f):
        return 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]

    def _psnr(self, mse, ok):
        torch = self.torch
        p = torch.clamp(10 * torch.log10(255.0 ** 2 / mse.clamp(min=1e-12)), max=VQ.PSNR_CAP)
        p = torch.where(mse <= 0, torch.full_like(p, VQ.PSNR_CAP), p)
        return torch.where(ok, p, torch.full_like(p, float("nan")))

    def _ssim(self, a, b):
        """float64: blur(a * a) - blur(a) ** 2 cancels catastrophically in float32 at 0-255."""
        a, b = a.double(), b.double()
        c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
        ma, mb = self._blur(a), self._blur(b)
        va, vb, cab = self._blur(a * a) - ma * ma, self._blur(b * b) - mb * mb, self._blur(a * b) - ma * mb
        return (((2 * ma * mb + c1) * (2 * cab + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))).float()

    def _match_luma(self, g, s, m, ok):
        n = m.flatten(1).sum(1).clamp(min=1)
        mg = (g * m).flatten(1).sum(1) / n
        ms = (s * m).flatten(1).sum(1) / n
        sg = (((g - mg[:, None, None]) ** 2) * m).flatten(1).sum(1).div(n).sqrt().clamp(min=1e-3)
        ss = (((s - ms[:, None, None]) ** 2) * m).flatten(1).sum(1).div(n).sqrt()
        out = (g - mg[:, None, None]) / sg[:, None, None] * ss[:, None, None] + ms[:, None, None]
        return self.torch.where(ok[:, None, None], out, g).clamp(0, 255)

    def robot_fidelity_curves(self, gen: np.ndarray, src: np.ndarray, robot_mask: np.ndarray, lpips_fn=None
                              ) -> dict[str, np.ndarray]:
        rm = robot_mask.astype(bool)
        ok = self.t(VQ._enough(rm), self.torch.bool)
        g, s, m = self.t(gen), self.t(src), self.t(rm)
        out = {}
        mse = self._mmean(((g - s) ** 2).mean(-1), m, ok)
        out["robot_psnr"] = self._psnr(mse, ok)
        gg, sg = self._gray(g), self._gray(s)
        out["robot_ssim"] = self._mmean(self._ssim(gg, sg), m, ok)
        gl = self._match_luma(gg, sg, m, ok)
        out["robot_psnr_ln"] = self._psnr(self._mmean((gl - sg) ** 2, m, ok), ok)
        out["robot_ssim_ln"] = self._mmean(self._ssim(gl, sg), m, ok)
        out = {k: v.cpu().numpy().astype(np.float64) for k, v in out.items()}
        if lpips_fn is not None:
            c = np.asarray(lpips_fn(VQ.paint_black(gen, ~rm), VQ.paint_black(src, ~rm)), np.float64)
            out["robot_lpips_black"] = np.where(VQ._enough(rm), c, np.nan)
        return out

    def fidelity_curves(self, gen: np.ndarray, src: np.ndarray, robot_mask: np.ndarray, family: str,
                        object_mask: np.ndarray | None = None, lpips_fn=None) -> dict[str, np.ndarray]:
        out = self.robot_fidelity_curves(gen, src, robot_mask, lpips_fn)
        keep = VQ.keep_region(family, robot_mask.astype(bool), object_mask)
        if keep is not None and lpips_fn is not None:
            c = np.asarray(lpips_fn(VQ.paint_black(gen, ~keep), VQ.paint_black(src, ~keep)), np.float64)
            out["keep_lpips_black"] = np.where(VQ._enough(keep), c, np.nan)
        return out

    def _warp(self, x, flow):
        """x (N, H, W, C) sampled at p + flow (N, H, W, 2) -> (warped (N, H, W, C), in-bounds (N, H, W))."""
        torch, F = self.torch, self.F
        n, h, w = flow.shape[:3]
        yy, xx = torch.meshgrid(torch.arange(h, device=self.device, dtype=torch.float32),
                                torch.arange(w, device=self.device, dtype=torch.float32), indexing="ij")
        mx, my = xx + flow[..., 0], yy + flow[..., 1]
        grid = torch.stack([2 * mx / max(w - 1, 1) - 1, 2 * my / max(h - 1, 1) - 1], -1)
        y = F.grid_sample(x.permute(0, 3, 1, 2), grid, mode="bilinear", padding_mode="border", align_corners=True)
        return y.permute(0, 2, 3, 1), (mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1)

    def temporal_curves(self, gen: np.ndarray, src: np.ndarray, bw: np.ndarray, fw: np.ndarray,
                        robot_mask: np.ndarray, object_mask: np.ndarray | None) -> dict[str, np.ndarray]:
        tb, tf = self.t(bw), self.t(fw)
        fws, inb = self._warp(tf, tb)
        s = tb + fws
        valid = inb & ((s ** 2).sum(-1) < VQ.FB_ALPHA * ((tb ** 2).sum(-1) + (fws ** 2).sum(-1)) + VQ.FB_BETA)
        regions = {"robot": robot_mask.astype(bool), "bg": VQ.background_region(robot_mask, object_mask)}
        g, sr = self.t(gen), self.t(src)
        wg, ws = self._warp(g[:-1], tb)[0], self._warp(sr[:-1], tb)[0]
        out = {}
        for name, reg in regions.items():
            m = valid & self.t(reg[1:], self.torch.bool)
            ok = m.flatten(1).sum(1) >= max(1, VQ.MIN_MASK_FRAC * m[0].numel())
            mf = m.float()
            for rel in (False, True):
                e = []
                for frames, warped in ((g, wg), (sr, ws)):
                    nxt = frames[1:]
                    x = self._mmean((nxt - warped).abs().mean(-1), mf, ok)
                    if rel:
                        x = x / self._mmean(nxt.mean(-1), mf, ok).clamp(min=1.0)
                    e.append(x)
                out[f"warp_{name}" + ("_rel" if rel else "")] = (e[0] - e[1]).cpu().numpy().astype(np.float64)
        return out
