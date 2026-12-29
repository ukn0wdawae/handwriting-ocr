import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from models import get_model
from utils import BBox, Detection, Patch


@dataclass
class _Component:
    x: int
    y: int
    w: int
    h: int
    area: int
    mask: NDArray[np.uint8]


class CharacterSegmenter:
    """Segments an image into normalized square character patches for OCR classification."""

    def __init__(self, patch_size: tuple[int, int] = (28, 28)):
        self.patch_size = patch_size

    def __call__(self, image: NDArray[np.uint8]) -> list[Patch]:
        bgr = self._to_bgr(image)
        if bgr is None:
            return []

        ink = self._compute_ink_map(bgr)
        if float(ink.max()) < 15.0 or int(np.sum(ink >= 15.0)) < 4:
            return []

        mask = self._binarize_ink_map(ink)
        comps = self._extract_components(mask)
        if not comps:
            return []

        ref_h, ref_a = self._estimate_reference_stats(comps)
        comps = self._merge_fragments(comps, ref_h, ref_a)
        comps = self._split_touching_components(comps, ref_h, ref_a)
        comps = self._split_by_dot_cue(comps, ref_h, ref_a)
        comps = self._merge_dots(comps, ref_h)
        comps = self._filter_noise_and_punctuation(comps, ref_h)
        if not comps:
            return []

        row_step = max(1, int(round(0.6 * ref_h)))
        comps.sort(key=lambda c: (c.y // row_step, c.x))
        return [self._make_patch(comp) for comp in comps]

    @staticmethod
    def _to_bgr(image: NDArray[np.uint8]) -> NDArray[np.uint8] | None:
        if image is None or image.size == 0 or image.ndim < 2:
            return None
        if image.ndim == 2:
            return cv.cvtColor(image, cv.COLOR_GRAY2BGR)
        if image.ndim == 3 and image.shape[2] == 4:
            return image[:, :, :3]
        if image.ndim == 3 and image.shape[2] == 3:
            return image
        return None

    @staticmethod
    def _compute_ink_map(bgr: NDArray[np.uint8]) -> NDArray[np.float32]:
        height, width = bgr.shape[:2]
        lab = cv.cvtColor(bgr, cv.COLOR_BGR2LAB)
        luminance = lab[:, :, 0].astype(np.float32)
        p02, p50, p98 = np.percentile(luminance, [2, 50, 98])
        light_on_dark = (p98 - p50) > (p50 - p02) * 1.2
        dark_on_light = (p50 - p02) > (p98 - p50) * 1.2

        sigma = max(15.0, min(height, width) * 0.045)
        ds = max(1.0, sigma / 8.0)
        dw = max(16, int(round(width / ds)))
        dh = max(16, int(round(height / ds)))
        interp_ds = cv.INTER_NEAREST if (light_on_dark or dark_on_light) else cv.INTER_AREA
        small = cv.resize(bgr, (dw, dh), interpolation=interp_ds)

        mk = max(5, min(21, int(round(min(height, width) * 0.075 / ds)) | 1))
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (mk, mk))
        if light_on_dark:
            bg_small = cv.morphologyEx(small, cv.MORPH_OPEN, kernel)
        elif dark_on_light:
            bg_small = cv.morphologyEx(small, cv.MORPH_CLOSE, kernel)
        else:
            bg_small = cv.medianBlur(small, mk)

        bg_small_bgr = cv.GaussianBlur(
            bg_small.astype(np.float32), (0, 0), max(2.0, sigma / ds * 0.8)
        )
        bg_bgr = cv.resize(bg_small_bgr, (width, height), interpolation=cv.INTER_LINEAR)
        bg_small_lab = cv.cvtColor(
            np.clip(bg_small_bgr, 0, 255).astype(np.uint8), cv.COLOR_BGR2LAB
        ).astype(np.float32)
        bg_lab = cv.resize(bg_small_lab, (width, height), interpolation=cv.INTER_LINEAR)

        diff_lab = np.linalg.norm(lab.astype(np.float32) - bg_lab, axis=2)
        diff_bgr = np.linalg.norm(bgr.astype(np.float32) - bg_bgr, axis=2)
        ink = (0.5 * diff_lab + 0.5 * diff_bgr).astype(np.float32)

        if dark_on_light:
            bright_excess = np.maximum(0.0, luminance - bg_lab[:, :, 0])
            ink = np.maximum(0.0, ink - 1.5 * bright_excess)
        elif light_on_dark:
            dark_excess = np.maximum(0.0, bg_lab[:, :, 0] - luminance)
            ink = np.maximum(0.0, ink - 1.5 * dark_excess)
        return ink

    @staticmethod
    def _binarize_ink_map(ink: NDArray[np.float32]) -> NDArray[np.uint8]:
        height, width = ink.shape
        mx = float(np.percentile(ink, 99.8))
        if mx < 15.0:
            fg_vals = ink[ink >= 12.0]
            mx = float(np.percentile(fg_vals, 98)) if fg_vals.size > 0 else float(ink.max())
        ink_u8 = np.clip(ink / max(mx, 1e-6) * 255.0, 0, 255).astype(np.uint8)
        otsu_val, _ = cv.threshold(ink_u8, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
        high_thr = otsu_val / 255.0 * mx
        low_thr = max(float(np.percentile(ink, 75)) + 4.0, 0.76 * high_thr)

        strong = ink >= high_thr
        weak = (ink >= low_thr).astype(np.uint8)
        _, labels_w = cv.connectedComponents(weak, connectivity=8)
        keep_labels = np.unique(labels_w[strong])
        keep_labels = keep_labels[keep_labels > 0]
        mask = np.isin(labels_w, keep_labels).astype(np.uint8)

        if min(height, width) >= 1200:
            mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        return mask

    @staticmethod
    def _extract_components(mask: NDArray[np.uint8]) -> list[_Component]:
        num_c, labels, stats, _ = cv.connectedComponentsWithStats(mask, connectivity=8)
        comps: list[_Component] = []
        for idx in range(1, num_c):
            x, y, w, h, area = (int(v) for v in stats[idx])
            if area < 3:
                continue
            comp_mask = (labels[y : y + h, x : x + w] == idx).astype(np.uint8)
            comps.append(_Component(x=x, y=y, w=w, h=h, area=area, mask=comp_mask))
        return comps

    @staticmethod
    def _estimate_reference_stats(comps: list[_Component]) -> tuple[float, float]:
        heights = [c.h for c in comps]
        areas = [c.area for c in comps]
        p90_h = float(np.percentile(heights, 90))
        p90_a = float(np.percentile(areas, 90))
        plausible = [c for c in comps if c.h >= 0.30 * p90_h and c.area >= 0.05 * p90_a]
        if not plausible:
            plausible = comps
        ref_h = float(np.median([c.h for c in plausible]))
        ref_a = float(np.median([c.area for c in plausible]))
        return max(ref_h, 1.0), max(ref_a, 1.0)

    @staticmethod
    def _merge_pair(a: _Component, b: _Component) -> _Component:
        nx1 = min(a.x, b.x)
        ny1 = min(a.y, b.y)
        nx2 = max(a.x + a.w, b.x + b.w)
        ny2 = max(a.y + a.h, b.y + b.h)
        nw = nx2 - nx1
        nh = ny2 - ny1
        merged = np.zeros((nh, nw), dtype=np.uint8)
        merged[a.y - ny1 : a.y - ny1 + a.h, a.x - nx1 : a.x - nx1 + a.w] |= a.mask
        merged[b.y - ny1 : b.y - ny1 + b.h, b.x - nx1 : b.x - nx1 + b.w] |= b.mask
        return _Component(x=nx1, y=ny1, w=nw, h=nh, area=int(merged.sum()), mask=merged)

    def _merge_fragments(
        self, comps: list[_Component], ref_h: float, ref_a: float
    ) -> list[_Component]:
        changed = True
        while changed:
            changed = False
            used: set[int] = set()
            comps.sort(key=lambda c: c.area, reverse=True)
            for fi in range(len(comps) - 1, -1, -1):
                if fi in used:
                    continue
                frag = comps[fi]
                if not (
                    frag.area < 0.15 * ref_a
                    and min(frag.w, frag.h) < 0.30 * ref_h
                    and frag.h < 0.45 * ref_h
                ):
                    continue
                best_ci = None
                best_dist = float("inf")
                for ci, cand in enumerate(comps):
                    if ci == fi or ci in used or cand.area < frag.area:
                        continue
                    # Keep dots strictly above stems unmerged until after splitting
                    if frag.y + frag.h <= cand.y + 0.05 * cand.h:
                        continue
                    dx = max(0, max(frag.x, cand.x) - min(frag.x + frag.w, cand.x + cand.w))
                    dy = max(0, max(frag.y, cand.y) - min(frag.y + frag.h, cand.y + cand.h))
                    dist = float(np.hypot(dx, dy))
                    if dist > max(4.0, 0.08 * ref_h):
                        continue
                    uw = max(frag.x + frag.w, cand.x + cand.w) - min(frag.x, cand.x)
                    uh = max(frag.y + frag.h, cand.y + cand.h) - min(frag.y, cand.y)
                    if uw <= max(cand.w, 1.05 * ref_h) and uh <= max(cand.h, 1.30 * ref_h):
                        if dist < best_dist:
                            best_dist = dist
                            best_ci = ci
                if best_ci is not None:
                    comps[best_ci] = self._merge_pair(comps[best_ci], frag)
                    used.add(fi)
                    changed = True
            if changed:
                comps = [c for idx, c in enumerate(comps) if idx not in used]
        return comps

    def _split_touching_components(
        self, comps: list[_Component], ref_h: float, ref_a: float
    ) -> list[_Component]:
        normal_ws = [
            c.w for c in comps if c.h >= 0.45 * ref_h and 0.35 * ref_h <= c.w <= 1.15 * ref_h
        ]
        ref_w = float(np.median(normal_ws)) if normal_ws else 0.7 * ref_h

        result: list[_Component] = []
        for comp in comps:
            if comp.h >= 0.45 * ref_h:
                result.extend(self._split_single_component(comp, ref_h, ref_w, ref_a))
            else:
                result.append(comp)
        return result

    @staticmethod
    def _candidate_valleys(
        mask: NDArray[np.uint8], x_min: int, x_max: int, ref_h: float
    ) -> list[tuple[float, float, int]]:
        col_sum = mask.sum(axis=0).astype(np.float32)
        ks = max(5, int(round(0.08 * ref_h)) | 1)
        proj = cv.GaussianBlur(col_sum.reshape(1, -1), (ks, 1), max(1.2, 0.03 * ref_h)).ravel()

        valleys: list[tuple[float, float, int]] = []
        for x in range(x_min, x_max):
            if proj[x] <= proj[max(0, x - 1)] and proj[x] <= proj[min(len(proj) - 1, x + 1)]:
                left_peak = float(proj[:x].max()) if x > 0 else 1.0
                right_peak = float(proj[x + 1 :].max()) if x + 1 < len(proj) else 1.0
                ratio = float(proj[x]) / max(1.0, min(left_peak, right_peak))
                valleys.append((float(proj[x]), ratio, x))

        gx = x_min + int(np.argmin(proj[x_min:x_max]))
        left_peak = float(proj[:gx].max()) if gx > 0 else 1.0
        right_peak = float(proj[gx + 1 :].max()) if gx + 1 < len(proj) else 1.0
        valleys.append(
            (float(proj[gx]), float(proj[gx]) / max(1.0, min(left_peak, right_peak)), gx)
        )
        valleys.sort()

        chosen: list[tuple[float, float, int]] = []
        min_sep = max(4, int(round(0.15 * ref_h)))
        for val, ratio, vx in valleys:
            if all(abs(vx - cx) >= min_sep for _, _, cx in chosen):
                chosen.append((val, ratio, vx))
        return chosen

    @staticmethod
    def _dp_min_seam(
        mask: NDArray[np.uint8], x_min: int, x_max: int, step_penalty: float = 0.15
    ) -> tuple[int, list[int]]:
        height, width = mask.shape
        cost = mask.astype(np.float32)
        dp = np.full((height, width), 1e9, dtype=np.float32)
        dp[0, x_min:x_max] = cost[0, x_min:x_max]

        for row in range(1, height):
            prev = dp[row - 1, x_min:x_max]
            best = prev.copy()
            if x_max - x_min > 1:
                left = np.empty_like(prev)
                left[0] = 1e9
                left[1:] = prev[:-1] + step_penalty
                right = np.empty_like(prev)
                right[-1] = 1e9
                right[:-1] = prev[1:] + step_penalty
                best = np.minimum(best, np.minimum(left, right))
            dp[row, x_min:x_max] = best + cost[row, x_min:x_max]

        end_x = x_min + int(np.argmin(dp[-1, x_min:x_max]))
        seam = [end_x]
        for row in range(height - 1, 0, -1):
            cx = seam[-1]
            lo = max(x_min, cx - 1)
            hi = min(x_max, cx + 2)
            cands = [dp[row - 1, px] + step_penalty * abs(cx - px) for px in range(lo, hi)]
            seam.append(lo + int(np.argmin(cands)))
        seam.reverse()
        ink_hits = sum(int(mask[row, seam[row]]) for row in range(height))
        return ink_hits, seam

    @staticmethod
    def _make_tight_component(
        sub_bool: NDArray[np.bool_], offset_x: int, offset_y: int
    ) -> _Component | None:
        if not np.any(sub_bool):
            return None
        ry, rx = np.where(sub_bool)
        x0, x1 = int(rx.min()), int(rx.max()) + 1
        y0, y1 = int(ry.min()), int(ry.max()) + 1
        cm = sub_bool[y0:y1, x0:x1].astype(np.uint8)
        return _Component(
            x=offset_x + x0,
            y=offset_y + y0,
            w=x1 - x0,
            h=y1 - y0,
            area=int(cm.sum()),
            mask=cm,
        )

    def _split_single_component(
        self, comp: _Component, ref_h: float, ref_w: float, ref_a: float, depth: int = 0
    ) -> list[_Component]:
        if depth >= 6:
            return [comp]
        w, h, m = comp.w, comp.h, comp.mask
        tier_a = w > 1.45 * max(h, ref_h) or w > 1.82 * ref_w
        tier_b = w > 1.32 * ref_w and w > 0.72 * ref_h
        if not (tier_a or tier_b):
            return [comp]

        min_w = max(5, int(round(0.16 * ref_h)))
        if w < 2 * min_w + 2:
            return [comp]
        x_min, x_max = min_w, w - min_w

        dt = cv.distanceTransform(m, cv.DIST_L2, 5)
        fg_dt = dt[m > 0]
        stroke_w = max(2.0, 2.0 * float(np.percentile(fg_dt, 85)) if fg_dt.size > 0 else 4.0)
        thick_ink = stroke_w >= 0.18 * ref_h

        valleys = self._candidate_valleys(m, x_min, x_max, ref_h)
        corridor = max(6, int(round(0.22 * ref_h)))
        min_h = 0.42 * ref_h
        min_a = max(15, int(0.15 * ref_a))
        xs = np.arange(w)[None, :]

        best_split: tuple[_Component, _Component] | None = None
        best_hits = 10**9
        for _, ratio, vx in valleys[:5]:
            c_lo = max(x_min, vx - corridor)
            c_hi = min(x_max, vx + corridor + 1)
            if c_hi <= c_lo + 1:
                continue
            hits, seam = self._dp_min_seam(m, c_lo, c_hi, step_penalty=0.15)
            very_clean = hits <= 0.42 * stroke_w and w > 1.45 * ref_w
            if not tier_a and ratio > 0.36 and not very_clean:
                continue

            if tier_a:
                max_hits = 1.60 * stroke_w
            elif thick_ink:
                max_hits = 0.85 * stroke_w
            else:
                max_hits = 0.45 * stroke_w
            if w > 1.75 * ref_h:
                max_hits = max(max_hits, 0.28 * h)
            if hits > max_hits:
                continue

            seam_arr = np.array(seam)[:, None]
            lc = self._make_tight_component((m > 0) & (xs < seam_arr), comp.x, comp.y)
            rc = self._make_tight_component((m > 0) & (xs > seam_arr), comp.x, comp.y)
            if lc is None or rc is None:
                continue
            if (
                lc.h < min_h
                or rc.h < min_h
                or lc.area < min_a
                or rc.area < min_a
                or lc.w < 0.15 * ref_h
                or rc.w < 0.15 * ref_h
            ):
                continue
            if hits < best_hits:
                best_hits = hits
                best_split = (lc, rc)

        if best_split is None:
            return [comp]
        return self._split_single_component(
            best_split[0], ref_h, ref_w, ref_a, depth + 1
        ) + self._split_single_component(best_split[1], ref_h, ref_w, ref_a, depth + 1)

    def _split_by_dot_cue(
        self, comps: list[_Component], ref_h: float, ref_a: float
    ) -> list[_Component]:
        dots = [c for c in comps if c.w < 0.45 * ref_h and c.h < 0.45 * ref_h and c.area >= 4]
        result: list[_Component] = []
        for comp in comps:
            if not (comp.h >= 0.45 * ref_h and comp.w > 0.68 * ref_h):
                result.append(comp)
                continue
            did_split = False
            for dot in dots:
                if dot.y >= comp.y or dot.y + dot.h > comp.y + 0.25 * comp.h:
                    continue
                if comp.y - (dot.y + dot.h) > 0.65 * ref_h:
                    continue
                dcx = dot.x + dot.w / 2.0
                if not (comp.x - 0.15 * ref_h <= dcx <= comp.x + comp.w + 0.15 * ref_h):
                    continue
                rel_x = dcx - comp.x
                if rel_x > 0.58 * comp.w and rel_x > 0.35 * ref_h:
                    vx = int(round(dot.x - comp.x - 0.05 * ref_h))
                elif rel_x < 0.42 * comp.w and (comp.w - rel_x) > 0.35 * ref_h:
                    vx = int(round(dot.x + dot.w - comp.x + 0.05 * ref_h))
                else:
                    continue

                min_w = max(5, int(round(0.14 * ref_h)))
                c_lo = max(min_w, vx - max(6, int(0.18 * ref_h)))
                c_hi = min(comp.w - min_w + 1, vx + max(6, int(0.18 * ref_h)))
                if c_hi <= c_lo + 1:
                    continue
                dt = cv.distanceTransform(comp.mask, cv.DIST_L2, 5)
                fg_dt = dt[comp.mask > 0]
                sw = max(2.0, 2.0 * float(np.percentile(fg_dt, 85)) if fg_dt.size > 0 else 4.0)
                hits, seam = self._dp_min_seam(comp.mask, c_lo, c_hi, step_penalty=0.15)
                if hits <= 1.25 * sw:
                    xs = np.arange(comp.w)[None, :]
                    seam_arr = np.array(seam)[:, None]
                    lc = self._make_tight_component(
                        (comp.mask > 0) & (xs < seam_arr), comp.x, comp.y
                    )
                    rc = self._make_tight_component(
                        (comp.mask > 0) & (xs > seam_arr), comp.x, comp.y
                    )
                    if (
                        lc is not None
                        and rc is not None
                        and lc.h >= 0.42 * ref_h
                        and rc.h >= 0.42 * ref_h
                        and lc.area >= max(15, int(0.12 * ref_a))
                        and rc.area >= max(15, int(0.12 * ref_a))
                    ):
                        result.extend([lc, rc])
                        did_split = True
                        break
            if not did_split:
                result.append(comp)
        return result

    def _merge_dots(self, comps: list[_Component], ref_h: float) -> list[_Component]:
        stems = [idx for idx, c in enumerate(comps) if c.h >= 0.45 * ref_h]
        dots = [
            idx
            for idx, c in enumerate(comps)
            if c.w < 0.45 * ref_h and c.h < 0.45 * ref_h and c.area >= 4
        ]
        used: set[int] = set()
        dot_to_stem: dict[int, list[int]] = {}
        for di in dots:
            dot = comps[di]
            dcx = dot.x + dot.w / 2.0
            best_si = None
            best_score = float("inf")
            for si in stems:
                stem = comps[si]
                if dot.y >= stem.y or dot.y + dot.h > stem.y + 0.25 * stem.h:
                    continue
                gap_y = stem.y - (dot.y + dot.h)
                if gap_y > 0.85 * ref_h:
                    continue
                top_h = max(1, int(0.35 * stem.h))
                _, xs_top = np.where(stem.mask[:top_h, :] > 0)
                s_top_cx = stem.x + (float(xs_top.mean()) if xs_top.size > 0 else stem.w / 2.0)
                if abs(dcx - s_top_cx) > max(0.55 * stem.w, 0.45 * ref_h):
                    continue
                gap_x = max(0, max(dot.x, stem.x) - min(dot.x + dot.w, stem.x + stem.w))
                if gap_x > 0.40 * ref_h:
                    continue
                score = max(0.0, float(gap_y)) + 2.0 * abs(dcx - s_top_cx)
                if score < best_score:
                    best_score = score
                    best_si = si
            if best_si is not None:
                dot_to_stem.setdefault(best_si, []).append(di)
                used.add(di)

        for si, dis in dot_to_stem.items():
            for di in dis:
                comps[si] = self._merge_pair(comps[si], comps[di])
        return [c for idx, c in enumerate(comps) if idx not in used]

    @staticmethod
    def _filter_noise_and_punctuation(comps: list[_Component], ref_h: float) -> list[_Component]:
        min_area = max(12, int(0.015 * ref_h * ref_h))
        return [
            c
            for c in comps
            if not (c.w < 0.36 * ref_h and c.h < 0.36 * ref_h)
            and c.area >= min_area
            and max(c.w, c.h) >= 0.30 * ref_h
        ]

    def _make_patch(self, comp: _Component) -> Patch:
        ph, pw = self.patch_size
        inner = max(1, int(round(min(ph, pw) * 20.0 / 28.0)))

        dt = cv.distanceTransform(comp.mask, cv.DIST_L2, 5)
        fg_dt = dt[comp.mask > 0]
        stroke_w = 2.0 * float(np.percentile(fg_dt, 80)) if fg_dt.size > 0 else 2.0

        scale = float(inner) / max(comp.w, comp.h)
        sw_patch = stroke_w * scale

        ss = 3
        new_w = max(1, int(round(comp.w * scale * ss)))
        new_h = max(1, int(round(comp.h * scale * ss)))
        src = comp.mask.astype(np.float32)
        interp = cv.INTER_AREA if new_w < comp.w else cv.INTER_LINEAR
        resized = cv.resize(src, (new_w, new_h), interpolation=interp)

        if sw_patch < 2.3:
            rad = max(1, min(3, int(round((2.4 - sw_patch) * ss / 2.0))))
            k = 2 * rad + 1
            resized = cv.dilate(resized, cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k)))
        elif sw_patch > 3.2:
            rad = max(1, min(2, int(round((sw_patch - 2.6) * ss / 2.0))))
            k = 2 * rad + 1
            resized = cv.erode(resized, cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k)))

        canvas_hi = np.zeros((ph * ss, pw * ss), dtype=np.float32)
        ox = (pw * ss - new_w) // 2
        oy = (ph * ss - new_h) // 2
        canvas_hi[oy : oy + new_h, ox : ox + new_w] = resized

        patch = cv.resize(canvas_hi, (pw, ph), interpolation=cv.INTER_AREA)
        patch = cv.GaussianBlur(patch, (0, 0), 0.45)
        peak = float(patch.max())
        if peak > 1e-6:
            patch = patch / peak
        patch = np.clip(patch, 0.0, 1.0).astype(np.float32)
        return Patch(bbox=BBox(comp.x, comp.y, comp.w, comp.h), pixels=patch)


class OpticalCharacterRecognition:
    """Character-based OCR class, implementing a two-stage segment-then-classify pipeline."""

    def __init__(
        self,
        segmenter: CharacterSegmenter,
        classifier: nn.Module,
        class_labels: list[str],
        confidence_threshold: float = 0.2,
        device: str | torch.device = "cpu",
    ):
        self.segmenter = segmenter
        self.classifier = classifier.eval().to(device)
        self.class_labels = class_labels
        self.confidence_threshold = confidence_threshold
        self.device = device

    @staticmethod
    def new_from_checkpoint(checkpoint: Path, **kwargs) -> "OpticalCharacterRecognition":
        """Instantiate a new OCR model from a checkpoint file."""
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        classes = ckpt["classes"]
        model = get_model(ckpt["model_slug"], num_classes=len(classes))
        model.load_state_dict(ckpt["model_state_dict"])
        return OpticalCharacterRecognition(
            segmenter=CharacterSegmenter(),
            classifier=model,
            class_labels=classes,
            **kwargs,
        )

    def process_image(self, image: NDArray[np.uint8]) -> list[Detection]:
        """Take an image containing handwritten text and return a list of detected characters."""
        patches = self.segmenter(image)
        if not patches:
            return []
        torch_data = (
            torch.from_numpy(np.array([np.atleast_3d(patch.pixels) for patch in patches]))
            .to(self.device)
            .permute(0, 3, 1, 2)
        )
        with torch.no_grad():
            predictions = torch.softmax(self.classifier(torch_data), dim=-1)
        ids = torch.argmax(predictions, dim=-1)
        confidence = torch.max(predictions, dim=-1).values
        detections = []
        for patch, idx, score in zip(patches, ids, confidence):
            if score > self.confidence_threshold:
                detections.append(Detection(bbox=patch.bbox, label=self.class_labels[idx]))

        return detections

    def annotate(self, image: NDArray[np.uint8]) -> np.ndarray:
        detections = self.process_image(image)
        annotated = image.copy()
        for detection in detections:
            x1, y1, x2, y2 = detection.bbox.xyxy
            cv.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv.putText(
                annotated,
                detection.label,
                (x1, y1 - 5),
                cv.FONT_HERSHEY_PLAIN,
                0.1 + (y2 - y1) / 25,
                (0, 255, 0),
                2,
            )
        return annotated


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OCR model")
    parser.add_argument(
        "checkpoint",
        type=Path,
        help="Path to checkpoint containing model weights plus all metadata to "
        "instantiate the model and label things.",
    )
    parser.add_argument("image", type=Path, help="Path to the image to annotate.")
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.5,
        help="Confidence threshold in the class label to call it a valid detection.",
    )
    args = parser.parse_args()

    im = cv.imread(str(args.image))
    if im is None:
        raise FileNotFoundError(args.image)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    classes = ckpt["classes"]
    model = get_model(ckpt["model_slug"], num_classes=len(classes))
    model.load_state_dict(ckpt["model_state_dict"])

    ocr = OpticalCharacterRecognition(
        segmenter=CharacterSegmenter(),
        classifier=model,
        class_labels=classes,
        confidence_threshold=args.confidence,
    )
    annotated = ocr.annotate(im)

    cv.imshow("Annotated", annotated)
    cv.waitKey(0)
    cv.destroyAllWindows()
