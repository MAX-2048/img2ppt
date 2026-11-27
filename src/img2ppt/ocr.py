"""OCR：调用 RapidOCR，输出 [[x0, y0, x1, y1, 文字, 置信度, 角度?], ...]（按从上到下、从左到右排序）。

第 7 项角度只在"弧形文字补检"里出现：那类字框是轴对齐的方框，靠字距摊在圆环上，
字本身是转过的，必须把角度一起带下去，重建文本框时才不会拉直。
"""
import hashlib
import importlib.metadata
import json
import math
import os
import time
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .fonts import find_cjk_font_file


_THREADS = 0  # 0 = 引擎默认（占满所有核）；>0 时每个会话只用这么多线程

# 内容哈希缓存的规则版本：识别流程有实质变化但代码没变（比如外部模型/服务调整）时手动 +1
OCR_CACHE_VERSION = 1

_PROC_START = time.time()  # 用来区分「本进程刚写的缓存」与「上一次任务留下的缓存」


def set_threads(n):
    """限制 OCR 会话的线程数：多图并发时设 1，让每张图只占一个核。"""
    global _THREADS
    _THREADS = int(n)


def _engine():
    kw = {}
    if _THREADS:
        kw = {"intra_op_num_threads": _THREADS, "inter_op_num_threads": _THREADS}
    try:
        from rapidocr_onnxruntime import RapidOCR
        return RapidOCR(**kw), "v1"
    except ImportError:
        pass
    try:
        from rapidocr import RapidOCR
        return RapidOCR(), "v2"
    except ImportError as e:
        raise SystemExit("未安装 OCR 引擎：pip install rapidocr-onnxruntime") from e


def _infer(eng, ver, img_bgr, use_cls=True):
    """统一 v1 / v2 两种引擎的输出：[(pts, txt, score), ...]。"""
    kw = {} if use_cls else {"use_cls": False}
    if ver == "v1":
        try:
            res, _ = eng(img_bgr, **kw)
        except TypeError:
            res, _ = eng(img_bgr)
        return [(pts, txt, float(score)) for pts, txt, score in (res or [])]
    try:
        res = eng(img_bgr, **kw)
    except TypeError:
        res = eng(img_bgr)
    return list(zip(res.boxes if res.boxes is not None else [], res.txts or [], res.scores or []))


def _to_box(pts):
    pts = np.array(pts, dtype=float)
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    return [int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))]


# 小字补检：整图识别对十几像素高的灰色小字容易漏（实测"来源：…"整行漏掉）
INK_GRAY = 190      # 低于它算有墨迹
INK_SAT = 40        # 饱和度低于它算灰/黑文字，彩色装饰不参与补检
RETRY_SCALE = 4     # 小字放大倍数上限
RETRY_TARGET_H = 40  # 补检裁切放大后的目标字高：≤13px 的最小条带仍用 4 倍（实测 2 倍会丢贴边小字），中高条带才降倍数
RETRY_CONF = 0.85


def _overlaps(box, boxes, frac=0.5):
    """box 被已有框覆盖超过 frac 就认为重复。"""
    area = max(1, (box[2] - box[0]) * (box[3] - box[1]))
    for b in boxes:
        ox = min(box[2], b[2]) - max(box[0], b[0])
        oy = min(box[3], b[3]) - max(box[1], b[1])
        if ox > 0 and oy > 0 and ox * oy >= frac * area:
            return True
    return False


def _band_text_rhythm(sub):
    """候选条带是否带"字符节奏"：一串宽度相近、间距紧凑的列簇才像一行小字。

    网格线残段、装饰纹路、散点这类稀疏残渣的列簇又少又散（间距是簇宽的
    几十倍，实测 9~100 倍），送进识别器只会每档留白空跑一次推理；而真文字
    行的簇间距不超过簇宽的三倍（实测 0.2~0.5 倍）。这是对"稀疏残渣条带"
    这一类场景的过滤，不针对单张图。
    """
    col = sub.any(axis=0)
    d = np.diff(np.r_[0, col.astype(np.int8), 0])
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0]
    n = min(len(starts), len(ends))
    if n < 3:
        return False
    widths = (ends[:n] - starts[:n]).astype(float)
    gaps = (starts[1:] - ends[:n - 1]).astype(float)
    return float(np.median(gaps)) <= 3.0 * max(1.0, float(np.median(widths)))


def _retry_small_text(pil, out, eng, ver, max_bands=6):
    """把"没被现有框覆盖的灰色细墨迹行"裁出来放大再识别一次，补上漏检的小字。"""
    rgb = np.array(pil)
    h, w = rgb.shape[:2]
    gray = rgb.mean(axis=2)
    sat = rgb.max(axis=2) - rgb.min(axis=2)
    ink = (gray < INK_GRAY) & (sat < INK_SAT)
    cover = np.zeros((h, w), bool)
    for x0, y0, x1, y1, *_ in out:
        cover[max(0, y0 - 3):y1 + 3, max(0, x0 - 3):x1 + 3] = True
    rest = ink & ~cover
    rows = rest.sum(axis=1)
    heights = [o[3] - o[1] for o in out] or [20]
    max_h = max(14, int(round(1.6 * float(np.median(heights)))))
    bands = []
    y = 0
    while y < h:
        if rows[y] >= 2:
            y2 = y
            while y2 + 1 < h and rows[y2 + 1] >= 2:
                y2 += 1
            if 5 <= y2 - y + 1 <= max_h:
                xs = np.where(rest[y:y2 + 1].any(axis=0))[0]
                if len(xs) and xs[-1] - xs[0] >= 0.05 * w:
                    bands.append((int(xs[0]), y, int(xs[-1]) + 1, y2 + 1))
            y = y2 + 1
        else:
            y += 1
    added = []
    for x0, y0, x1, y1 in bands[:max_bands]:
        if not _band_text_rhythm(rest[y0:y1, x0:x1]):
            continue
        # 放大倍数按条带高度自适应：目标是把字送到识别友好高度，高条带
        # 一律 4 倍只是白付 16 倍像素的检测代价（20px 高的字 2 倍就够认）
        scale = max(2, min(RETRY_SCALE, round(RETRY_TARGET_H / (y1 - y0))))
        # 裁切时多留几像素、放大后四周再补白：文字贴着裁切边时检测会整行丢字
        # （实测只认出结尾的括号）。不同行高的图对留白敏感度不同，换两档再试一次
        got = []
        for pad in (6, 4, 10):
            cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
            crop = pil.crop((cx0, cy0, min(w, x1 + pad), min(h, y1 + pad)))
            crop = crop.resize((crop.width * scale, crop.height * scale),
                               Image.LANCZOS)
            canvas = Image.new("RGB", (crop.width + 80, crop.height + 80), (255, 255, 255))
            canvas.paste(crop, (40, 40))
            # 条带是按行合并出的水平区域，不需要方向分类，省掉 cls 一次模型调用
            for pts, txt, score in _infer(eng, ver, np.array(canvas)[:, :, ::-1].copy(),
                                          use_cls=False):
                if float(score) < RETRY_CONF or len(str(txt).strip()) < 2:
                    continue
                b = _to_box(pts)
                b = [(b[0] - 40) // scale + cx0, (b[1] - 40) // scale + cy0,
                     (b[2] - 40) // scale + cx0, (b[3] - 40) // scale + cy0]
                if _overlaps(b, out + added + got):
                    continue
                got.append([b[0], b[1], b[2], b[3], str(txt), round(float(score), 3)])
            if got:
                break
        added += got
    return added


# 环形排版的弧形文字：检测器对横排 / 小角度倾斜很准，但文字沿着圆环转上百度时
# 整段会漏检（实测"安全合规风险 / 版本管理混乱 / 数据分布漂移"三条全丢）。
# 做法：找出没被常规 OCR 覆盖的白字块 → 归到它贴着的圆环 → 把这段弧转正识别一次
# → 再把识别出的字按展开后的字距摊回弧线，逐字带上自己的角度。
ARC_WHITE_MIN = 195    # 白字的亮度下限
ARC_WHITE_SAT = 45     # 白字的彩度上限（白字压在彩色环上，本身没有彩度）
ARC_BAND_SAT = 60      # 字外圈是饱和色才算"白字压色块"，页面白底上的白点不算
ARC_BLOB_MAX = 60      # 单个字块外接框上限（更大的块是圆环 / 徽标 / 大标题）
ARC_CLUSTER = 1.6      # 聚簇半径 = 字高 × 它（弧排的字距能到一个字高以上）
ARC_WINDOW = 25        # 候选弧段两侧各多留多少度（字块常漏掉首尾一两个字）
ARC_TILT = 8           # 扫描角在弧段中点附近左右各试多少度
ARC_COVER = 60         # 检测框至少压住这么多白字像素才认
ARC_STRIP = 4          # 圆环展开后每度采样多少像素
ARC_RCONF = 0.85       # 补检行沿用检测置信度，低于它的不补


def _is_real_circle(gray, gx, gy, mag, edges, cx, cy, r):
    """核验霍夫候选圆是否真有连续圆弧边缘支撑，排除金字塔/折线图上多条直线凑出的幻觉圆。"""
    h, w = gray.shape[:2]
    ths = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    ct, st = np.cos(ths), np.sin(ths)
    hit = np.zeros(180, bool)
    for dr in (-2.0, -1.0, 0.0, 1.0, 2.0):
        xs = np.round(cx + (r + dr) * ct).astype(int)
        ys = np.round(cy + (r + dr) * st).astype(int)
        inb = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        idx = np.where(inb)[0]
        idx = idx[edges[ys[idx], xs[idx]]]
        if idx.size:
            m = np.maximum(mag[ys[idx], xs[idx]], 1e-6)
            align = np.abs(gx[ys[idx], xs[idx]] * ct[idx] + gy[ys[idx], xs[idx]] * st[idx]) / m
            hit[idx[align >= 0.94]] = True
    if float(hit.mean()) < 0.25:
        return False
    h2 = np.r_[hit, hit]
    for k in range(1, len(h2) - 1):
        if not h2[k] and h2[k - 1] and h2[k + 1]:
            h2[k] = True
    max_run = cur = 0
    for v in h2:
        cur = cur + 1 if v else 0
        if cur > max_run:
            max_run = cur
    return min(360.0, max_run * 2.0) >= 60.0


def _ring_centers(rgb):
    """霍夫找圆环圆心：弧形文字的排布半径要从圆心量。"""
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.medianBlur(gray, 5)
    max_r = max(260, int(0.55 * min(h, w)))
    try:
        cs = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=1, minDist=60,
                              param1=120, param2=70, minRadius=60, maxRadius=max_r)
    except cv2.error:
        return []
    if cs is None:
        return []
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    edges = cv2.Canny(blur, 50, 130) > 0
    return [(float(cx), float(cy), float(r)) for cx, cy, r in cs[0]
            if _is_real_circle(gray, gx, gy, mag, edges, float(cx), float(cy), float(r))]


def _white_blobs(rgb, covered):
    """"白字压彩环"的字块：小、实、四周是饱和色、且没被已有 OCR 框覆盖。"""
    ink = (rgb.min(axis=2) > ARC_WHITE_MIN) & ((rgb.max(axis=2) - rgb.min(axis=2)) < ARC_WHITE_SAT)
    sat = (rgb.max(axis=2) - rgb.min(axis=2)) > ARC_BAND_SAT
    n, lab, st, cen = cv2.connectedComponentsWithStats(ink.astype(np.uint8), 8)
    blobs = []
    for j in range(1, n):
        a = int(st[j, cv2.CC_STAT_AREA])
        bw, bh = int(st[j, cv2.CC_STAT_WIDTH]), int(st[j, cv2.CC_STAT_HEIGHT])
        if a < 25 or min(bw, bh) < 5 or max(bw, bh) > ARC_BLOB_MAX:
            continue
        m = (lab == j).astype(np.uint8)
        ring = (cv2.dilate(m, np.ones((11, 11), np.uint8)) > 0) & (m == 0)
        if not ring.any() or float(sat[ring].mean()) < 0.35:
            continue
        cx, cy = int(cen[j][0]), int(cen[j][1])
        if covered[cy, cx]:
            continue
        blobs.append(dict(label=j, cx=cx, cy=cy, area=a, w=bw, h=bh,
                          x0=int(st[j, cv2.CC_STAT_LEFT]), y0=int(st[j, cv2.CC_STAT_TOP])))
    return lab, blobs


def _arc_clusters(blobs, w, h):
    """把字距很近的字块并成一条候选弧段；至少三个字块才值得扫一次。"""
    if not blobs:
        return []
    size = float(np.median([max(b["w"], b["h"]) for b in blobs]))
    m = np.zeros((h, w), np.uint8)
    for b in blobs:
        m[b["cy"], b["cx"]] = 1
    rad = max(8, int(round(size * ARC_CLUSTER)))
    k = rad * 2 + 1
    m = cv2.dilate(m, np.ones((k, k), np.uint8))
    n, dlab, _st, _ = cv2.connectedComponentsWithStats(m, 8)
    out = []
    for j in range(1, n):
        inside = [b for b in blobs if dlab[b["cy"], b["cx"]] == j]
        if len(inside) >= 3:
            out.append(inside)
    return out


def _rings_of(cents, blobs, limit=3):
    """按径向像素偏差 p90 从小到大挑候选圆环（避免除以大半径把偏心大圆排在真圆前面）。"""
    cands = []
    for cx, cy, r in cents:
        rr = np.array([math.hypot(b["cx"] - cx, b["cy"] - cy) for b in blobs])
        med = float(np.median(rr))
        if not 0.45 * r < med < 1.05 * r:
            continue
        spread = float(np.median(np.abs(rr - med))) / max(med, 1.0)
        if spread > 0.09:
            continue
        p90 = float(np.percentile(np.abs(rr - med), 90))
        # 字在环外（med > r）加轻微惩罚，真外环的外径应当包住字心
        pen = p90 + (4.0 if med > r else 0.0)
        cands.append((pen, cx, cy, r, med))
    cands.sort(key=lambda t: t[0])
    return [c[1:] for c in cands[:limit]]


def _ring_of(cents, blobs):
    """挑"候选字块整圈贴着它"的最佳圆。"""
    rs = _rings_of(cents, blobs, limit=1)
    return rs[0] if rs else None


def _sweep_ocr(rgb, box, angles, eng, ver):
    """候选框内按给定角度把图转正再识别，返回映射回原图坐标的四边形。

    扫描角度不用满世界试：弧上第 i 个字要转正的角度由它相对圆心的角度决定
    （实测 扫描角 ≈ 圆心角 − 90°），取弧段中点算一次、左右各让 8° 就够覆盖
    这条弧的曲率。
    """
    x0, y0, x1, y1 = box
    crop = rgb[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    if ch < 12 or cw < 12:
        return []
    found = []
    for ang in angles:
        M = cv2.getRotationMatrix2D((cw / 2, ch / 2), ang, 1.0)
        cos, sin = abs(M[0, 0]), abs(M[0, 1])
        nw, nh = int(ch * sin + cw * cos), int(ch * cos + cw * sin)
        M[0, 2] += nw / 2 - cw / 2
        M[1, 2] += nh / 2 - ch / 2
        rot = cv2.warpAffine(crop, M, (nw, nh), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
        rot = cv2.resize(rot, None, fx=2, fy=2, interpolation=cv2.INTER_LANCZOS4)
        Minv = cv2.invertAffineTransform(M)
        for pts, txt, score in _infer(eng, ver, rot[:, :, ::-1].copy()):
            txt = str(txt).strip()
            if float(score) < ARC_RCONF or len(txt) < 2:
                continue
            p = np.array(pts, dtype=float).reshape(-1, 2) / 2.0
            p = (Minv[:, :2] @ p.T).T + Minv[:, 2] + [x0, y0]
            found.append((ang, txt, float(score), p))
    return found


def _best_detect(found, ink):
    """挑压住白字像素最多的一条检测；同样覆盖时取更长的文字。"""
    best = None
    for ang, txt, score, p in found:
        m = np.zeros(ink.shape, np.uint8)
        cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1)
        cov = int((ink & (m > 0)).sum())
        if cov < ARC_COVER:
            continue
        val = cov * (1.0 + 0.1 * len(txt))
        if best is None or val > best[0]:
            best = (val, ang, txt, score, p, cov)
    return best


def _strip_segments(rgb, cx, cy, r):
    """把整圈环带展开成横条，按列切出字块（弧排文字摊平后每字占一段）。"""
    ths = np.radians(np.arange(0.0, 360.0, 1.0 / ARC_STRIP))
    rs = np.linspace(r - 0.16 * r, r + 0.16 * r, max(9, int(0.32 * r)))
    mapx = (cx + np.cos(ths)[None, :] * rs[:, None]).astype(np.float32)
    mapy = (cy + np.sin(ths)[None, :] * rs[:, None]).astype(np.float32)
    strip = cv2.remap(rgb, mapx, mapy, cv2.INTER_CUBIC,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    ink = (strip.min(axis=2) > ARC_WHITE_MIN) & ((strip.max(axis=2) - strip.min(axis=2)) < ARC_WHITE_SAT)
    ink = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    col = ink.sum(axis=0)
    segs = []
    i = 0
    while i < len(col):
        if col[i]:
            j = i
            while j + 1 < len(col) and col[j + 1]:
                j += 1
            rows = np.where(ink[:, i:j + 1].any(axis=1))[0]
            # 高度接近整条带的是圆环描边 / 徽标，不是字
            if j - i + 1 >= 2 and len(rows) and rows.max() - rows.min() + 1 <= 0.75 * ink.shape[0]:
                segs.append((i / ARC_STRIP, (j + 1) / ARC_STRIP,
                             float(rows.max() - rows.min() + 1),
                             float(np.median(rs[rows]))))
            i = j + 1
        else:
            i += 1
    return segs


def _quad_theta(p, cx, cy):
    """四边形各角相对圆心的角度（度，0~360）。"""
    return [(math.degrees(math.atan2(q[1] - cy, q[0] - cx)) + 360.0) % 360.0 for q in p]


def _circ_dist(a, b):
    """圆上两角的最短夹角（度）。"""
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def _angle_range(angles):
    """一组角度在圆上的连续区间，返回 (起点, 跨度)；按最大空档切口。"""
    a = np.sort(np.array(angles) % 360.0)
    gaps = np.diff(np.r_[a, a[0] + 360.0])
    k = int(np.argmax(gaps))
    return float(a[(k + 1) % len(a)]), float(360.0 - gaps[k])


def _run_bounds(segs):
    """一组圆弧段的连续区间：在圆上跨 0° 的标签也能算对起止角。"""
    segs = sorted(segs, key=lambda s: s[0])
    n = len(segs)
    gap, k = max(((segs[(i + 1) % n][0] - segs[i][1]) % 360.0, i) for i in range(n))
    return segs[(k + 1) % n][0], 360.0 - gap


def _sector_box(cx, cy, a0, a1, r, w, h, pad=16):
    """环上某段角度 × 径向带的外接框：只框住这段弧，不带进环内的大段文字。"""
    pts = []
    for a in np.linspace(a0, a1, 32):
        for rr in (0.62 * r, 1.38 * r):
            pts.append((cx + rr * math.cos(math.radians(a)), cy + rr * math.sin(math.radians(a))))
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (max(0, int(min(xs)) - pad), max(0, int(min(ys)) - pad),
            min(w, int(max(xs)) + pad), min(h, int(max(ys)) + pad))


def _arc_char_weight(ch):
    if ord(ch) < 128 and not ch.isupper():
        return 0.55
    return 1.0


def _polar_arc_rows(rgb, ink, cx, cy, r, eng, ver):
    """把环带按极坐标展开成水平直条识别（解决大跨度圆弧在刚体旋转下仍然弯曲漏检的问题）。

    返回 (逐字行列表, (cx, cy, r_text, mid_deg, span, txt))，未命中返回 ([], None)。
    """
    scale = 2.0
    pad = 40
    max_deg = 405.0
    n_cols = max(64, int(round(2 * math.pi * r * (max_deg / 360.0) * scale)))
    half_h = max(18.0, 0.20 * r)
    n_rows = max(24, int(round(2 * half_h * scale)))
    ths = np.linspace(0.0, math.radians(max_deg), n_cols, dtype=np.float32)
    rs_cw = np.linspace(r + half_h, r - half_h, n_rows, dtype=np.float32)
    mapx = (cx + np.cos(ths)[None, :] * rs_cw[:, None]).astype(np.float32)
    mapy = (cy + np.sin(ths)[None, :] * rs_cw[:, None]).astype(np.float32)
    strip_cw = cv2.remap(rgb, mapx, mapy, cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    strip_ccw = cv2.flip(strip_cw, -1)
    ink_cw = cv2.remap(ink.astype(np.uint8), mapx, mapy, cv2.INTER_NEAREST) > 0

    best = None
    for st, forward, tops_in in ((strip_cw, True, False), (strip_ccw, False, True)):
        pad_st = cv2.copyMakeBorder(st, pad, pad, pad, pad,
                                    cv2.BORDER_CONSTANT, value=(255, 255, 255))
        for pts, txt, score in _infer(eng, ver, pad_st[:, :, ::-1].copy(), use_cls=False):
            txt = str(txt).strip()
            if float(score) < ARC_RCONF or len(txt) < 2:
                continue
            bx0, by0, bx1, by1 = _to_box(pts)
            u0, v0, u1, v1 = bx0 - pad, by0 - pad, bx1 - pad, by1 - pad
            if not forward:
                u0, u1 = n_cols - u1, n_cols - u0
                v0, v1 = n_rows - v1, n_rows - v0
            cu0, cv0 = max(0, u0), max(0, v0)
            cu1, cv1 = min(n_cols, u1), min(n_rows, v1)
            if cu1 <= cu0 or cv1 <= cv0:
                continue
            cov = float(ink_cw[cv0:cv1, cu0:cu1].sum()) / (scale * scale)
            if cov < ARC_COVER:
                continue
            val = cov * (1.0 + 0.1 * len(txt))
            if best is None or val > best[0]:
                best = (val, txt, float(score), cu0, cv0, cu1, cv1, forward, tops_in)
    if best is None:
        return [], None
    _val, txt, score, u0, v0, u1, v1, forward, tops_in = best
    wu0, wu1 = max(0, u0 - 6), min(n_cols, u1 + 6)
    wv0, wv1 = max(0, v0 - 4), min(n_rows, v1 + 4)
    sub = strip_cw[wv0:wv1, wu0:wu1]
    wink = (sub.min(axis=2) > ARC_WHITE_MIN) & ((sub.max(axis=2) - sub.min(axis=2)) < ARC_WHITE_SAT)
    ys_i, xs_i = np.where(wink)
    if len(xs_i) < 20:
        return [], None
    ru0, ru1 = wu0 + int(xs_i.min()), wu0 + int(xs_i.max()) + 1
    rv_med = wv0 + float(np.median(ys_i))
    rv_h = max(8.0, float(np.percentile(ys_i, 97) - np.percentile(ys_i, 3) + 1) / scale)
    r_text = float(r + half_h - (rv_med / max(1, n_rows - 1)) * (2 * half_h))
    ra0 = ru0 / max(1, n_cols - 1) * max_deg
    ra1 = ru1 / max(1, n_cols - 1) * max_deg
    span = ra1 - ra0
    if not 20.0 <= span <= 320.0:
        return [], None
    weights = [_arc_char_weight(ch) for ch in txt]
    tot_w = max(1e-6, sum(weights))
    acc = 0.0
    rows = []
    half = rv_h * 0.68
    for chh, wt in zip(txt, weights):
        frac = (acc + 0.5 * wt) / tot_w
        acc += wt
        phi = ra0 + frac * span if forward else ra1 - frac * span
        px = cx + r_text * math.cos(math.radians(phi))
        py = cy + r_text * math.sin(math.radians(phi))
        rot = phi + 90.0 if not tops_in else phi - 90.0
        rot = (rot + 180.0) % 360.0 - 180.0
        rows.append([int(round(px - half)), int(round(py - half)),
                     int(round(px + half)), int(round(py + half)),
                     chh, round(score, 3), round(rot, 1)])
    mid_deg = (ra0 + span / 2.0) % 360.0
    return rows, (cx, cy, r_text, mid_deg, span, txt)


def _arc_rows(rgb, lab, group, cents, eng, ver):
    """一条候选弧段：优先极坐标展开直条识别，兜底按角度刚体扫正识别。"""
    h, w = rgb.shape[:2]
    rings = _rings_of(cents, group, limit=3)
    if not rings:
        return [], None
    ink = np.isin(lab, [b["label"] for b in group])
    for cx, cy, _ring_r, r in rings:
        prows, meta = _polar_arc_rows(rgb, ink, cx, cy, r, eng, ver)
        if prows:
            return prows, meta
    # _ring_of 给的是 (圆心, 环半径, 字块半径)：展开和排布都要用"字块半径"，
    # 拿环半径当带中心会把字切成半圈（实测字被排到环外、字号也小了一号）
    cx, cy, _ring_r, r = rings[0]
    start, span = _angle_range([math.degrees(math.atan2(b["cy"] - cy, b["cx"] - cx)) for b in group])
    a0 = start - ARC_WINDOW
    a1 = start + span + ARC_WINDOW
    box = _sector_box(cx, cy, a0, a1, r, w, h)
    mid = (a0 + a1) / 2.0
    base = (mid % 180.0) - 90.0
    found = _sweep_ocr(rgb, box, (base - ARC_TILT, base, base + ARC_TILT), eng, ver)
    det = _best_detect(found, ink)
    if det is None:
        return [], None
    _val, _ang, txt, score, p = det[:5]
    # 检测框四角的角度可能跨 0°：用圆周均值 + 最远距离圈出这段弧
    th = np.radians(_quad_theta(p, cx, cy))
    mid_th = math.degrees(math.atan2(np.sin(th).mean(), np.cos(th).mean())) % 360.0
    ext = max(_circ_dist(t, mid_th) for t in np.degrees(th))
    segs = _strip_segments(rgb, cx, cy, r)
    inside = [s for s in segs if _circ_dist((s[0] + s[1]) / 2, mid_th) <= ext + 6]
    if len(inside) < 2:
        return [], None
    a0, span = _run_bounds(inside)
    a1 = a0 + span
    if not 20.0 <= span <= 300.0:
        return [], None
    # 字高按展开条里字的径向高度量；排布半径用字块自身的径向中心，
    # 比字块质心可靠（质心会被笔画疏密带偏几个像素）
    size = float(np.median([s[2] for s in inside]))
    r_text = float(np.median([s[3] for s in inside]))
    # 读字方向：检测框的 p0→p1 是文字的左→右；字头方向：p0→p3 是文字的下
    mid = math.radians((a0 + a1) / 2)
    tangent = np.array([-math.sin(mid), math.cos(mid)])
    forward = float((p[1] - p[0]) @ tangent) > 0
    tops_in = float((p[3] - p[0]) @ np.array([math.cos(mid), math.sin(mid)])) > 0
    step = span / len(txt)
    rows = []
    for i, chh in enumerate(txt):
        phi = a0 + (i + 0.5) * step if forward else a1 - (i + 0.5) * step
        px = cx + r_text * math.cos(math.radians(phi))
        py = cy + r_text * math.sin(math.radians(phi))
        rot = phi + 90.0 if not tops_in else phi - 90.0
        rot = (rot + 180.0) % 360.0 - 180.0
        # 字号按"字的墨迹高"反推：白字掩膜量到的墨迹高比可见字形小一圈，
        # 而 CJK 字形墨迹又只占 0.86 em，两级折算后框要比墨迹高大 30% 左右
        half = size * 0.66
        rows.append([int(round(px - half)), int(round(py - half)),
                     int(round(px + half)), int(round(py + half)),
                     chh, round(score, 3), round(rot, 1)])
    return rows, (cx, cy, r_text, (a0 + span / 2.0) % 360.0, span, txt)


def _retry_white_cluster(rgb, lab, group, out, added, eng, ver):
    """非圆环上的漏检白字簇（如 3D 金字塔斜面上的倾斜小号白字）：局部 3x 放大补检。"""
    h, w = rgb.shape[:2]
    bx0 = max(0, min(b["x0"] for b in group) - 16)
    by0 = max(0, min(b["y0"] for b in group) - 16)
    bx1 = min(w, max(b["x0"] + b["w"] for b in group) + 16)
    by1 = min(h, max(b["y0"] + b["h"] for b in group) + 16)
    if bx1 - bx0 < 12 or by1 - by0 < 10:
        return []
    ink = np.isin(lab[by0:by1, bx0:bx1], [b["label"] for b in group])
    crop = cv2.resize(rgb[by0:by1, bx0:bx1], None, fx=3, fy=3, interpolation=cv2.INTER_LANCZOS4)
    pad_c = cv2.copyMakeBorder(crop, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    got = []
    for pts, txt, score in _infer(eng, ver, pad_c[:, :, ::-1].copy()):
        txt = str(txt).strip()
        if float(score) < RETRY_CONF or len(txt) < 2:
            continue
        p = (np.array(pts, dtype=float).reshape(-1, 2) - 40.0) / 3.0
        poly = np.zeros(ink.shape, np.uint8)
        cv2.fillPoly(poly, [np.round(p).astype(np.int32)], 1)
        if int((ink & (poly > 0)).sum()) < 25:
            continue
        b = _to_box(p + [bx0, by0])
        if _overlaps(b, out + added + got, 0.5):
            continue
        got.append([b[0], b[1], b[2], b[3], txt, round(float(score), 3)])
    return got


def _retry_arc_text(pil, out, eng, ver, max_groups=4):
    """弧形文字与色块漏检白字的补检：圆环走极坐标/扫角展开，非圆环走局部放大补检。"""
    rgb = np.array(pil)
    h, w = rgb.shape[:2]
    covered = np.zeros((h, w), bool)
    for x0, y0, x1, y1, *_ in out:
        covered[max(0, y0 - 3):y1 + 3, max(0, x0 - 3):x1 + 3] = True
    lab, blobs = _white_blobs(rgb, covered)
    groups = _arc_clusters(blobs, w, h)
    if not groups:
        return []
    groups.sort(key=len, reverse=True)
    cents = _ring_centers(rgb)
    added = []
    for group in groups[:max_groups]:
        rows, meta = _arc_rows(rgb, lab, group, cents, eng, ver)
        if not rows:
            added.extend(_retry_white_cluster(rgb, lab, group, out, added, eng, ver))
            continue
        if meta is not None:
            acx, acy, ar, amid, aspan, atxt = meta
            atxt_clean = atxt.replace(" ", "")
            kept_out = []
            dropped_any = False
            for r0 in out:
                rtxt = str(r0[4]).replace(" ", "")
                rcx, rcy = (r0[0] + r0[2]) / 2.0, (r0[1] + r0[3]) / 2.0
                rr = math.hypot(rcx - acx, rcy - acy)
                rth = (math.degrees(math.atan2(rcy - acy, rcx - acx)) + 360.0) % 360.0
                if (len(r0) <= 6 and rtxt and len(rtxt) < len(atxt_clean)
                        and rtxt in atxt_clean and abs(rr - ar) <= 0.22 * max(ar, 1.0)
                        and _circ_dist(rth, amid) <= aspan / 2.0 + 10.0):
                    dropped_any = True
                    continue
                kept_out.append(r0)
            if dropped_any:
                out[:] = kept_out
                covered[:] = False
                for x0, y0, x1, y1, *_ in out:
                    covered[max(0, y0 - 3):y1 + 3, max(0, x0 - 3):x1 + 3] = True
        for row in rows:
            if meta is not None:
                ch_s = str(row[4]).strip()
                if any(ch_s and ch_s in str(r0[4])
                       for r0 in out + added if _overlaps(row[:4], [r0[:4]], 0.35)):
                    continue
            else:
                cx_r = (row[0] + row[2]) / 2
                cy_r = (row[1] + row[3]) / 2
                if covered[int(min(h - 1, max(0, cy_r))), int(min(w - 1, max(0, cx_r)))]:
                    continue
                if _overlaps(row[:4], out + added, 0.6):
                    continue
            added.append(row)
    return added


def run_ocr(image_path):
    eng, ver = _engine()
    pil = Image.open(image_path).convert("RGB")
    items = _infer(eng, ver, np.array(pil)[:, :, ::-1].copy())
    out = [[*_to_box(pts), txt, round(float(score), 3)] for pts, txt, score in items]
    out += _retry_small_text(pil, out, eng, ver)
    out += _retry_arc_text(pil, out, eng, ver)
    out.sort(key=lambda o: (round((o[1] + o[3]) / 2 / 12), o[0]))
    return out


def _belongs_to(cached, image_path, slack=2):
    """缓存的 OCR 是否属于这张图：所有文字框都必须落在图片范围内。

    只按文件名缓存会出错——两张都叫 page1.png 的图会互相串用 OCR 结果，
    症状是 PPT 里出现另一张图的文字。用坐标越界来判定最直接。
    """
    try:
        with Image.open(image_path) as im:
            w, h = im.size
    except Exception:
        return False
    if not isinstance(cached, list) or not cached:
        return False
    for item in cached:
        try:
            x0, y0, x1, y1 = item[0], item[1], item[2], item[3]
        except (TypeError, IndexError):
            return False
        if x0 < -slack or y0 < -slack or x1 > w + slack or y1 > h + slack:
            return False
    return True


@lru_cache(maxsize=1)
def _rule_signature():
    """识别规则身份：本模块源码 + 引擎/依赖版本。

    规则代码一改，签名就变，旧内容哈希缓存自动失效，不会串用旧结果。
    """
    parts = [f"schema={OCR_CACHE_VERSION}"]
    for pkg in ("rapidocr-onnxruntime", "rapidocr", "onnxruntime"):
        try:
            parts.append(f"{pkg}={importlib.metadata.version(pkg)}")
        except importlib.metadata.PackageNotFoundError:
            parts.append(f"{pkg}=none")
    try:
        with open(__file__, "rb") as f:
            parts.append("src=" + hashlib.sha256(f.read()).hexdigest())
    except OSError:
        parts.append("src=?")
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def cache_key(image_path):
    """内容哈希缓存键：图片内容 + 识别规则签名（32 位十六进制）。"""
    h = hashlib.sha256()
    h.update(_rule_signature().encode("ascii"))
    with open(image_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:32]


def load_or_run(image_path, ocr_path=None, force=False, cache_dir=None):
    """读 OCR 结果；没有就跑一次并写缓存。

    cache_dir 给了（或环境变量 PNG2PPT_OCR_CACHE）就用内容哈希缓存：
    键含图片内容与识别规则签名，跨任务复用且规则更新自动失效。
    否则退回老行为：图片旁的 <图片>.ocr.json（按 mtime 判断过期）。
    """
    cache_dir = cache_dir if cache_dir is not None else os.environ.get("PNG2PPT_OCR_CACHE")
    hashed = bool(cache_dir)
    if hashed:
        os.makedirs(cache_dir, exist_ok=True)
        path = os.path.join(cache_dir, cache_key(image_path) + ".json")
    else:
        path = ocr_path or os.path.splitext(image_path)[0] + ".ocr.json"

    if os.path.exists(path) and not force:
        try:
            with open(path, encoding="utf-8") as f:
                cached = json.load(f)
        except (OSError, ValueError):
            cached = None
        if hashed:
            # 键里已包含图片内容，不存在同名图串用；空结果（无文字）也算有效缓存
            if isinstance(cached, list):
                try:
                    # 只对上一次任务留下的缓存打日志，避免同一进程内重复读时刷屏
                    if os.path.getmtime(path) < _PROC_START:
                        print(f"OCR 缓存命中：{os.path.basename(path)}")
                except OSError:
                    pass
                return cached, path
        elif cached is not None:
            stale = False
            try:
                stale = os.path.getmtime(image_path) > os.path.getmtime(path) + 1
            except OSError:
                stale = True
            if not stale and _belongs_to(cached, image_path):
                return cached, path
            if not stale:
                print(f"提示：{path} 的文字坐标超出当前图片范围（疑似同名图的旧缓存），重新识别")

    data = run_ocr(image_path)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=0)
    os.replace(tmp, path)  # 原子替换：并发写同一张图也不会读到半个文件
    return data, path


def annotate(image_path, ocr, out_path):
    """画出每个 OCR 框和序号、文字，方便写规格文件。"""
    im = Image.open(image_path).convert("RGB")
    d = ImageDraw.Draw(im)
    fp = find_cjk_font_file()
    font = ImageFont.truetype(fp, 13) if fp else ImageFont.load_default()
    for i, row in enumerate(ocr):
        x0, y0, x1, y1, txt = row[:5]
        d.rectangle([x0, y0, x1, y1], outline=(255, 0, 80), width=1)
        d.text((x0, max(0, y0 - 15)), f"{i}:{txt}", fill=(255, 0, 80), font=font)
    im.save(out_path)
    return out_path


def grid(image_path, out_path, step=50):
    """叠加坐标网格（每 step 像素一条线，每 2 条标坐标），方便读出形状/插画的位置。"""
    im = Image.open(image_path).convert("RGB")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    w, h = im.size
    font = ImageFont.load_default()
    for x in range(0, w, step):
        major = x % (step * 2) == 0
        d.line([(x, 0), (x, h)], fill=(255, 0, 0, 110 if major else 50))
        if major:
            d.text((x + 2, 2), str(x), fill=(255, 0, 0, 255), font=font)
    for y in range(0, h, step):
        major = y % (step * 2) == 0
        d.line([(0, y), (w, y)], fill=(0, 0, 255, 110 if major else 50))
        if major:
            d.text((2, y + 2), str(y), fill=(0, 0, 255, 255), font=font)
    Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB").save(out_path)
    return out_path
