"""图像处理：读图、取色、抹字（inpaint）、抠图（颜色键 / 背景板差分）。"""
import cv2
import numpy as np
from PIL import Image


def load(path):
    """读成 RGB。带 alpha 的图按白底合成：透明区域就是页面底色，
    直接 `convert("RGB")` 会把它读成黑色——分割时它会被当成可编辑的黑色块，
    抹字补洞也会把页面底色填成黑色。"""
    im = Image.open(path)
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    return np.array(im.convert("RGB")).astype(np.float32)


def hexcolor(rgb):
    return "%02X%02X%02X" % tuple(int(np.clip(v, 0, 255)) for v in rgb)


def sample(src, x, y, r=3):
    """取 (x, y) 周围 (2r+1)² 像素的中位色，返回 'RRGGBB'。"""
    h, w = src.shape[:2]
    x, y = int(round(x)), int(round(y))
    p = src[max(0, y - r):min(h, y + r + 1), max(0, x - r):min(w, x + r + 1)].reshape(-1, 3)
    return hexcolor(np.median(p, axis=0))


def darker(h, f=0.95):
    return "%02X%02X%02X" % tuple(int(int(h[i:i + 2], 16) * f) for i in (0, 2, 4))


def _border_bg(c):
    border = np.concatenate([c[0], c[-1], c[:, 0], c[:, -1]])
    return np.median(border, axis=0)


def text_color(src, box):
    """文字颜色 = 文字框内与背景差异最大的那部分像素的中位色。"""
    x0, y0, x1, y1 = map(int, box)
    c = src[y0:y1, x0:x1]
    if c.size == 0:
        return "1E293B"
    reg = c.reshape(-1, 3)
    d = np.sqrt(((reg - _border_bg(c)) ** 2).sum(-1))
    sel = reg[d >= d.max() * 0.75]
    return hexcolor(np.median(sel, axis=0))


# 框外一圈背景的"平面拟合残差"标准差不超过它，就认为背景是纯色/极缓渐变
_FLAT_STD = 3.0


def _ring_std(img, box, pad=6):
    """框外一圈（宽 pad）背景像素的平坦度：拟合线性渐变后的残差标准差（取最大通道）。

    只算原始标准差会把"纯色但带一点竖向渐变"的卡片判成不平坦——渐变本身是低频的，
    抹字后并不影响观感；真正导致马赛克的是高频纹理。所以先减掉平面（a·x + b·y + c）
    再量残差。无参考像素时返回 None。
    """
    h, w = img.shape[:2]
    x0, y0, x1, y1 = (int(max(0, box[0])), int(max(0, box[1])),
                      int(min(w, box[2])), int(min(h, box[3])))
    bx0, by0, bx1, by1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
    ring = np.ones((by1 - by0, bx1 - bx0), bool)
    ring[y0 - by0:y1 - by0, x0 - bx0:x1 - bx0] = False
    ys, xs = np.nonzero(ring)
    if ys.size < 8:
        return None
    ref = img[by0:by1, bx0:bx1][ring].reshape(-1, 3).astype(np.float32)
    A = np.stack([xs, ys, np.ones_like(xs)], 1).astype(np.float32)
    coef, *_ = np.linalg.lstsq(A, ref, rcond=None)
    res = ref - A @ coef
    return float(res.std(axis=0).max())


def _fill_flat(img, mask, boxes, pad=6):
    """纯色/近纯色背景的抹字：用周围像素多尺度外推，而不是生成式补全。

    Telea 会"猜"纹理，在纯色背景上留下轻微马赛克；纯色区域只需要把周围
    同一个颜色摊平，外推出来的背景板天然平滑、颜色纯净。返回 (图像, 剩余蒙版)。
    """
    from .alpha import fill_from_known

    h, w = img.shape[:2]
    out = img.copy()
    rest = mask.copy()
    for box in boxes:
        x0, y0, x1, y1 = (int(max(0, box[0])), int(max(0, box[1])),
                          int(min(w, box[2])), int(min(h, box[3])))
        m = mask[y0:y1, x0:x1] > 0
        if not m.any():
            continue
        bx0, by0, bx1, by1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
        win = img[by0:by1, bx0:bx1].astype(np.float32)
        known = ~(mask[by0:by1, bx0:bx1] > 0)
        if not known.any():
            continue
        plate = fill_from_known(win, known)
        sub = out[y0:y1, x0:x1]
        sub[m] = np.clip(plate[y0 - by0:y1 - by0, x0 - bx0:x1 - bx0][m], 0, 255).astype(np.uint8)
        rest[y0:y1, x0:x1][m] = 0
    return out, rest


def inpaint(src, regions, threshold=26):
    """抹掉文字并用周围像素补齐。

    regions: [(mode, x0, y0, x1, y1)] 或 ('circle', cx, cy, r)
      mode='diff'  只抹与框边缘背景色差异 > threshold 的像素（默认，适合文字）
      mode='dark' / 'light'  只抹比中位亮度暗/亮的像素
      mode='all'   整框抹掉

    背景是纯色（框外一圈颜色几乎不变）时先走 `_fill_flat` 外推填色，得到纯净底色；
    只有背景确实有图案的区域才交给 OpenCV Telea。
    """
    img = np.clip(src, 0, 255).astype(np.uint8).copy()
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    flat = []
    lum = img.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    for it in regions:
        mode = it[0]
        if mode == "circle":
            _, cx, cy, r = it
            cv2.circle(mask, (int(cx), int(cy)), int(r), 255, -1)
            continue
        x0, y0, x1, y1 = (int(max(0, it[1])), int(max(0, it[2])), int(min(w, it[3])), int(min(h, it[4])))
        if x1 <= x0 or y1 <= y0:
            continue
        std = _ring_std(img, (x0, y0, x1, y1))
        is_flat = std is not None and std <= _FLAT_STD
        if is_flat:
            flat.append((x0, y0, x1, y1))
        reg = lum[y0:y1, x0:x1]
        med = np.median(reg)
        if mode == "diff":
            c = img[y0:y1, x0:x1].astype(np.float32)
            # 纯色底的信噪比很高，阈值可以收紧一些，把文字抗锯齿的浅灰边一起去掉
            thr = min(threshold, max(8.0, 4.0 * std)) if is_flat else threshold
            m = np.sqrt(((c - _border_bg(c)) ** 2).sum(-1)) > thr
        elif mode == "dark":
            m = reg < med - 22
        elif mode == "light":
            m = reg > med + 22
        else:
            m = np.ones_like(reg, bool)
        mask[y0:y1, x0:x1][m] = 255
    if not mask.any():
        return src.copy()
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=2)
    if flat:
        img, mask = _fill_flat(img, mask, flat)
        if not mask.any():
            return img.astype(np.float32)
    out = cv2.inpaint(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), mask, 6, cv2.INPAINT_TELEA)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB).astype(np.float32)


def extract(src, x0, y0, x1, y1, circle=False, lo=None, hi=None, feather=0, bg=None, scale=3,
            transparent=True, matting="plate", pad=None, fade=0):
    """裁出区域并把背景变透明。

    matting（详见 alpha.py）：
      plate  逐像素背景板差分 —— 默认。渐变背景、柔和阴影、半透明发光都能处理
      luma   亮度键 —— 深色细笔画（手写、线稿），差分会把笔画边缘糊成灰晕
      color  单色键 —— 背景确实是纯色时用，也是兜底
      solid  全不透明、只裁边 —— 浅色圆底图标、胶囊按钮等"整体要留着"的小元素，
             配 circle=True 即"切一块圆形的、边外透明的图"
    transparent=False 时原位贴回、保留全部像素（100% 原样，但不可换背景）。

    lo/hi 为差分阈值；None 时按模式取默认（plate: 2.5/14，color: 4/24）。
    pad 为向外多取的背景参考像素；None 时按元素短边 8%（6~24）。
    circle 裁成圆形，feather 对四边羽化，scale 为放大倍数（提高清晰度）。
    fade 为框内四边淡出宽度（像素），只和不透明贴回一起用：把硬切的直边化开。
    """
    x0, y0, x1, y1 = map(int, (x0, y0, x1, y1))
    if not transparent:
        if not fade:
            c = src[max(0, y0):y1, max(0, x0):x1].copy()
            im = Image.fromarray(np.clip(c, 0, 255).astype(np.uint8), "RGB")
            return _upscale(im, scale)
        from .alpha import cut_out

        rgba = cut_out(src, [x0, y0, x1, y1], mode="photo", fade=fade)
        return _upscale(Image.fromarray(rgba, "RGBA"), scale)

    from .alpha import cut_out

    rgba = cut_out(src, [x0, y0, x1, y1],
                   mode=matting if matting in ("plate", "luma", "color", "solid") else "plate",
                   pad=pad, lo=lo, hi=hi, bg=bg, feather=feather, circle=circle)
    return _upscale(Image.fromarray(rgba, "RGBA"), scale)


def _upscale(im, scale):
    if scale == 1:
        return im
    from .matting import upscale_image
    return upscale_image(im, scale)
