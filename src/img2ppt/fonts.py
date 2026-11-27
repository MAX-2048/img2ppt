"""查找用于"量字宽"的中文字体（只用来推算字号，不影响 PPT 里设置的字体）。"""
import os
from functools import lru_cache

from PIL import ImageFont

# (常规体, 粗体)；每项是 (路径, ttc 索引)
CANDIDATES = [
    (("C:/Windows/Fonts/msyh.ttc", 0), ("C:/Windows/Fonts/msyhbd.ttc", 0)),
    (("/Applications/Microsoft PowerPoint.app/Contents/Resources/DFonts/msyh.ttc", 0),
     ("/Applications/Microsoft PowerPoint.app/Contents/Resources/DFonts/msyhbd.ttc", 0)),
    (("/Library/Fonts/msyh.ttc", 0), ("/Library/Fonts/msyhbd.ttc", 0)),
    (("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 0),
     ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 0)),
    (("/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc", 0),
     ("/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc", 0)),
    (("/System/Library/Fonts/PingFang.ttc", 0), ("/System/Library/Fonts/PingFang.ttc", 6)),
    (("/System/Library/Fonts/Hiragino Sans GB.ttc", 0), ("/System/Library/Fonts/Hiragino Sans GB.ttc", 1)),
    (("/System/Library/Fonts/STHeiti Light.ttc", 0), ("/System/Library/Fonts/STHeiti Medium.ttc", 0)),
]


def _load(path, index):
    try:
        return ImageFont.truetype(path, 100, index=index)
    except Exception:
        return None


@lru_cache(maxsize=1)
def measure_fonts():
    """返回 (常规体, 粗体)，找不到时返回 (None, None)，退化为按字符估算。

    可用环境变量 PNG2PPT_FONT_REGULAR / PNG2PPT_FONT_BOLD 指定字体文件。
    """
    env_r, env_b = os.environ.get("PNG2PPT_FONT_REGULAR"), os.environ.get("PNG2PPT_FONT_BOLD")
    if env_r:
        r = _load(env_r, 0)
        b = _load(env_b, 0) if env_b else None
        if r:
            return r, b or r
    for (rp, ri), (bp, bi) in CANDIDATES:
        if os.path.exists(rp):
            r = _load(rp, ri)
            if r is None:
                continue
            b = _load(bp, bi) if os.path.exists(bp) else None
            return r, b or r
    return None, None


def find_cjk_font_file():
    """给测试/标注图用的中文字体文件路径。"""
    for (rp, _), _b in CANDIDATES:
        if os.path.exists(rp):
            return rp
    return None
