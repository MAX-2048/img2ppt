"""根据 OCR 文字框推算字号、行距、字间距。"""
from .fonts import measure_fonts

PUNCT_TAIL = "，。、：；）)"
H_RATIO = 1.25  # 文字框高度 ≈ 1.25 × 字号（用于字距拉开的标题）


def normalize_lines(text):
    """把 YAML 里的 text 统一成 [[(文字, 选项), ...], ...]。

    text 可以是：字符串（单行）；列表（每个元素一行）。
    每一行可以是字符串，或 run 列表：[{t: "文字", color: "...", bold: true}, ...]。
    """
    if text is None:
        return None
    if isinstance(text, str):
        text = [text]
    # 单行富文本的简写：[{t: ...}, {t: ...}] → 一行 run 列表
    if isinstance(text, list) and text and all(isinstance(x, dict) for x in text):
        text = [text]
    out = []
    for line in text:
        if isinstance(line, str):
            out.append([(line, {})])
        elif isinstance(line, dict):
            out.append([_run(line)])
        else:
            out.append([(r, {}) if isinstance(r, str) else _run(r) for r in line])
    return out


def _run(d):
    d = dict(d)
    t = d.pop("t", None)
    if t is None:
        t = d.pop("text", "")
    if "color" in d:
        d["color"] = str(d["color"]).lstrip("#").upper()
    return (str(t), d)


def _len_em(t, bold):
    reg, bf = measure_fonts()
    f = bf if bold else reg
    if f is None:
        return sum(1.0 if ord(ch) > 0x2E80 else 0.55 for ch in t)
    return f.getlength(t) / 100


def measure(runs, bold=False):
    """一行文字的宽度（单位：em）。行尾全角标点只算一小部分（OCR 框通常不包含其空白）。"""
    tot = sum(_len_em(t, o.get("bold", bold)) for t, o in runs)
    last_t, last_o = runs[-1]
    last = last_t[-1:]
    if last and last in PUNCT_TAIL:
        tot -= _len_em(last, last_o.get("bold", bold)) - 0.4
    return max(tot, 0.3)


def char_count(runs):
    return sum(len(t) for t, _ in runs)


def estimate_em(box, runs, bold, spaced):
    """字号（原图像素）。普通文字按宽度反推；字距拉开的文字按高度推。"""
    w, h = box[2] - box[0], box[3] - box[1]
    if spaced:
        return h / H_RATIO
    return (w - 2) / measure(runs, bold)


def letter_spacing(box, runs, bold, em):
    """字距拉开时，每个字之间额外的间距（原图像素）。"""
    natural = measure(runs, bold) * em
    n = char_count(runs)
    return max(0.0, (box[2] - box[0] - natural) / max(1, n - 1))
