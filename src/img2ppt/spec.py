"""规格文件（YAML）→ 幻灯片。

一个规格文件描述一页：原图、要重建的形状/插画（elements）、要重建的文字（texts）。
所有坐标都是原图像素。详见 docs/说明文档.md。
"""
import os
import re
import warnings

import numpy as np
import yaml
from PIL import Image

from .canvas import (DEFAULT_FONT, SLIDE_16_9, SLIDE_WIDTH_EMU, Canvas, new_presentation)
from .imaging import darker, extract, inpaint, load, sample, text_color
from .ocr import load_or_run
from .textfit import char_count, estimate_em, letter_spacing, normalize_lines

ELEMENT_TYPES = ("card", "rect", "oval", "line", "curve", "image", "icon", "png", "shape")
SHAPE_KINDS = ("pill", "oval", "polygon", "path")
PATH_ARITY = {"M": 2, "L": 2, "C": 6, "Q": 4, "Z": 0}
HEX = re.compile(r"^[0-9A-Fa-f]{6}$")


class SpecError(ValueError):
    pass


def load_spec(path):
    with open(path, encoding="utf-8") as f:
        d = yaml.safe_load(f) or {}
    d["_dir"] = os.path.dirname(os.path.abspath(path))
    d["_path"] = path
    return d


def expand_specs(paths):
    """展开 deck 文件（含 slides: [...] 的 YAML）为逐页规格。"""
    out = []
    for p in paths:
        d = load_spec(p)
        if "slides" in d:
            out += expand_specs([os.path.join(d["_dir"], s) for s in d["slides"]])
        else:
            out.append(d)
    return out


def _is_box(v):
    return isinstance(v, (list, tuple)) and len(v) == 4 and all(isinstance(x, (int, float)) for x in v)


def _is_point(v):
    return isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v)


def _box_inner(box, outer, frac=0.9):
    """box 的面积有多少落在 outer 里（碎片往往比卡边多出几像素）。"""
    ox = max(0.0, min(box[2], outer[2]) - max(box[0], outer[0]))
    oy = max(0.0, min(box[3], outer[3]) - max(box[1], outer[1]))
    return ox * oy >= frac * max(1.0, (box[2] - box[0]) * (box[3] - box[1]))


def _union(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _shape_cmds(el):
    """解析 path 形状的命令表，返回 [(cmd, *coords)]。

    YAML 里两种写法都收：`commands: [[M, 10, 20], [C, ...], [Z]]`
    或 `path: [[M, ...]]`（简写）。
    """
    raw = el.get("commands")
    if raw is None:
        raw = el.get("path")
    if not isinstance(raw, (list, tuple)) or len(raw) < 2:
        raise SpecError(f"path 形状至少需要两条命令（先 M）：{el}")
    out = []
    for c in raw:
        if not isinstance(c, (list, tuple)) or not c:
            raise SpecError(f"path 命令格式不对：{c!r}（应为 [命令, 坐标...]）")
        t = str(c[0]).upper()
        if t not in PATH_ARITY:
            raise SpecError(f"未知的路径命令 {t!r}（可选 {'/'.join(PATH_ARITY)}）：{el}")
        n = PATH_ARITY[t]
        if len(c) - 1 != n:
            raise SpecError(f"{t} 需要 {n} 个坐标，实际 {len(c) - 1} 个：{c}")
        out.append((t, *[float(v) for v in c[1:]]))
    if out[0][0] != "M":
        raise SpecError(f"path 必须以 M 开头：{el}")
    return out


def _write_back_icon(el, v, i, cx, cy, rr):
    """把 icon 的拟合结果写回元素：评估与下一轮修正必须和画面用同一套坐标。

    模型给的 r 常常只覆盖字形的一小块，构建时会放大到 ~1.5~2 倍；不写回的话，
    评估仍按旧坐标裁图比对，会把画对的图标报成"区域像素不同"，模型下一轮也会
    对着一个不存在的位置改。v 是 icon 原值；多圆心时只改第 i 个。
    """
    if isinstance(v, str):  # 用 match 引用的圆心，保留语义不覆盖
        return
    el["r"] = round(float(rr), 1)
    pt = [int(round(cx)), int(round(cy))]
    if _is_point(v):
        el["icon"] = pt
    else:  # 多圆心：只替换当前这个，其余原样接回去
        others = [list(c) if _is_point(c) else c for c in v]
        others[i] = pt
        el["icon"] = others


def _warn_blank(where, label, box, im):
    """裁出来全透明 = 坐标多半框到了空白处，静默塞一张空图比报错更难查。"""
    if im.mode != "RGBA":
        return
    a = np.asarray(im)[:, :, 3]
    if a.size and float((a > 8).mean()) < 0.01:
        warnings.warn(f"{where}: {label} 裁出来几乎全透明（{tuple(int(v) for v in box)}），"
                      "坐标可能框到了空白处")


class Page:
    def __init__(self, spec):
        self.spec = spec
        self.where = spec.get("_path", "<spec>")
        if "image" not in spec:
            raise SpecError(f"{self.where}: 缺少 image")
        self.image_path = os.path.abspath(os.path.join(spec["_dir"], spec["image"]))
        self.src = load(self.image_path)
        self.h, self.w = self.src.shape[:2]
        self._clean = None
        self._clean_regions = None
        self._ocr = None

    @property
    def clean(self):
        """按需抹字：base: none 且元素都不引用抹字底图时，直接跳过整页 inpaint。"""
        if self._clean is None:
            if self._clean_regions:
                self._clean = inpaint(
                    self.src, self._clean_regions,
                    float(self.spec.get("erase_threshold", 26)),
                )
            else:
                self._clean = self.src
        return self._clean

    @clean.setter
    def clean(self, val):
        self._clean = val

    # ---------- OCR 文字定位 ----------
    @property
    def ocr(self):
        if self._ocr is None:
            p = self.spec.get("ocr")
            p = os.path.abspath(os.path.join(self.spec["_dir"], p)) if p else None
            if p and not os.path.isfile(p):
                # 路径失效（相对路径算错、目录、被清理）时别拿它当 OCR 文件：
                # load_or_run 会往里写，指着目录就是 IsADirectoryError。退回自动识别。
                warnings.warn(f"{self.where}: OCR 文件不存在，将重新识别：{p}")
                p = None
            self._ocr, _ = load_or_run(self.image_path, p)
        return self._ocr

    def find(self, key):
        """key：'文字'（包含匹配）、'=文字'（完全一致）、后缀 '#n' 取第 n 个（从 0 开始）、或 [x0,y0,x1,y1]。

        比较时忽略空格。返回 [x0, y0, x1, y1, 文字或 None]。
        """
        if _is_box(key):
            return list(key) + [None]
        if not isinstance(key, str):
            raise SpecError(f"{self.where}: 无法识别的 match：{key!r}")
        nth = 0
        m = re.match(r"^(.*)#(\d+)$", key)
        if m:
            key, nth = m.group(1), int(m.group(2))
        k = key.replace(" ", "")
        if k.startswith("="):
            hits = [o for o in self.ocr if o[4].replace(" ", "") == k[1:]]
        else:
            hits = [o for o in self.ocr if k in o[4].replace(" ", "")]
        if len(hits) <= nth:
            raise SpecError(f"{self.where}: OCR 结果中找不到第 {nth} 个“{key}”（共找到 {len(hits)} 个）。"
                            "可运行 png2ppt ocr 查看识别结果，或直接写坐标 [x0,y0,x1,y1]。")
        return list(hits[nth][:5])

    def boxes(self, match):
        if isinstance(match, str) or _is_box(match):
            return [self.find(match)]
        if isinstance(match, (list, tuple)) and match:
            return [self.find(m) for m in match]
        raise SpecError(f"{self.where}: match 不能为空")

    def center_of(self, v):
        if _is_point(v):
            return float(v[0]), float(v[1])
        b = self.find(v)
        return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2

    # ---------- 颜色 ----------
    def color(self, v, default=None):
        """'RRGGBB' / '#RRGGBB'；'@x,y' 取抹字后图像的颜色；'@@x,y' 取原图颜色；后缀 '*0.95' 表示加深。"""
        if v is None:
            return default
        if isinstance(v, int):  # YAML 把未加引号的 374151 解析成整数
            v = f"{v:06d}"
        v = str(v).strip()
        if v.lower() in ("none", "null", ""):
            return None
        factor = None
        if "*" in v:
            v, f = v.rsplit("*", 1)
            factor = float(f)
        try:
            if v.startswith("@@"):
                x, y = map(float, v[2:].split(","))
                c = sample(self.src, x, y)
            elif v.startswith("@"):
                x, y = map(float, v[1:].split(","))
                c = sample(self.clean, x, y)
            else:
                c = v.lstrip("#").upper()
                if not HEX.match(c):
                    raise ValueError
        except ValueError:
            raise SpecError(f"{self.where}: 无法识别的颜色 {v!r}（请用 'RRGGBB'、'@x,y' 或 '@@x,y'，并加引号）")
        return darker(c, factor) if factor else c

    def grad(self, el, auto_points):
        g = el.get("grad")
        if g is None:
            return None
        if g == "auto":
            (ax, ay), (bx, by) = auto_points
            return [(0.0, sample(self.clean, ax, ay)), (1.0, sample(self.clean, bx, by))]
        if all(isinstance(s, (list, tuple)) for s in g):
            return [(float(p), self.color(c)) for p, c in g]
        n = len(g)
        return [(i / max(1, n - 1), self.color(c)) for i, c in enumerate(g)]

    def background(self):
        """页背景：颜色，或 {grad: [起色, 止色], angle: 顺时针角度}。"""
        bg = self.spec.get("background", "@@5,5")
        if isinstance(bg, dict):
            stops = [self.color(c) for c in bg.get("grad") or []]
            return {"grad": stops, "angle": float(bg.get("angle", 45))} if len(stops) >= 2 else None
        return self.color(bg)

    # ---------- 形状与插画 ----------
    def draw_element(self, cv, el):
        kinds = [k for k in ELEMENT_TYPES if k in el]
        if len(kinds) != 1:
            raise SpecError(f"{self.where}: 每个元素只能有一种类型 {ELEMENT_TYPES}，实际：{list(el)}")
        kind = kinds[0]
        getattr(self, "_el_" + kind)(cv, el, el[kind])

    def _fill_kw(self, el, auto_points):
        fill = self.color(el.get("fill"))
        grad = self.grad(el, auto_points)
        border = el.get("border")
        if border == "auto":
            base = fill or (grad[0][1] if grad else "FFFFFF")
            border = darker(base, float(el.get("border_darken", 0.955)))
        else:
            border = self.color(border)
        return dict(fill=fill, grad=grad, line=border, line_width=float(el.get("border_width", 0.75)),
                    angle=float(el.get("angle", 90)), alpha=el.get("alpha"),
                    rotation=el.get("rotation"), name=el.get("name"), dash=bool(el.get("dash")))

    def _rect_points(self, el, b):
        x0, y0, x1, y1 = b
        a = float(el.get("angle", 90)) % 180
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if a == 0:
            return (x0 + 10, cy), (x1 - 10, cy)
        if a == 90:
            return (cx, y0 + 8), (cx, y1 - 8)
        return (x0 + 8, y0 + 8), (x1 - 8, y1 - 8)

    def _el_card(self, cv, el, b):
        cv.rect(*b, radius=float(el.get("radius", 12)), **self._fill_kw(el, self._rect_points(el, b)))

    def _el_rect(self, cv, el, b):
        cv.rect(*b, radius=el.get("radius"), **self._fill_kw(el, self._rect_points(el, b)))

    def _el_oval(self, cv, el, v):
        # oval 和 icon 一样可以一次给多个圆心（规格校验、坐标吸附都支持），
        # 漏掉这里会在构建时报"无法识别的 match"
        centers = [v] if (_is_point(v) or isinstance(v, str)) else v
        r = float(el["r"])
        base = el.get("name")
        for i, c in enumerate(centers):
            cx, cy = self.center_of(c)
            kw = self._fill_kw(el, ((cx - r * .5, cy - r * .5), (cx + r * .5, cy + r * .5)))
            if base and len(centers) > 1:
                kw["name"] = f"{base}#{i + 1}"
            cv.oval(cx, cy, r, **kw)

    def _el_line(self, cv, el, b):
        cv.line(*b, color=self.color(el.get("color"), "DCE8F6"), width=float(el.get("width", 0.75)),
                name=el.get("name"))

    def _el_curve(self, cv, el, v):
        if isinstance(v, dict):
            (x0, y0), (x1, y1) = v["from"], v["to"]
            bend = float(v.get("bend", 0))
            # 二次贝塞尔的控制点：要让弧高在 t=0.5 处偏离直线 bend，
            # 控制点相对中点下移 bend/2（与原来 bend*t*(1-t) 的采样一致）
            via = ((x0 + x1) / 2, (y0 + y1) / 2 - bend / 2)
            pts = [(x0, y0), (x1, y1)]
        else:
            pts = [tuple(p) for p in v]
            via = None
        cv.curve(pts, color=self.color(el.get("color"), "2D7BF0"), width=float(el.get("width", 2)),
                 name=el.get("name"), via=via)

    def _source(self, el):
        return self.src if el.get("source") == "original" else self.clean

    @staticmethod
    def _opt_float(el, key):
        """取可选数值参数：没写返回 None，交给底层按模式取默认。"""
        v = el.get(key)
        return None if v is None else float(v)

    @staticmethod
    def _opt_int(el, key):
        v = el.get(key)
        return None if v is None else int(v)

    def _el_image(self, cv, el, b):
        x0, y0, x1, y1 = b
        # 模型给的框可能压出画布，裁到可见范围再抠图；整块在外就跳过，别让整页构建失败
        x0, y0 = max(0.0, float(x0)), max(0.0, float(y0))
        x1, y1 = min(float(self.w), float(x1)), min(float(self.h), float(y1))
        if x1 - x0 < 2 or y1 - y0 < 2:
            warnings.warn(f"{self.where}: {el.get('name') or 'image'} 的裁切框在画布外，已跳过")
            return
        im = extract(self._source(el), x0, y0, x1, y1, circle=bool(el.get("circle", False)),
                     lo=self._opt_float(el, "lo"), hi=self._opt_float(el, "hi"),
                     feather=float(el.get("feather", 0)), pad=self._opt_int(el, "pad"),
                     scale=int(el.get("scale", 3)), transparent=el.get("transparent", True),
                     fade=float(el.get("fade", 0)),
                     matting=el.get("matting", self.spec.get("matting", "plate")))
        _warn_blank(self.where, el.get("name") or "image", (x0, y0, x1, y1), im)
        cv.picture(im, x0, y0, x1 - x0, y1 - y0, name=el.get("name"))

    def _el_png(self, cv, el, v):
        """贴一张外部 PNG（clean plate / 独立背景层），按 box 缩放；fade 羽化四边。"""
        path = v if isinstance(v, str) else (v or {}).get("file")
        if not path:
            raise SpecError(f"{self.where}: png 元素缺少文件路径")
        full = path if os.path.isabs(path) else os.path.join(self.spec["_dir"], path)
        if not os.path.exists(full):
            warnings.warn(f"{self.where}: png 文件不存在，已跳过：{full}")
            return
        box = el.get("box") or [0, 0, self.w, self.h]
        x0, y0, x1, y1 = [float(t) for t in box]
        tw, th = max(1, int(round(x1 - x0))), max(1, int(round(y1 - y0)))
        png_bytes = None
        with Image.open(full) as im:
            raw_png = im.format == "PNG" and im.mode == "RGBA"
            im = im.convert("RGBA")
            resized = False
            # 比例一致就保留原分辨率：分割出的素材是按放大倍数（默认 2x）存的，
            # 缩到框大小会把清晰度白白丢掉（PPT 本来就会按框缩放显示）。
            # 只有比例不符时才重采样，且用预乘 alpha，避免透明边缘发白。
            if im.size != (tw, th):
                ratio_x, ratio_y = im.width / max(1, tw), im.height / max(1, th)
                if abs(ratio_x - ratio_y) > 0.01 * max(ratio_x, ratio_y):
                    from .matting import _resize_rgba

                    im = _resize_rgba(im, (tw, th))
                    resized = True
            fade = float(el.get("fade", 0) or 0)
            if fade > 0:
                a = np.asarray(im.getchannel("A"), dtype=np.float32)
                hh, ww = a.shape
                yy, xx = np.mgrid[0:hh, 0:ww]
                edge = np.minimum.reduce([xx, yy, ww - 1 - xx, hh - 1 - yy]).astype(np.float32)
                a = a * np.clip(edge / max(1.0, fade), 0, 1)
                im.putalpha(Image.fromarray(a.astype(np.uint8)))
            elif raw_png and not resized and im.getchannel("A").getextrema()[0] < 255:
                with open(full, "rb") as f:
                    png_bytes = f.read()
            cv.picture(im, x0, y0, x1 - x0, y1 - y0, name=el.get("name"), png_bytes=png_bytes)

    def _el_shape(self, cv, el, kind):
        """原生形状元素：pill（胶囊）/ oval（圆）/ polygon（闭合多边形）/ path（贝塞尔路径）。

        分割出的纯色色块走这条路：边缘是矢量的，不会像位图那样在 PPT 里被再次采样
        出阶梯；而且能改色、改圆角，比一张图更好编辑。path 给环形、扇形、弧形箭头
        这类"圆形边界"用——三次贝塞尔比折线少一个量级的节点，放大也没有棱角。
        """
        b = el.get("box")
        if not _is_box(b):
            raise SpecError(f"{self.where}: shape 元素缺少 box：{el}")
        x0, y0, x1, y1 = [float(t) for t in b]
        kw = self._fill_kw(el, self._rect_points(el, b))
        if kind == "pill":
            # 圆角取半高：这才是"胶囊"，按固定像素半径画会在变高时变成圆角矩形
            sp = cv.rect(x0, y0, x1, y1, radius=(y1 - y0) / 2, **kw)
        elif kind == "oval":
            sp = cv.oval_box(x0, y0, x1, y1, **kw)
        elif kind == "polygon":
            pts = el.get("points") or []
            if len(pts) < 3:
                raise SpecError(f"{self.where}: polygon 至少需要 3 个点：{el}")
            sp = cv.polygon([(float(p[0]), float(p[1])) for p in pts],
                            fill=kw["fill"], line=kw["line"], line_width=kw["line_width"],
                            name=kw["name"])
        elif kind == "path":
            # 路径点已是原图绝对坐标，不再叠一层 rotation
            sp = cv.path([x0, y0, x1, y1], _shape_cmds(el),
                         **{k: v for k, v in kw.items() if k != "rotation"})
        else:
            raise SpecError(f"{self.where}: 未知的 shape 类型 {kind!r}（可选 {'/'.join(SHAPE_KINDS)}）")
        sh = el.get("shadow")
        if sh:
            o = sh if isinstance(sh, dict) else {}
            color = self.color(o.get("color")) or kw["fill"] or "000000"
            cv.shadow(sp, color, alpha=float(o.get("alpha", 35)), blur=float(o.get("blur", 12)),
                      dist=float(o.get("dist", 4)), angle=float(o.get("angle", 90)))
        return sp

    def _el_icon(self, cv, el, v):
        centers = [v] if (_is_point(v) or isinstance(v, str)) else v
        r = float(el["r"])
        base = el.get("name")
        src = self._source(el)
        # 图标框拟合属于"决策侧"能力，只在服务端编的完整版里存在；
        # 客户端拿到的是烘焙好的场景，不会有 icon 元素。惰性导入避免硬依赖。
        try:
            from .geometry import (fit_icon_box, icon_chip_radius, icon_is_circle,
                                   refit_icon_center)
        except ImportError:
            raise SpecError(f"{self.where}: 场景含 icon 元素，但当前渲染器不支持——"
                            "请升级到最新版客户端（服务端产出的烘焙场景不含 icon）")

        for i, c in enumerate(centers):
            cx, cy = self.center_of(c)
            # 只给了中心+半径时框常常偏小，会把字形切掉；按墨迹把框扩到装下整个图标。
            # 必须在抹字后的图上量：拿原图量会把旁边的文字当成"图标墨迹"，框一胀就把
            # 邻居一起抠进来（后续任何抠图算法都救不回来）。
            cx, cy, rr = fit_icon_box(src, cx, cy, r)
            cx, cy, rr = refit_icon_center(src, cx, cy, rr)   # 中心偏太多时按最近的字形重定位
            # 圆底图标：把半径扩到浅色圆底的外沿。只框字形贴回会丢掉圆底、看着发虚。
            rr = max(rr, icon_chip_radius(src, cx, cy, rr))
            # 把拟合结果写回规格：评估、局部裁图、下一轮模型修正都要和画面用同一套坐标，
            # 否则画对了的图标会按旧坐标被报成"区域像素与原图不同"。
            _write_back_icon(el, v, i, cx, cy, rr)
            h, w = src.shape[:2]
            x0, y0 = max(0.0, cx - rr), max(0.0, cy - rr)
            x1, y1 = min(float(w), cx + rr), min(float(h), cy + rr)
            name = f"{base}#{i + 1}" if base and len(centers) > 1 else base
            if x1 - x0 < 2 or y1 - y0 < 2:
                warnings.warn(f"{self.where}: {name or 'icon'} 的裁切框在画布外（{cx:.0f},{cy:.0f} r={rr:.0f}），已跳过")
                continue
            # 默认裁圆；模型写 circle:false 时再看一眼几何——框里确实有一条与框基本重合的
            # 正圆外沿（圆底板、圆形徽标），圆裁才是对的，不能因为模型判断失误切掉四角。
            circle = bool(el.get("circle", True))
            if not circle and icon_is_circle(src, cx, cy, rr):
                circle = True
            im = extract(self.src, x0, y0, x1, y1, circle=circle,
                         lo=self._opt_float(el, "lo"), hi=self._opt_float(el, "hi"),
                         scale=int(el.get("scale", 3)), pad=self._opt_int(el, "pad"),
                         matting=el.get("matting") or ("solid" if circle else "color"))
            # 批量时逐个编号，否则 PPT 的选择窗格里全是同名对象，删改时对不上号
            _warn_blank(self.where, name or "icon", (x0, y0, x1, y1), im)
            cv.picture(im, x0, y0, x1 - x0, y1 - y0, name=name)

    # ---------- 文字 ----------
    def prepare_text(self, t):
        match = t.get("match", t.get("box"))
        if match is None:
            raise SpecError(f"{self.where}: 文字项缺少 match：{t}")
        boxes = self.boxes(match)
        lines = normalize_lines(t.get("text"))
        if lines is None:
            if any(b[4] is None for b in boxes):
                raise SpecError(f"{self.where}: 用坐标定位的文字必须写 text：{t}")
            lines = [[(b[4], {})] for b in boxes]
        return dict(t, _boxes=[b[:4] for b in boxes], _lines=lines)

    def draw_text(self, cv, t):
        boxes, lines = t["_boxes"], t["_lines"]
        bold, align, spaced = bool(t.get("bold", False)), t.get("align", "l"), bool(t.get("spaced", False))
        if t.get("vert"):
            return self._draw_vertical_text(cv, t, boxes, lines, bold)
        em = max(estimate_em(b, l, bold, spaced) for b, l in zip(boxes, lines))
        if len(lines) == 1 and char_count(lines[0]) == 1:
            # 单字框的宽度常带左右空白（相邻字被 OCR 漏掉时尤其宽），按宽度反推
            # 的字号会偏大一大截；单字的字号按框高封顶。
            em = min(em, float(boxes[0][3] - boxes[0][1]))
        em *= float(t.get("scale", 1.0))
        pt = float(t["pt"]) if t.get("pt") else em * cv.pt_per_px
        spc = None
        if t.get("spacing") is not None:
            spc = float(t["spacing"])
        elif spaced:
            spc = letter_spacing(boxes[0], lines[0], bold, em) * cv.pt_per_px
        color = self.color(t.get("color")) or text_color(self.src, boxes[0])
        cy = [(b[1] + b[3]) / 2 for b in boxes]
        pitch = t.get("pitch")
        if pitch is None and len(cy) > 1:
            pitch = (cy[-1] - cy[0]) / (len(cy) - 1)
        if pitch is not None and pitch <= 0:
            warnings.warn(f"{self.where}: “{lines[0][0][0]}”的多行框不是从上到下排列，已改用默认行距")
            pitch = None
        b0 = boxes[0]
        if t.get("at"):
            x, y = t["at"]
        elif align == "c":
            x, y = (b0[0] + b0[2]) / 2, cy[0]
        elif align == "r":
            x, y = b0[2], cy[0]
        else:
            x, y = b0[0], cy[0]
        w = float(t["width"]) if t.get("width") else max(b[2] - b[0] for b in boxes) * 1.25 + 30
        return cv.text(x, y, lines, pt=pt, color=color, bold=bold, align=align, pitch=pitch, w=w,
                       font=t.get("font"), spc=spc, rotation=t.get("rotation"), name=t.get("name"),
                       anchor="c" if t.get("rotation") else "top")

    def _draw_vertical_text(self, cv, t, boxes, lines, bold):
        """竖排文字：OCR 框是细长条，长边就是这一行的文字总长。

        字号按"长边长度 ÷ 字数"估（每个汉字占 1em），文本框取 1.25em 宽、
        measure × em 长，整体落在 OCR 框中心，再用原生的 vert="eaVert" 竖排。
        """
        b0 = boxes[0]
        n = max(1, char_count(lines[0]))
        em = ((b0[3] - b0[1]) - 2) / n * float(t.get("scale", 1.0))
        pt = float(t["pt"]) if t.get("pt") else em * cv.pt_per_px
        if t.get("at"):
            cx, cy = t["at"]
        else:
            cx, cy = (b0[0] + b0[2]) / 2, (b0[1] + b0[3]) / 2
        color = self.color(t.get("color")) or text_color(self.src, b0)
        w = float(t["width"]) if t.get("width") else em * 1.25
        h = sum(char_count(l) for l in lines) * em * 1.05
        return cv.text(cx, cy, lines, pt=pt, color=color, bold=bold, align=t.get("align", "c"),
                       w=w, h=h, font=t.get("font"), name=t.get("name"), anchor="c", vert=True)

    # ---------- 整页 ----------
    def prepare(self):
        """构建前的归一化：合并插画带、丢掉被整块贴回覆盖的重复元素、算抹字区域。

        单独成一步是为了让服务端能"烘焙"场景：先归一化，再把 image 元素切成
        png 素材，瘦客户端就只需要会贴图，不需要任何检测或抠图代码。
        同一实例重复调用是幂等的。
        """
        if getattr(self, "_prepared", False):
            return self._texts
        spec = self.spec
        if not spec.get("baked"):
            # 归一化是"决策侧"的能力，只有服务端有 geometry；客户端拿到的是烘焙好的
            # 场景（baked: true），走不到这里。惰性导入让同一个 spec.py 两边都能用。
            from .geometry import drop_covered_by_blocks, merge_figure_bands
            # 卡片版式的兜底：插画带被拆成多个碎片时整块贴回——拆碎后再也拼不回去
            for msg in merge_figure_bands(spec, self.src, self.ocr):
                print(f"    {msg}")
            for msg in drop_covered_by_blocks(spec):
                print(f"    {msg}")
        texts = [self.prepare_text(t) for t in spec.get("texts") or []]
        regions = [("diff", b[0] - 3, b[1] - 3, b[2] + 3, b[3] + 3)
                   for t in texts if t.get("inpaint", True) for b in t["_boxes"]]
        for e in spec.get("erase") or []:
            if _is_box(e):
                regions.append(("diff",) + tuple(e))
            elif isinstance(e, dict) and "circle" in e:
                regions.append(("circle",) + tuple(e["circle"]))
            else:
                regions.append((e.get("mode", "diff"),) + tuple(e["box"]))
        self._clean = None
        self._clean_regions = regions or None
        self._texts = texts
        self._prepared = True
        return texts

    def bake_images(self, out_dir, prefix="", scale=None):
        """把 image 元素裁成 png 素材并改写成 png 元素，返回转换个数。

        image 元素（整块贴回的插画带）要等到绘制时才能从抹字后的 clean 图裁，
        而客户端既拿不到 clean 图、也不该有抠图代码。所以在服务端一次裁好，
        场景里只留"贴哪张图、贴在哪个框"。
        """
        els = self.spec.get("elements") or []
        if not els:
            return 0
        os.makedirs(out_dir, exist_ok=True)
        n = 0
        for i, el in enumerate(els):
            if not isinstance(el, dict) or "image" not in el:
                continue
            b = el["image"]
            if not _is_box(b):
                continue
            # 与 _el_image 同一套裁切规则：框可能压出画布，裁到可见范围
            x0, y0 = max(0.0, float(b[0])), max(0.0, float(b[1]))
            x1, y1 = min(float(self.w), float(b[2])), min(float(self.h), float(b[3]))
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            im = extract(self._source(el), x0, y0, x1, y1,
                         circle=bool(el.get("circle", False)),
                         lo=self._opt_float(el, "lo"), hi=self._opt_float(el, "hi"),
                         feather=float(el.get("feather", 0)),
                         pad=self._opt_int(el, "pad"),
                         scale=int(scale or el.get("scale", 3)),
                         transparent=el.get("transparent", True),
                         fade=float(el.get("fade", 0)),
                         matting=el.get("matting", self.spec.get("matting", "plate")))
            name = f"baked_{n:02d}.png"
            im.save(os.path.join(out_dir, name))
            els[i] = {"png": prefix + name, "box": [x0, y0, x1, y1],
                      "name": el.get("name") or f"图 {n + 1}"}
            n += 1
        return n

    def build(self, prs, fit=None):
        """fit：(缩放倍数, 横向偏移, 纵向偏移)，多页统一画布时由 build_deck 传入。"""
        spec = self.spec
        texts = self.prepare()
        scale, ox, oy = fit or (None, 0.0, 0.0)
        cv = Canvas(prs, self.w, bg=self.background(), font=spec.get("font", DEFAULT_FONT),
                    scale=scale, ox=ox, oy=oy)
        base = spec.get("base", "none")
        if base in ("clean", "original"):
            im = self.clean if base == "clean" else self.src
            cv.picture(Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)), 0, 0, self.w, self.h, name="底图")
        cards, shapes, drawn_texts = [], [], []
        for el in spec.get("elements") or []:
            n0 = len(cv.slide.shapes)
            self.draw_element(cv, el)
            new = list(cv.slide.shapes)[n0:]
            shapes += new
            if new and el.get("group") and _is_box(el.get("card")):
                cards.append({"box": [float(v) for v in el["card"]], "head": new[0]})
        for t in texts:
            drawn_texts.append((t, self.draw_text(cv, t)))
        self._group_cards(cv, cards, shapes, drawn_texts)
        return cv.slide

    def _group_cards(self, cv, cards, shapes, texts):
        """把卡内碎片与文字并进卡片组，卡身才能带着内容整体移动。

        组要放回卡片原来的图层位置：卡身是不透明的，若把组放到最上层，
        压在卡顶的标签（插画带里的不透明像素）就会被卡身盖住。
        """
        if not cards:
            return
        tree = cv.slide.shapes._spTree

        def px(box):
            return [(box[0] - cv.ox) / cv.k, (box[1] - cv.oy) / cv.k,
                    (box[2] - cv.ox) / cv.k, (box[3] - cv.oy) / cv.k]

        def sbox(s):
            return (s.left, s.top, s.left + s.width, s.top + s.height)

        claimed = set()
        # 从后画的卡往前认领：同一段文字落在两张重叠卡片里时，必须归后画的那张，
        # 否则它会被并进前面的组，随组回到前面的图层位置，再被后画的卡身盖住。
        for c in reversed(cards):
            head, box = c["head"], c["box"]
            members = [head]
            for s in shapes:
                if s is head or s._element in claimed:
                    continue
                if _box_inner(px(sbox(s)), box):
                    members.append(s)
            for t, s in texts:
                if s is None or s._element in claimed:
                    continue
                if _box_inner(_union(t["_boxes"]), box):
                    members.append(s)
            if len(members) == 1:
                continue  # 卡里没有内容，不必成组
            claimed.update(s._element for s in members)
            member_els = {s._element for s in members}
            sib = head._element.getnext()
            while sib is not None and sib in member_els:
                sib = sib.getnext()
            grp = cv.slide.shapes.add_group_shape(members)
            if sib is not None:
                tree.remove(grp._element)
                sib.addprevious(grp._element)


def _layout(pages):
    """多页幻灯片的画布尺寸与每页落位：(宽EMU, 高EMU), [(缩放, 横向偏移, 纵向偏移)], 说明。

    比例一致（差 <1%）时沿用原图比例，画布取缩放后最高的一页，保证每页都完整；
    比例不一致时统一 16:9，每页等比缩放后居中，空出的边显示该页背景色。
    """
    ratios = [p.h / p.w for p in pages]
    if len(pages) > 1 and any(abs(r - ratios[0]) > 0.01 for r in ratios):
        w, h = SLIDE_16_9
        fits = []
        for p in pages:
            k = min(w / p.w, h / p.h)
            fits.append((k, (w - p.w * k) / 2, (h - p.h * k) / 2))
        return (w, h), fits, "16:9（各页等比缩放居中）"
    w = SLIDE_WIDTH_EMU
    h = max(int(round(w * r)) for r in ratios)
    return (w, h), [(w / p.w, 0.0, 0.0) for p in pages], "沿用原图比例（取最高的一页）"


def build_deck(spec_paths, out_path, overrides=None, return_specs=False):
    """把若干规格文件（或 deck 文件）生成一个 PPTX。返回 (输出路径, 每页原图路径列表)。

    overrides 用于临时覆盖页级字段（如 matting）。
    return_specs=True 时额外返回构建后的规格（icon 的圆心/半径已按字形拟合写回），
    便于调用方继续评估，避免"画面已纠偏、评估还按旧坐标比对"。
    """
    specs = expand_specs(spec_paths)
    if not specs:
        raise SpecError("没有可用的规格文件")
    if overrides:
        for s in specs:
            s.update({k: v for k, v in overrides.items() if v is not None})
    pages = [Page(s) for s in specs]
    (sw, sh), fits, how = _layout(pages)
    if len(pages) > 1:
        print(f"    多图画布：{how}")
    prs = new_presentation(sw, sh)
    for pg, fit in zip(pages, fits):
        pg.build(prs, fit)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    prs.save(out_path)
    images = [pg.image_path for pg in pages]
    return (out_path, images, specs) if return_specs else (out_path, images)
