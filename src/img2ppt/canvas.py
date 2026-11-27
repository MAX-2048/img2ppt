"""PPT 绘图层：所有坐标都用"原图像素"，内部统一换算成 EMU。"""
import io

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

SLIDE_WIDTH_EMU = 12192000  # 13.333 英寸，与 PowerPoint 16:9 默认宽度一致
SLIDE_16_9 = (SLIDE_WIDTH_EMU, 6858000)  # 标准 16:9 画布
EMU_PER_PT = 12700
A_NS = 'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"'
DEFAULT_FONT = "黑体"
ALIGN = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}


def new_presentation(width_emu, height_emu):
    """按给定画布尺寸（EMU）新建演示文稿；多页时由 spec 统一决定，保证各页一致。"""
    p = Presentation()
    p.slide_width = Emu(int(round(width_emu)))
    p.slide_height = Emu(int(round(height_emu)))
    return p


def _strip_style(sp):
    st = sp._element.find(qn("p:style"))
    if st is not None:
        sp._element.remove(st)


def _rgb(h):
    return RGBColor.from_string(h.lstrip("#").upper())


class Canvas:
    """一页幻灯片 + 原图像素到 EMU 的比例尺。"""

    def __init__(self, prs, img_w, bg=None, font=DEFAULT_FONT, scale=None, ox=0.0, oy=0.0):
        self.slide = prs.slides.add_slide(prs.slide_layouts[6])
        self.k = scale if scale else prs.slide_width / img_w  # EMU / 原图像素
        self.ox, self.oy = float(ox), float(oy)  # 页内留白偏移（EMU），16:9 居中用
        self.font = font
        if isinstance(bg, dict) and bg.get("grad"):
            # 渐变背景：整页背景常常是"白 → 浅蓝"的柔和渐变，单色填出来会和原图差十几个灰阶，
            # 贴回的原图切片（装饰块/插画）就会在交界处显出一个方块
            stops = bg["grad"]
            fill = self.slide.background.fill
            fill.gradient()
            gs = fill.gradient_stops
            gs[0].position, gs[0].color.rgb = 0.0, _rgb(stops[0])
            gs[-1].position, gs[-1].color.rgb = 1.0, _rgb(stops[-1])
            # python-pptx 的角度是"逆时针"，本项目一律用"顺时针"（与形状渐变一致）
            fill.gradient_angle = (360.0 - float(bg.get("angle", 45))) % 360.0
        elif bg:
            self.slide.background.fill.solid()
            self.slide.background.fill.fore_color.rgb = _rgb(bg)

    # ---- 单位 ----
    def Ex(self, v):
        return Emu(int(round(self.ox + v * self.k)))

    def Ey(self, v):
        return Emu(int(round(self.oy + v * self.k)))

    def E(self, v):
        """长度（不含偏移）。"""
        return Emu(int(round(v * self.k)))

    @property
    def pt_per_px(self):
        return self.k / EMU_PER_PT

    # ---- 形状 ----
    def _grad(self, sp, stops, angle):
        spPr = sp._element.spPr
        for tag in ("a:solidFill", "a:gradFill", "a:noFill"):
            for e in spPr.findall(qn(tag)):
                spPr.remove(e)
        gs = "".join(f'<a:gs pos="{int(p * 100000)}"><a:srgbClr val="{c.lstrip("#")}"/></a:gs>' for p, c in stops)
        el = parse_xml(f'<a:gradFill {A_NS} rotWithShape="1"><a:gsLst>{gs}</a:gsLst>'
                       f'<a:lin ang="{int(angle * 60000)}" scaled="0"/></a:gradFill>')
        geom = spPr.find(qn("a:prstGeom"))
        if geom is None:
            geom = spPr.find(qn("a:custGeom"))
        geom.addnext(el)

    def shadow(self, sp, color, alpha=35.0, blur=12.0, dist=4.0, angle=90.0):
        """给形状加一层外阴影（颜色 = 形状自身的 soften 版本）。

        实心色块（胶囊、按钮）在原图里几乎都带一圈同色柔和投影：不补的话形状边缘
        会和背景硬碰，叠在浅色页面上像被"剪纸"贴上去。alpha 用百分比（35 = 35%）。
        """
        spPr = sp._element.spPr
        for old in spPr.findall(qn("a:effectLst")):
            spPr.remove(old)
        spPr.append(parse_xml(
            f'<a:effectLst {A_NS}>'
            f'<a:outerShdw blurRad="{int(round(blur * self.k))}" dist="{int(round(dist * self.k))}" '
            f'dir="{int(round(angle * 60000))}" rotWithShape="0">'
            f'<a:srgbClr val="{color.lstrip("#").upper()}">'
            f'<a:alpha val="{int(round(alpha * 1000))}"/></a:srgbClr></a:outerShdw></a:effectLst>'))
        return sp

    def _paint(self, sp, fill=None, line=None, line_width=0.75, grad=None, angle=90, alpha=None,
               dash=None):
        """统一上色：渐变 > 纯色（可带 alpha）> 无填充；描边同理。"""
        if grad:
            self._grad(sp, grad, angle)
        elif fill:
            sp.fill.solid()
            sp.fill.fore_color.rgb = _rgb(fill)
            if alpha is not None:
                clr = sp._element.spPr.find(qn("a:solidFill"))[0]
                clr.append(parse_xml(f'<a:alpha {A_NS} val="{int(float(alpha) * 100000)}"/>'))
        else:
            sp.fill.background()
        if line:
            sp.line.color.rgb = _rgb(line)
            sp.line.width = Pt(line_width)
            if dash:
                # sysDash（3:1）比预置 dash（4:3）更接近截图里的短虚线段：
                # 同样的线宽下空隙只有一半宽，不会画成"长划线 + 大空档"
                sp.line.dash_style = MSO_LINE_DASH_STYLE.SQUARE_DOT
        else:
            sp.line.fill.background()

    def polygon(self, pts, fill=None, line=None, line_width=0.75, name=None):
        """闭合多边形（箭头、不规则色块的矢量版本）。pts 是原图像素坐标。"""
        ff = self.slide.shapes.build_freeform(self.Ex(pts[0][0]), self.Ey(pts[0][1]), scale=1.0)
        ff.add_line_segments([(self.Ex(x), self.Ey(y)) for x, y in pts[1:]], close=True)
        sp = ff.convert_to_shape()
        sp.shadow.inherit = False
        _strip_style(sp)
        if name:
            sp.name = name
        self._paint(sp, fill=fill, line=line, line_width=line_width)
        return sp

    def _custgeom(self, box, cmds):
        """按路径命令生成 custGeom（三次贝塞尔只能这样写，python-pptx 的 freeform 只到直线）。

        cmds: [("M", x, y), ("L", x, y), ("C", c1x, c1y, c2x, c2y, x, y),
               ("Q", cx, cy, x, y), ("Z",)]，坐标都是原图像素。
        """
        x0, y0, x1, y1 = [float(v) for v in box]
        W = max(1, int(round((x1 - x0) * self.k)))
        H = max(1, int(round((y1 - y0) * self.k)))

        def pt(x, y):
            return (f'<a:pt x="{int(round((x - x0) * self.k))}" '
                    f'y="{int(round((y - y0) * self.k))}"/>')

        body, last = [], None
        for c in cmds:
            t = str(c[0]).upper()
            if t == "M":
                body.append(f'<a:moveTo>{pt(c[1], c[2])}</a:moveTo>')
                last = (c[1], c[2])
            elif t == "L":
                body.append(f'<a:lnTo>{pt(c[1], c[2])}</a:lnTo>')
                last = (c[1], c[2])
            elif t == "C":
                body.append(f'<a:cubicBezTo>{pt(c[1], c[2])}{pt(c[3], c[4])}'
                            f'{pt(c[5], c[6])}</a:cubicBezTo>')
                last = (c[5], c[6])
            elif t == "Q":
                # 二次贝塞尔拆成三次：控制点按 2/3 折算
                px, py = last if last else (c[1], c[2])
                c1 = (px + 2.0 / 3 * (c[1] - px), py + 2.0 / 3 * (c[2] - py))
                c2 = (c[3] + 2.0 / 3 * (c[1] - c[3]), c[4] + 2.0 / 3 * (c[2] - c[4]))
                body.append(f'<a:cubicBezTo>{pt(*c1)}{pt(*c2)}{pt(c[3], c[4])}</a:cubicBezTo>')
                last = (c[3], c[4])
            elif t == "Z":
                body.append('<a:close/>')
            else:
                raise ValueError(f"未知的路径命令 {c[0]!r}（可选 M / L / C / Q / Z）")
        return parse_xml(
            f'<a:custGeom {A_NS}><a:avLst/><a:gdLst/><a:ahLst/><a:cxnLst/>'
            f'<a:rect l="0" t="0" r="{W}" b="{H}"/><a:pathLst>'
            f'<a:path w="{W}" h="{H}">{"".join(body)}</a:path></a:pathLst></a:custGeom>')

    def path(self, box, cmds, fill=None, line=None, line_width=0.75, grad=None, angle=90,
             alpha=None, name=None, dash=None):
        """闭合/开放曲线路径：环、扇形、弧形箭头这类"圆形边界"色块的矢量版本。

        用三次贝塞尔描边界，节点数比折线少一个量级，缩放后也不会出现多边形棱角。
        """
        x0, y0, x1, y1 = [float(v) for v in box]
        sp = self.slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, self.Ex(x0), self.Ey(y0),
                                        self.E(max(1e-6, x1 - x0)), self.E(max(1e-6, y1 - y0)))
        sp.shadow.inherit = False
        _strip_style(sp)
        if name:
            sp.name = name
        spPr = sp._element.spPr
        prst = spPr.find(qn("a:prstGeom"))
        cust = self._custgeom(box, cmds)
        if prst is not None:
            prst.addnext(cust)
            spPr.remove(prst)
        else:
            spPr.append(cust)
        self._paint(sp, fill=fill, line=line, line_width=line_width, grad=grad,
                    angle=angle, alpha=alpha, dash=dash)
        return sp

    def shape(self, kind, x, y, w, h, fill=None, line=None, line_width=0.75, radius=None,
              grad=None, angle=90, alpha=None, rotation=None, name=None, dash=None):
        sp = self.slide.shapes.add_shape(kind, self.Ex(x), self.Ey(y), self.E(w), self.E(h))
        sp.shadow.inherit = False
        _strip_style(sp)
        if name:
            sp.name = name
        if radius is not None and kind == MSO_SHAPE.ROUNDED_RECTANGLE:
            sp.adjustments[0] = min(0.5, radius / max(1e-6, min(w, h)))
        if rotation:
            # 绕形状中心顺时针转（度）；x/y/w/h 仍是未旋转的轴对齐框
            sp.rotation = float(rotation) % 360
        self._paint(sp, fill=fill, line=line, line_width=line_width, grad=grad,
                    angle=angle, alpha=alpha, dash=dash)
        return sp

    def rect(self, x0, y0, x1, y1, radius=None, **kw):
        kind = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
        return self.shape(kind, x0, y0, x1 - x0, y1 - y0, radius=radius, **kw)

    def oval(self, cx, cy, r, **kw):
        return self.shape(MSO_SHAPE.OVAL, cx - r, cy - r, 2 * r, 2 * r, **kw)

    def oval_box(self, x0, y0, x1, y1, **kw):
        return self.shape(MSO_SHAPE.OVAL, x0, y0, x1 - x0, y1 - y0, **kw)

    def line(self, x0, y0, x1, y1, color="DCE8F6", width=0.75, name=None):
        c = self.slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, self.Ex(x0), self.Ey(y0),
                                            self.Ex(x1), self.Ey(y1))
        _strip_style(c)
        c.line.color.rgb = _rgb(color)
        c.line.width = Pt(width)
        if name:
            c.name = name
        return c

    def curve(self, pts, color="2D7BF0", width=2.0, name=None, via=None):
        """开放曲线：经过 pts 的三次贝塞尔（Catmull-Rom 转 Bézier）。

        以前是 16 段折线拼出来的弧，放大能看出棱；贝塞尔是 1 段一条曲线的真弧，
        在 PPT 里还能直接用"编辑顶点"调。via=(qx, qy) 时按二次贝塞尔只画一段
        （端点 + 一个控制点，正好对应规格里的 bend 曲线）。
        """
        pts = [(float(x), float(y)) for x, y in pts]
        if len(pts) < 2:
            return None
        if via is not None:
            cmds = [("M", pts[0][0], pts[0][1]),
                    ("Q", float(via[0]), float(via[1]), pts[-1][0], pts[-1][1])]
        elif len(pts) == 2:
            self.line(*pts[0], *pts[1], color=color, width=width, name=name)
            return None
        else:
            cmds = [("M", pts[0][0], pts[0][1])]
            n = len(pts)
            for i in range(n - 1):
                p0 = pts[i - 1] if i > 0 else pts[i]
                p1, p2 = pts[i], pts[i + 1]
                p3 = pts[i + 2] if i + 2 < n else p2
                c1 = (p1[0] + (p2[0] - p0[0]) / 6.0, p1[1] + (p2[1] - p0[1]) / 6.0)
                c2 = (p2[0] - (p3[0] - p1[0]) / 6.0, p2[1] - (p3[1] - p1[1]) / 6.0)
                cmds.append(("C", c1[0], c1[1], c2[0], c2[1], p2[0], p2[1]))
        xs = [p[0] for p in pts] + ([float(via[0])] if via is not None else [])
        ys = [p[1] for p in pts] + ([float(via[1])] if via is not None else [])
        pad = 2.0
        box = [min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad]
        sp = self.path(box, cmds, line=color, line_width=width, name=name)
        return sp

    def picture(self, im, x, y, w, h, name=None, png_bytes=None):
        if png_bytes is not None:
            b = io.BytesIO(png_bytes)
        else:
            # 不透明图用 JPEG，透明图用优化后的 PNG：同一张图体积能小一大半
            if im.mode == "P":
                im = im.convert("RGBA")
            b = io.BytesIO()
            has_alpha = im.mode in ("RGBA", "LA") and im.getchannel("A").getextrema()[0] < 255
            if has_alpha:
                im.save(b, "PNG", optimize=True, compress_level=9)
            else:
                im.convert("RGB").save(b, "JPEG", quality=90, optimize=True, progressive=True)
            b.seek(0)
        p = self.slide.shapes.add_picture(b, self.Ex(x), self.Ey(y), self.E(w), self.E(h))
        if name:
            p.name = name
        return p

    # ---- 文字 ----
    def _style_run(self, r, pt, color, bold, font, spc):
        f = r.font
        # OOXML 的 sz 最小是 1pt：估出来的字号可能不足 1pt（原图里极小的字/碎块）
        f.size = Pt(max(1.0, float(pt)))
        f.bold = bold
        f.color.rgb = _rgb(color)
        f.name = font
        rPr = r._r.get_or_add_rPr()
        rPr.append(rPr.makeelement(qn("a:ea"), {"typeface": font}))  # 中文字体
        if spc:
            rPr.set("spc", str(int(spc * 100)))

    def text(self, x, y, lines, pt=12, color="1E293B", bold=False, align="l", pitch=None,
             w=None, h=None, font=None, spc=None, rotation=None, name=None, anchor="top",
             vert=False):
        """x：左/中/右边缘（随 align）；y：第一行的垂直中心；pitch：行距（原图像素）。

        lines：每行是 [(文字, {bold/color/pt/font}), ...] 的 run 列表。
        vert：竖排文字，(x, y) 改作文本框中心，w 为行宽、h 为文字总长。
        """
        font = font or self.font
        fpx = pt / self.pt_per_px
        if not pitch or pitch <= 0:
            pitch = fpx * 1.3
        if w is None:
            n = max(sum(2 if ord(ch) > 0x2E80 else 1.1 for t, _ in l for ch in t) for l in lines)
            w = n * fpx * 0.52 + 16
        if vert:
            # 竖排：OCR 框是细长条，文本框也按"行宽 × 文字总长"落在框中心
            h = h or pitch * len(lines)
            tb = self.slide.shapes.add_textbox(self.Ex(x - w / 2), self.Ey(y - h / 2),
                                               self.E(w), self.E(h))
        else:
            left = {"l": x, "c": x - w / 2, "r": x - w}[align]
            tb = self.slide.shapes.add_textbox(self.Ex(left), self.Ey(y - pitch / 2), self.E(w),
                                               self.E(pitch * len(lines)))
        if name:
            tb.name = name
        tf = tb.text_frame
        # 自动换行 + 不自动调整：PowerPoint 和 LibreOffice 都按左/中/右对齐显示
        # （word_wrap=False 时 LibreOffice 会把左对齐文字显示到框中间）
        tf.word_wrap = not vert
        tf.auto_size = MSO_AUTO_SIZE.NONE
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        # 旋转文本框用居中锚点：行框里的字形视觉中心比行框中心偏下，
        # 靠顶对齐再绕框中心转，字会整体沿文字"下方"偏出去几个像素（实测 4~5px）
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE if anchor == "c" else MSO_ANCHOR.TOP
        if vert:
            # eaVert：中文字符顺时针转 90° 从上往下排（东亚竖排的 PPT 原生写法）
            tf._txBody.bodyPr.set("vert", "eaVert")
        for i, l in enumerate(lines):
            para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            para.alignment = ALIGN[align]
            if not vert:
                para.line_spacing = Pt(pitch * self.pt_per_px)
            for t, o in l:
                r = para.add_run()
                r.text = t
                self._style_run(r, o.get("pt", pt), o.get("color", color), o.get("bold", bold),
                                o.get("font", font), spc)
        if rotation:
            tb.rotation = rotation
        return tb
