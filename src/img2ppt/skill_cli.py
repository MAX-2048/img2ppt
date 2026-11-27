"""img2ppt 的命令行入口。

只用三个命令就能完成一次转换：
  convert  本地 OCR → 服务端决策 → 本地渲染（一站式）
  render   已有场景文件 → PPTX（纯本地，不联网）
  login    保存访问令牌

设计原则：本地干重活（OCR、渲染），服务端只做"这页该怎么拆"的决策。
"""
import argparse
import os
import sys


def _cache_dir():
    base = os.environ.get("IMG2PPT_CACHE") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"),
        "img2ppt")
    return os.path.join(base, "ocr")


def cmd_convert(a):
    from . import client as _c
    from .ocr import load_or_run
    from .spec import build_deck

    cli = _c.PlanClient(a.api, a.token)
    scenes = []
    try:
        for img in a.images:
            if not os.path.isfile(img):
                sys.exit(f"找不到图片：{img}")
            stem = os.path.splitext(os.path.basename(img))[0]
            ocr = None
            if not a.no_local_ocr:
                print(f"· 本地识别文字：{os.path.basename(img)}", flush=True)
                rows, _ = load_or_run(img, cache_dir=_cache_dir())
                ocr = rows or []
            print(f"· 请求决策：{os.path.basename(img)}", flush=True)
            plan = cli.plan(img, ocr=ocr, scale=a.scale)
            dest = os.path.join(a.work, stem)
            scenes.append(cli.download(plan, dest, image_path=img))
            print(f"  → {plan.get('elements', 0)} 个元素，"
                  f"服务端耗时 {plan.get('elapsed', '?')}s", flush=True)
    except _c.ClientError as e:
        sys.exit(f"转换失败：{e}\n"
                 "  没有网络或没有令牌时，可以改用网页版：https://img.coolla.cn")

    print("· 本地渲染 PPTX…", flush=True)
    out, _images = build_deck(scenes, a.output)
    print("已生成：", out)


def cmd_render(a):
    from .spec import build_deck

    out, _images = build_deck(a.scenes, a.output)
    print("已生成：", out)


def cmd_login(a):
    from .client import save_token

    token = a.token or sys.stdin.readline().strip()
    if not token:
        sys.exit("没有读到令牌")
    print("令牌已保存：", save_token(token))


def cmd_ocr(a):
    from .ocr import annotate, load_or_run

    for img in a.images:
        rows, _path = load_or_run(img, cache_dir=_cache_dir(), force=a.force)
        print(f"{img}: {len(rows)} 行文字")
        if a.print:
            for i, o in enumerate(rows):
                print(f"  {i:3d} [{o[0]},{o[1]},{o[2]},{o[3]}] {o[5]:.2f} {o[4]}")
        if a.annotate:
            print("  标注图：", annotate(img, rows, os.path.splitext(img)[0] + ".ocr.png"))


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="img2ppt",
        description="把图片重建为可编辑 PPTX（本地 OCR + 服务端决策 + 本地渲染）")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("convert", help="图片 → PPTX（会调用服务端做决策）")
    s.add_argument("images", nargs="+")
    s.add_argument("-o", "--output", default="out/skill.pptx")
    s.add_argument("--api", help="服务端地址（默认 IMG2PPT_API 或 https://img.coolla.cn）")
    s.add_argument("--token", help="访问令牌（默认 IMG2PPT_TOKEN 或 ~/.img2ppt/token）")
    s.add_argument("--work", default="out/skill", help="场景与素材的落盘目录")
    s.add_argument("--scale", type=int, default=2, help="素材放大倍数（默认 2）")
    s.add_argument("--no-local-ocr", action="store_true",
                   help="不在本地识别，交给服务端（更慢，但不需要 rapidocr）")
    s.set_defaults(func=cmd_convert)

    s = sub.add_parser("render", help="已有场景文件 → PPTX（纯本地，不联网）")
    s.add_argument("scenes", nargs="+")
    s.add_argument("-o", "--output", default="out/skill.pptx")
    s.set_defaults(func=cmd_render)

    s = sub.add_parser("login", help="保存访问令牌到 ~/.img2ppt/token")
    s.add_argument("token", nargs="?", help="令牌；不传则从标准输入读")
    s.set_defaults(func=cmd_login)

    s = sub.add_parser("ocr", help="本地识别文字（调试用）")
    s.add_argument("images", nargs="+")
    s.add_argument("--force", action="store_true")
    s.add_argument("--print", action="store_true")
    s.add_argument("--annotate", action="store_true")
    s.set_defaults(func=cmd_ocr)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
