---
name: img2ppt
description: 把一张图片（海报、宣传页、信息图、PPT 截图）重建为可编辑的 PPTX——文字变成真文本框、色块变成原生形状、插画切成带透明通道的图片。需要用户提供访问令牌；没有令牌或无法联网时改走网页版。
---

# 图片转 PPT（img2ppt）

## 什么时候用

用户给你**图片**，并且想要**可编辑的演示文稿**，而不是"把图片贴进幻灯片"时。

典型请求：

- "把这张海报做成 PPT"
- "这几页截图，帮我变成能改的 PPTX"
- "这个宣传页，文字我要能改"

不适合：图片本身就是最终交付物（直接插入图片即可）、或者用户只要 PNG/PDF。

## 前置：Python 版本与安装

只支持 **Python 3.10 – 3.13**。低于 3.10 或 3.14 及以上都不支持（依赖不兼容），动手前先确认：

```bash
python3 --version
```

版本不在范围内时，先用 pyenv/conda 装一个 3.12，再在技能目录（本文件所在目录）内本地安装：

```bash
pip install .
```

**注意**：本项目尚未发布到 PyPI，不要执行 `pip install img2ppt`——PyPI 上的同名包属于另一个项目（Windows 专用，要求 Python ≥3.12），装错会导致命令行为完全对不上。

## 前置：访问令牌

需要用户的令牌，三种方式任选：

1. 环境变量 `IMG2PPT_TOKEN`
2. `~/.img2ppt/token`（用 `img2ppt login <令牌>` 写入，权限 0600）
3. 命令行 `--token`

用户没有令牌时，让他到 https://img.coolla.cn 用邮箱验证码登录后获取，**不要自己编造或用默认值**。

额度：注册赠送 100 积分，每次 `convert` 消耗 10 积分（约 10 次）；`render` 纯本地不消耗。

## 命令

```bash
# 一站式：图片 → PPTX（最常用）
img2ppt convert page1.png -o out/deck.pptx

# 多张图合成一份多页 PPTX
img2ppt convert page1.png page2.png page3.png -o out/deck.pptx

# 只看识别结果（排查文字没对上时用）
img2ppt ocr page1.png --print

# 查看账户与剩余积分（每次 convert 消耗 10 积分）
img2ppt quota

# 已经有场景文件时纯本地渲染（不联网、不花积分）
img2ppt render out/skill/page1/scene.yaml -o out/deck.pptx
```

每次 `convert` 成功后会打印"剩余 N 积分（约 M 次）"，不需要额外查询。

常用参数：

| 参数 | 说明 |
|---|---|
| `-o, --output` | 输出 PPTX 路径 |
| `--work` | 场景与素材落盘目录（默认 `out/skill`），可复用来重渲染 |
| `--scale` | 素材放大倍数，默认 2；要更高清设 3，文件会变大 |
| `--no-local-ocr` | 跳过本地 OCR，交给服务端（更慢，但机器上没装 OCR 依赖时可用） |

## 内部怎么分工

```
本地：rapidocr 识别文字  →  只发表格化的文字坐标给服务端
服务端：决定这一页切成哪些元素、各自什么类型和坐标  →  返回 scene + 素材
本地：按 scene 画形状、贴图、排文本框  →  PPTX
```


## 结果检查

转换完只报告：输出路径、页数、元素数。不要贴 scene 内容（那是中间产物，用户看不懂）。

需要验证效果时，可以让用户直接用 PowerPoint/WPS 打开——文字应该是可选中、可编辑的文本框。

## 失败怎么办

| 现象 | 处理 |
|---|---|
| 提示"缺少访问令牌" | 让用户去网页版获取，或 `img2ppt login <令牌>` |
| 提示"令牌无效或已过期" | 让用户重新获取，不要重试 |
| 提示"积分不足" | 告知剩余积分（`img2ppt quota`），让用户到 https://img.coolla.cn 充值；**不要重试** |
| 提示"连不上服务端" | 网络/沙箱限制。告诉用户可改用网页版上传；**不要反复重试** |
| 提示"并发已满" | 等几十秒再试一次，最多两次 |
| 场景版本不匹配 | 让用户更新技能目录后执行 `pip install -U .`；**不要**执行 `pip install -U img2ppt`（那是另一个项目） |
| OCR 装了但很慢 | 大图可先缩放；或 `--no-local-ocr` 交给服务端 |

## 不要做的事

- 不要自己解析或修改 `scene.yaml` 再交给 `render`——格式属于服务端契约
