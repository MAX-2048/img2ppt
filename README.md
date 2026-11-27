# img2ppt

把图片（海报、宣传页、信息图）重建为**可编辑** PPTX——文字变成真文本框，色块变成原生形状，插画切成带透明通道的图片。

这是 img2ppt 的开源客户端部分：OCR 与渲染在你的机器上跑，只有"这一页该怎么拆"的决策发给服务端。

## 安装

```bash
git clone https://github.com/MAX-2048/img2ppt.git
cd img2ppt
pip install .
```

> 尚未发布到 PyPI。`pip install img2ppt` 装到的是另一个同名项目（Windows 专用，要求 Python ≥3.12），请勿使用，否则命令行为完全对不上。

## 使用

```bash
# 保存令牌（在 https://img.coolla.cn 登录后获取）
img2ppt login <your-token>

# 图片 → PPTX
img2ppt convert poster.png -o poster.pptx

# 多张图 → 多页 PPTX
img2ppt convert p1.png p2.png p3.png -o deck.pptx

# 已有场景时纯本地重渲染（不联网）
img2ppt render out/skill/poster/scene.yaml -o poster.pptx

# 查看剩余积分（每次 convert 消耗 10 积分，注册赠送 100 积分）
img2ppt quota
```

## 它做了什么

| 步骤 | 在哪 | 说明 |
|---|---|---|
| 文字识别 | 本地 | rapidocr，结果按图片内容哈希缓存 |
| 版面决策 | 服务端 | 切成哪些元素、什么类型、什么坐标 |
| 渲染 PPTX | 本地 | python-pptx，无需 LibreOffice |

本地不依赖任何检测/抠图代码，

## 环境要求

- Python 3.10 – 3.13（不支持 3.14 及以上）


## 许可证

Apache License 2.0，详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
