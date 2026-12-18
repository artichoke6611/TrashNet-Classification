# TrashNet 垃圾分类

用公开图片训练六类垃圾识别模型，再用实拍照片检查识别效果。项目处于数据准备阶段，训练、测试和网页程序尚未实现。

## 获取原始图片

打开 [TrashNet 原始数据 v1](https://github.com/artichoke6611/TrashNet-Classification/releases/tag/trashnet-v1)，在 Assets 下下载 **dataset-resized.zip**。GitHub 自动提供的 Source code 压缩包仅包含项目文件。

下载后按[数据准备说明](02_数据/说明.md)核对并解压。原始图片尚未划分训练、验证和测试集合。正式实验请使用统一划分和对应的图片清单。

| 目录 | 用途 |
|---|---|
| [02_数据](02_数据/说明.md) | 数据来源、下载与核对方法 |
| [03_代码](03_代码/) | 图片处理、训练、测试和演示程序 |
| [04_实验](04_实验/) | 可公开的统计结果和曲线 |
| [05_报告](05_报告/) | 可公开的章节草稿 |

本仓库公开可见。请勿提交手机原图、姓名学号、私人链接、访问凭据或本机 Python 环境。提交前运行 git status 核对文件。

数据来源为 Gary Thung 和 Mindy Yang 的 [TrashNet](https://github.com/garythung/trashnet)。[查看原仓库许可](https://github.com/garythung/trashnet/blob/6fa2b878c6c1b4304b91109070ce0edf9279bb31/LICENSE)。
