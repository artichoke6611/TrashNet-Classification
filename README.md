# TrashNet 垃圾分类

用公开图片训练六类垃圾识别模型，再用实拍照片检查识别效果。项目处于数据准备阶段，训练、测试和网页程序尚未实现。

## 获取原始图片

仓库已包含 [2,527 张 TrashNet 原始图片](02_数据/dataset-resized/)。首次克隆即可获取。已有仓库的成员请先保存自己的修改，再切换到 main 并执行 git pull --ff-only。

在项目根目录运行[图片核对脚本](03_代码/check_data.py)，只需要 Python 3.8 或更高版本。

```powershell
python 03_代码/check_data.py raw
```

看到 `raw 2527 OK` 表示原图路径和内容均与原始清单一致。正式训练和测试另用统一划分的版本，详见[重复图片与正式版核对方法](02_数据/说明.md)。

| 目录 | 用途 |
|---|---|
| [02_数据](02_数据/说明.md) | 数据来源、下载与核对方法 |
| [03_代码](03_代码/) | 图片处理、训练、测试和演示程序 |
| [04_实验](04_实验/) | 可公开的统计结果和曲线 |
| [05_报告](05_报告/) | 可公开的章节草稿 |

本仓库公开可见。请勿提交手机原图、姓名学号、私人链接、访问凭据或本机 Python 环境。提交前运行 git status 核对文件。

数据来源为 Gary Thung 和 Mindy Yang 的 [TrashNet](https://github.com/garythung/trashnet)。[查看原仓库许可](https://github.com/garythung/trashnet/blob/6fa2b878c6c1b4304b91109070ce0edf9279bb31/LICENSE)。
