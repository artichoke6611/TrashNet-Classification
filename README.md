# TrashNet 垃圾分类

最终模型 DeepCNNPlus 将三组自建 DeepCNN 的 768 维特征与冻结的 ConvNeXt-Base 的 1,024 维特征拼接，用线性分类器预测六类垃圾。TrashNet 测试集准确率为 92.86%（351/378），混合来源外部评估集为 61.46%（59/96）。外部集用于多轮方案比较，不能作为独立实拍测试结果。

## 最终模型单图预测

在项目根目录使用 Python 3.11，安装 requirements.txt 中的依赖。仓库包含三个续训模型和联合分类器。首次运行前执行第一条命令，将官方 ConvNeXt-Base 权重下载到 PyTorch 缓存。已有该权重时可直接预测。

```powershell
python -c "from torchvision.models import ConvNeXt_Base_Weights as W; W.IMAGENET1K_V1.get_state_dict(progress=True, check_hash=True)"
python 03_代码/predict_deep_plus.py 02_数据/dataset-resized/cardboard/cardboard104.jpg
```

[三模型 55 轮对比](04_实验/paired55/summary.csv)、[背景增强实验](04_实验/background55/summary.csv)和[最终模型结果](04_实验/cnn_extend/summary.csv)分别保存。最终模型对应 joint 行。早期基础模型的 [20 轮记录](04_实验/baseline/history.csv)中最佳验证准确率为 72.49%。

完整复训和外部集核对还需要本地的 02_数据/图片、编号与来源.csv 和 taco_train_only 数据。它们未随仓库发布，单图预测无需这些材料。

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
