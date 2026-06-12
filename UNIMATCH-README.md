# UniMatch 说明书

## 一、项目概述

本项目基于 UniMatch（Revisiting Weak-to-Strong Consistency in Semi-Supervised Semantic Segmentation），实现半监督语义分割任务，并已适配涂胶缺陷/胶路分割数据集 `GlueDataset_300`。

项目根目录已按照常见 GitHub 工程结构整理：根目录放置 README、训练/测试入口脚本和核心 Python 文件，子目录放置模型、数据加载、配置、划分文件和工具函数。

项目代码和数据集链接：

```text
项目代码和数据集链接：https://pan.baidu.com/s/1hVGTAe3wunle2yYn-BxYtw
提取码：gisv

数据集说明：本打包版本已包含 GlueDataset_300 数据集，无需单独下载 datasets/ 目录。
```

项目目录结构如下：

| 文件/目录 | 说明 |
| --- | --- |
| `unimatch.py` | UniMatch 训练入口，默认单卡兼容配置 |
| `eval.py` | 测试/推理入口，加载模型权重并评估 Dice、IoU |
| `fixmatch.py` | FixMatch 半监督训练入口 |
| `supervised.py` | 全监督基线训练入口 |
| `configs/glue.yaml` | 涂胶数据集实验配置，包含数据集路径、类别数、训练超参数和模型参数 |
| `scripts/train.sh` | 训练启动脚本，默认使用 `configs/glue.yaml` 和 `splits/glue/` |
| `scripts/test.sh` | 测试启动脚本，加载训练后的模型权重进行评估 |
| `model/` | DeepLabV3+ 模型、ResNet/Xception 骨干网络 |
| `dataset/` | 半监督数据集读取与数据增强 |
| `util/` | 日志、类别、分布式辅助、OHEM 损失等工具函数 |
| `splits/glue/` | 涂胶数据集的 labeled、unlabeled、val、test 划分文件 |
| `GlueDataset_300/` | 本项目使用的涂胶数据集，包含图像和分割标注 |
| `pretrained/` | 放置 ImageNet 预训练权重 `resnet50.pth` |
| `docs/` | 原始 UniMatch 文档、框架图和实验结果截图 |

## 二、环境搭建

### 2.1 硬件环境

推荐环境如下：

| 项目 | 推荐配置 |
| --- | --- |
| 显卡 | NVIDIA GPU，推荐 8GB 显存及以上 |
| CUDA | 根据本机显卡驱动选择合适 CUDA 版本 |
| 操作系统 | Windows 11 + WSL / Linux，或原生 Linux |
| 磁盘空间 | 至少预留 5GB；训练输出较多时建议更多 |

说明：显存越大，能够使用的 batch size 越大。若显存不足，可适当降低 `configs/glue.yaml` 中的 `batch_size`。

### 2.2 创建 Conda 环境

```bash
conda create -n unimatch python=3.10.4 -y
conda activate unimatch
```

### 2.3 安装 CUDA 版 PyTorch

如果使用 CUDA 11.3，可按原始 UniMatch 推荐版本安装：

```bash
pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 -f https://download.pytorch.org/whl/torch_stable.html
```

如果你的显卡驱动较新，也可以根据本机 CUDA 版本安装对应的 PyTorch，例如：

```bash
conda install pytorch torchvision pytorch-cuda=12.4 -c pytorch -c nvidia -y
```

### 2.4 安装其他依赖

```bash
pip install -r requirements.txt
```

如遇到依赖兼容问题，可补充安装：

```bash
pip install numpy scipy scikit-image scikit-learn opencv-python pyyaml tensorboard tensorboardX einops h5py
```

## 三、数据集准备

### 3.1 数据集结构

本打包版本已经包含 `GlueDataset_300`，默认目录结构如下：

```text
UniMatch/
  ├── GlueDataset_300/
  │   ├── JPEGImages/          # 原始图像
  │   └── SegmentationClass/   # 分割标注
  ├── splits/
  │   └── glue/
  │       ├── labeled.txt
  │       ├── unlabeled.txt
  │       ├── val.txt
  │       └── test.txt
  └── configs/
      └── glue.yaml
```

注意：原始工作目录中的 `datasets/` 大目录不需要上传，也不包含在本打包版本中。

### 3.2 修改配置文件

打开 `configs/glue.yaml`，确认数据集路径为：

```yaml
dataset: glue
nclass: 2
crop_size: 256
data_root: './GlueDataset_300'
```

如果你将数据集移动到其他位置，需要同步修改 `data_root`。

### 3.3 准备预训练权重

项目默认使用 ResNet-50 作为骨干网络，需要下载 ImageNet 预训练权重：

```bash
mkdir -p pretrained
wget https://download.pytorch.org/models/resnet50-0676ba61.pth -O pretrained/resnet50.pth
```

Windows 下也可以用浏览器下载：

```text
https://download.pytorch.org/models/resnet50-0676ba61.pth
```

下载后重命名为：

```text
pretrained/resnet50.pth
```

## 四、训练与测试

### 4.0 复现路线

拿到本项目后，有两种复现方式：

| 路线 | 适用情况 | 操作 |
| --- | --- | --- |
| 从零训练并测试 | 没有训练好的 `latest.pth` 权重 | 先执行 `scripts/train.sh`，训练完成后再执行 `scripts/test.sh` |
| 直接测试已有权重 | 已经提供训练好的 `latest.pth` | 把权重放到 README 指定路径，然后直接运行 `eval.py` 或 `scripts/test.sh` |

如果只是验证环境是否安装成功，建议先执行下面的预检查命令：

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
python -c "from model.semseg.deeplabv3plus import DeepLabV3Plus; print('model import ok')"
python -c "import os; print(len(os.listdir('GlueDataset_300/JPEGImages')))"
```

正常情况下应能看到 PyTorch 版本、CUDA 是否可用、`model import ok`，以及数据集图片数量。

### 4.1 激活环境并进入项目目录

Linux / WSL：

```bash
conda activate unimatch
cd /path/to/UniMatch
```

Windows 示例：

```bat
conda activate unimatch
cd /d E:\缺陷检测\UniMatch
```

### 4.2 开始训练

默认训练脚本已经配置为使用 `glue` 数据集：

```bash
sh scripts/train.sh 1 29500
```

参数说明：

| 参数 | 说明 |
| --- | --- |
| `1` | 使用 GPU 数量，单卡训练填 1 |
| `29500` | 分布式训练端口号，如端口冲突可换成 29501、29502 |

训练配置来自：

```text
configs/glue.yaml
```

训练划分文件来自：

```text
splits/glue/labeled.txt
splits/glue/unlabeled.txt
```

训练输出默认保存到：

```text
exp/glue/unimatch/r50/
```

训练完成后，通常使用下面的权重进行测试：

```text
exp/glue/unimatch/r50/latest.pth
```

### 4.3 训练输出解读

训练过程中会输出损失、学习率和验证指标。常见指标如下：

| 指标 | 含义 |
| --- | --- |
| `loss` | 总损失，越低越好 |
| `loss_x` | 有标签样本监督损失 |
| `loss_u_s1` / `loss_u_s2` | 无标签样本强增强一致性损失 |
| `mask_ratio` | 参与无标签损失计算的高置信度像素比例 |
| `lr` | 当前学习率 |
| `mIoU` | 平均交并比，越高越好 |

### 4.4 运行测试

训练完成后，使用 `scripts/test.sh` 评估模型：

```bash
sh scripts/test.sh exp/glue/unimatch/r50/latest.pth output/glue
```

如果你使用的是本次实验截图中的权重路径，则命令为：

```bash
python eval.py \
  --config configs/glue.yaml \
  --model_path exp/glue/unimatch/test/latest.pth \
  --output_dir output/glue
```

也可以直接运行：

```bash
python eval.py \
  --config configs/glue.yaml \
  --model_path exp/glue/unimatch/r50/latest.pth \
  --output_dir output/glue
```

若需要测试单张图片：

```bash
python eval.py \
  --config configs/glue.yaml \
  --model_path exp/glue/unimatch/r50/latest.pth \
  --img_path GlueDataset_300/JPEGImages/example.jpg \
  --output_dir output/single
```

### 4.5 输出文件位置

训练和测试输出默认保存在：

```text
exp/glue/unimatch/r50/
output/glue/
```

常见文件说明：

| 文件/目录 | 说明 |
| --- | --- |
| `exp/glue/unimatch/r50/latest.pth` | 最新模型权重 |
| `exp/glue/unimatch/r50/best.pth` | 验证集表现最好的模型权重，若训练脚本保存该文件 |
| `exp/glue/unimatch/test/latest.pth` | 本次实验截图中使用的测试权重路径 |
| `exp/glue/unimatch/r50/*.log` | 训练日志 |
| `output/glue/` | 测试或推理输出目录 |

## 五、常见问题与解决方案

### 5.1 ModuleNotFoundError: No module named 'torch'

原因：PyTorch 未安装，或当前终端没有激活正确 Conda 环境。

解决：

```bash
conda activate unimatch
python -c "import torch; print(torch.__version__)"
```

如果仍然报错，重新安装 PyTorch。

### 5.2 CUDA 不可用

原因：安装了 CPU 版 PyTorch，或显卡驱动/CUDA 版本不匹配。

解决：

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

如果输出 `False`，请根据本机驱动重新安装 CUDA 版 PyTorch。

### 5.3 显存不足 CUDA out of memory

原因：batch size 过大或输入分辨率过高。

解决：打开 `configs/glue.yaml`，降低：

```yaml
batch_size: 4
```

必要时也可以降低：

```yaml
crop_size: 224
```

### 5.4 找不到数据集文件

原因：`configs/glue.yaml` 中的 `data_root` 与实际数据集位置不一致。

解决：确认路径：

```yaml
data_root: './GlueDataset_300'
```

并检查：

```bash
ls GlueDataset_300/JPEGImages
ls GlueDataset_300/SegmentationClass
```

### 5.5 找不到预训练权重 resnet50.pth

原因：`pretrained/resnet50.pth` 未下载。

解决：

```bash
mkdir -p pretrained
wget https://download.pytorch.org/models/resnet50-0676ba61.pth -O pretrained/resnet50.pth
```

### 5.6 Windows 下 sh 命令不可用

原因：Windows CMD/PowerShell 默认不能直接运行 `.sh`。

解决方案一：使用 WSL 或 Git Bash 运行：

```bash
sh scripts/train.sh 1 29500
```

解决方案二：直接运行 Python 命令：

```bash
python unimatch.py --config configs/glue.yaml --labeled-id-path splits/glue/labeled.txt --unlabeled-id-path splits/glue/unlabeled.txt --save-path exp/glue/unimatch/r50 --port 29500
```

### 5.7 端口占用

原因：`29500` 端口已被其他训练进程使用。

解决：换一个端口：

```bash
sh scripts/train.sh 1 29501
```

## 六、实验结果

以下为本次环境下的实际运行结果，数据集为 `GlueDataset_300`，方法为 `UniMatch`，测试命令如下：

```bash
python eval.py \
  --config configs/glue.yaml \
  --model_path exp/glue/unimatch/test/latest.pth
```

### 6.1 测试结果

| 指标 | 测试集 |
| --- | ---: |
| 平均 Dice | 0.8961 |
| 平均 IoU | 0.8434 |
| 测试样本数 | 780 |

测试输出截图：

![测试结果](docs/results/test_summary.png)

完整测试终端输出：

![测试终端输出](docs/results/eval_terminal.png)

### 6.2 训练过程指标

训练运行到第 `54,559` step，TensorBoard 显示相对训练时长约 `1.031 day`。关键训练指标如下：

| 指标 | Smoothed | Value | Step |
| --- | ---: | ---: | ---: |
| `train/loss_x` | 0.0087 | 0.0089 | 54,559 |
| `train/loss_all` | 0.0074 | 0.0106 | 54,559 |
| `train/mask_ratio` | 0.9893 | 0.9878 | 54,559 |

指标说明：

| 指标 | 含义 |
| --- | --- |
| `loss_x` | 有标签样本监督损失，数值越低说明有标签分割学习越稳定 |
| `loss_all` | 总训练损失，后期稳定在较低水平 |
| `mask_ratio` | 高置信度伪标签像素比例，最终约为 0.99，说明大部分无标签像素参与了一致性训练 |

训练曲线如下：

![loss_x 曲线](docs/results/loss_x.png)

![loss_all 曲线](docs/results/loss_all.png)

![mask_ratio 曲线](docs/results/mask_ratio.png)

## 七、引用

如果使用本项目中的 UniMatch 方法，请引用原始论文：

```bibtex
@inproceedings{unimatch,
  title={Revisiting Weak-to-Strong Consistency in Semi-Supervised Semantic Segmentation},
  author={Yang, Lihe and Qi, Lei and Feng, Litong and Zhang, Wayne and Shi, Yinghuan},
  booktitle={CVPR},
  year={2023}
}
```
