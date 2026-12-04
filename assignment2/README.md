# CS231n 2026 · Assignment 2

Stanford 公开课自学练习，使用 2026 官方 starter code，含 AI 协作标注。五份 notebook 依次包含 Batch/Layer Normalization、Dropout、卷积与空间归一化、PyTorch CIFAR-10 分类、COCO 图像描述。每份 notebook 保存了执行输出。

## 复跑

建议使用 Python 3.10 至 3.12 的独立环境。先安装适合本机的 PyTorch 和 torchvision，再执行：

```sh
python -m pip install -r requirements.txt
python -m cs231n.datasets.prepare_cifar
python -m cs231n.datasets.prepare_coco
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1500 BatchNormalization.ipynb Dropout.ipynb ConvolutionalNetworks.ipynb PyTorch.ipynb RNN_Captioning_pytorch.ipynb
```

两个数据脚本也接受本地官方压缩包路径。CIFAR-10 下载后校验 SHA-256。COCO 使用 Stanford 发布的 2014 年数据、VGG-16 PCA 特征和配套注释。脚本从约 1 GB 的官方归档中提取并校验这次练习使用的六个文件。COCO 示例照片采用数据集原链接对应的七张图片，本地缓存和来源清单位于 `cs231n/notebook_images/coco_examples/`。运行时优先使用按源 URL 匹配的图片。ZIP 不含训练数据，已执行的图表和示例保存在 notebook 输出中。

Q1 和 Q2 的原理练习使用 NumPy。Q3 的全量训练可选 CuPy CUDA，启动内核前设置 `CS231N_CUDA=1` 并安装与 CUDA 版本相符的 CuPy（实测为 `cupy-cuda13x==14.2.0`）。Q4 和 Q5 自动使用可用的 CUDA 设备。交付中的 Q3、Q4、Q5 在 Windows RTX 4060 Laptop GPU 完成训练。PyTorch 环境版本为 `2.8.0+cu126`，torchvision 为 `0.23.0+cu126`。

`cs231n/saved/` 保存三层 ConvNet、PyTorch 分类挑战和 COCO 小样本 vanilla RNN 的权重。Q3 的准确率使用 1,000 张测试图像，Q4 使用完整的 10,000 张测试图像。Q5 是用 50 条真实 COCO 训练描述验证模型可以过拟合的小样本实验。

[官方 Assignment 2](https://cs231n.github.io/assignments2026/assignment2/) · [Stanford COCO 特征归档](https://cs231n.stanford.edu/coco_captioning.zip)
