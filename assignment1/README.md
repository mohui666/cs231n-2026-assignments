# CS231n 2026 · Assignment 1

Stanford 公开课自学练习，使用官方 2026 starter code，解答由 AI 协作完成。五份 notebook 保留了实际运行输出、数值梯度检查和训练图表。

| 题号 | Notebook |
| --- | --- |
| Q1 | `knn.ipynb` |
| Q2 | `softmax.ipynb` |
| Q3 | `two_layer_net.ipynb` |
| Q4 | `features.ipynb` |
| Q5 | `FullyConnectedNets.ipynb` |

## 复跑

在解压目录执行以下命令。建议在 Python 3.10 至 3.12 的独立环境中安装依赖。

```sh
python -m pip install -r requirements.txt
python -m cs231n.datasets.prepare
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1500 knn.ipynb softmax.ipynb two_layer_net.ipynb features.ipynb FullyConnectedNets.ipynb
```

数据脚本下载并校验官方 CIFAR-10 Python 压缩包，也可用 `python -m cs231n.datasets.prepare <已有压缩包>` 从本地导入。也可以在 Jupyter 打开单份 notebook 后顺序运行所有单元。

默认使用 NumPy。Windows 实测用 CUDA 13、CuPy 14.2 和 RTX 4060 Laptop GPU 运行 Q3 与 Q5 的调参训练。复现 GPU 结果时，安装与 CUDA 对应的 `cupy-cuda13x`，并在启动内核前设置环境变量 `CS231N_CUDA=1`。例如在 PowerShell 中执行 `$env:CS231N_CUDA = '1'`。前向、手写反向传播和 Adam 更新公式在 CPU 与 GPU 上共用。NumPy 和 CuPy 的浮点运算顺序可能使复跑结果略有差异。

训练权重在 `cs231n/saved/`。Q3 与 Q5 的最优模型输入为使用训练集均值中心化后再除以 64 的像素。Q4 特征使用训练集估计的均值和标准差，线性 Softmax 额外拼接常数列。

[官方 Assignment 1](https://cs231n.github.io/assignments2026/assignment1/) · [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)
