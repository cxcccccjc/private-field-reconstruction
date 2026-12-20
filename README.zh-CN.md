# PCFR 移动群智感知中的时变场重建

[English](README.md) · [实验运行说明](docs/experiments.md) · [数据与第三方实现](docs/sources.md)

本文研究如何在保护设备参与状态、采样时刻和读数的同时，估计指定时刻的场值。PCFR 以公开预测为参照。每个窗口内，注册设备各发送一条随机化消息，未采样的设备也按时上报。服务器根据键频率估计采样分布，再结合符号计数重建时变场。窗口结束时可以检验局部偏离，整段观测结束后可以利用相邻窗口的数据细化估计。

## 快速运行

建议使用 Python 3.12。设备端示例只依赖标准库，逐一检查合法消息、条件概率和两个矩恒等式。

```bash
python study/device_example.py
```

在独立的 Python 环境中安装数值依赖后，可以运行完整的合成数据示例和单元测试。

```bash
python -m pip install -r requirements-core.txt
python examples/reconstruct.py
python -m unittest discover -s tests -v
```

合成示例采用 2,048 个设备槽位、8 个公开校准片段和 2 个测试片段。公开预测由解析函数生成。服务器只使用公开校准数据和上报统计量估计测试曲线，并对每个窗口的 19 个区间分别检查正、负两个方向。示例误差只用于核对程序运行。

## 实验目录

- [study](study/) 包含设备上报、采样分布估计、双估计器融合、区间检验、对照实验和统计分析。
- [engine](engine/) 提供神经预测、基线适配和求解器。多个数据源共用一套代码。
- [external](external/) 和 [extra](extra/) 分别用于 Jena 气象序列、家庭用电数据和 ETTm1 数据上的迁移实验。
- [audit](audit/) 提供排序误差下界和误报计数的独立核验程序。

仓库只发布源代码。以上两个示例无需额外下载实验数据或权重。复现论文的数值结果需要配套的独立输入包，其中包含实验输入、模型权重和参考结果。以下命令会创建一个新的运行目录。

```bash
python prepare.py ../PCFR_inputs.zip ../pcfr-run
cd ../pcfr-run
python verify_replay.py --manifest
python -I study/check_claims.py
python run_replay.py
```

完整重算、上游模型版本、各数据源的获取方式和可选依赖见[实验运行说明](docs/experiments.md)及[来源记录](docs/sources.md)。
