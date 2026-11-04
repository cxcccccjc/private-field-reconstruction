# 群智感知中的预测中心私有感知场重构

本仓库公开论文 **Prediction-Centered Private Field Reconstruction for Mobile
Crowdsensing** 对应的实验代码，论文中的方法名称为 **our**。

包括公开神经预测、完整事件随机化、互补时间划分、主辅估计与公开权重融合，
以及主实验、文献基线、强对照、消融、压力测试、成本分析、绘图和统计代码。
最新的同条件强对照和校准拆分实验代码也已包含。

请使用 Python 3.12：

```bash
python -m pip install -r requirements.txt
python scripts/fetch_author_sources.py
```

本次公开范围是**实验源代码、依赖说明和运行指南**，不包含原始数据、预测数组、
训练权重、实验结果文件或论文稿件。代码通过相对目录读取单独准备的实验输入。

- 实验源码：`reproduction/experiment_source/`
- 公共选参：`reproduction/selection_source/`
- 数值示例：`python reproduction/run_numeric_example.py --input-archive 本地输入包路径`
- 实验作图：准备 `figure_source/data/` 下的数据后，运行 `python figure_source/render.py`
- 强对照表重算：`results/matched_controls/reproduce_tables.py`
- 理论条件信息计算：`python statistics/geometry_information.py`，无需传感器数据。

具体实验入口见 [实验指南](docs/EXPERIMENTS.md)。第三方源代码按原作者方法名称
保留来源信息；TIME-DMF 从固定版本下载，TTDI 保留 MIT 许可。

