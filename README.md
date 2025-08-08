# 文章摘要

妊娠糖尿病（Gestational Diabetes Mellitus, GDM）作为孕期常见的代谢类疾病，若不能早期识别，将导致严重的母婴并发症。本文利用 Kaggle 提供的 GDM 数据集（共 3525 条记录），采用系统的数据清洗与填补、特征工程和逻辑回归建模方法，全面探索 GDM 的危险因素与预测策略。在数据预处理中，针对 BMI、HDL 和 OGTT 等变量存在较高缺失率，采用基于 Z-score 标准化的 KNN 插补法（k=5）实现结构性填补；同时，删除缺失率高达 48.37% 且与 GDM 相关性较低的 SysBP 变量。为解决样本分布偏移，本文引入基于 KMeans 的分布均衡划分策略，分别构建训练、开发与测试集，并保持特征空间分布一致性。建模方面，本文以逻辑回归为核心，融合 L1 正则化进行变量筛选，并构造 BMI×HDL 等交互项以增强模型表达力。在此基础上，提出基于“家族史”变量的分层建模策略，适应不同人群异质性。进一步结合 Stacking 集成框架，将逻辑回归的预测概率作为输入，引入 XGBoost 和随机森林等非线性模型提升整体性能。结果表明，分层模型在测试集上的 AUC 均超过 0.998，混淆矩阵显示假阴性率显著降低，有效提升模型鲁棒性；变量系数可视化表明 OGTT、PCOS、Prediabetes 是主要正向预测因子，HDL 贡献有限。最终模型兼具高可解释性与预测性能，可为临床 GDM 早筛与干预提供可靠工具。

![流程图](./paper/flowchart.png)

# 相关文献
[妊娠期糖尿病的影响因素及其对不良妊娠结局的影响](references\妊娠早期妊娠期糖尿病的危险因素分析及预测模型_张玉童.pdf)

[妊娠期糖尿病孕妇发生不良妊娠结局的危险因素分析及Nomogram预测模型构建](references\妊娠期糖尿病孕妇发生不良妊...omogram预测模型构建_谭冰.pdf)

[妊娠期糖尿病的影响因素及其对不良妊娠结局的影响](references\妊娠期糖尿病的影响因素及其对不良妊娠结局的影响.pdf)

[Analysis of Datasets Created to Assess the Risk of Developing Gestational Diabetes Mellitus](references\AnalysisOfDatasetsCreatedToAssessTheRiskOfDevelopingGestationalDiabetesMellitus.pdf)


# 相关网站

[mayoclinic](https://www.mayoclinic.org/zh-hans/diseases-conditions/gestational-diabetes/symptoms-causes/syc-20355339)

[Ensemble Classifier Technique to Predict Gestational Diabetes Mellitus (GDM).](https://openurl.ebsco.com/EPDB%3Agcd%3A12%3A6718700/detailv2?sid=ebsco%3Aplink%3Ascholar&id=ebsco%3Agcd%3A161543560&crl=c&link_origin=scholar.google.com)

[The prevalence of gestational diabetes mellitus before and after the implementation of the universal two-child policy in China](https://www.frontiersin.org/journals/endocrinology/articles/10.3389/fendo.2022.960877/full)

导致妊娠期糖尿病的风险因素包括：
- 超重或肥胖
- 没有积极锻炼身体
- 患有糖尿病前期
- 在上一次妊娠时患有妊娠期糖尿病
- 患有多囊卵巢综合征
- 直系亲属患有糖尿病
- 之前生过体重超过 9 磅（4.1 千克）的婴儿

# 相关数据集




|  数据集   | 来源  |
|  ----  | ----  |
| [Gestational Diabetic Dat Set](datasets\GestationalDiabeticDatSet.xlsx) | [Gestational Diabetes Mellitus (GDM Data Set)](https://www.kaggle.com/datasets/sumathisanthosh/gestational-diabetes-mellitus-gdm-data-set) |
| [GestationalDiabetes](datasets\GestationalDiabetes.csv) | [Gestational Diabetes](https://www.kaggle.com/datasets/rasooljader/gestational-diabetes) |
|[中国全面二孩政策实施前后妊娠糖尿病的患病率](datasets\preview.pdf)|[The prevalence of gestational diabetes mellitus before and after the implementation of the universal two-child policy in China](https://frontiersin.figshare.com/articles/dataset/Table_1_The_prevalence_of_gestational_diabetes_mellitus_before_and_after_the_implementation_of_the_universal_two-child_policy_in_China_docx/20507082?file=36709341)|
|[Ensemble Classifier Technique to Predict Gestational Diabetes Mellitus (GDM)](references\EnsembleClassifierTechniqueToPredictGestationalDiabetesMellitus(GDM).pdf)|[An Intelligent Gestational Diabetes Diagnosis Model Using Deep Stacked Autoencoder](https://www.techscience.com/cmc/v69n3/44131)|
