import graphviz

# 创建流程图
dot = graphviz.Digraph(format='svg')
dot.attr(rankdir='TB', bgcolor='white', style='filled', fillcolor='white', fontname='Arial')

# 添加节点
dot.node('A', 'Data Import\n(Excel File)', shape='box', style='filled', fillcolor='#DCEEFF')
dot.node('B', 'Missing Value Handling\n(Drop NA)', shape='box', style='filled', fillcolor='#DCEEFF')
dot.node('C', 'Feature & Label Separation', shape='box', style='filled', fillcolor='#DCEEFF')
dot.node('D', 'Feature Standardization\n(StandardScaler)', shape='box', style='filled', fillcolor='#DCEEFF')
dot.node('E', 'Train-Test Split\n(70% Train, 30% Test)', shape='box', style='filled', fillcolor='#DCEEFF')
dot.node('F', 'Model Training\n(Logistic Regression)', shape='box', style='filled', fillcolor='#DCEEFF')
dot.node('G', 'Model Prediction\n& Evaluation', shape='box', style='filled', fillcolor='#DCEEFF')
dot.node('H', 'Visualization\n(ROC Curve, Confusion Matrix,\nFeature Coefficients)', shape='box', style='filled', fillcolor='#DCEEFF')

# 添加连接线
dot.edges([('A', 'B'), ('B', 'C'), ('C', 'D'), ('D', 'E'), ('E', 'F'), ('F', 'G'), ('G', 'H')])

# 渲染 SVG
svg_output = dot.pipe().decode('utf-8')
svg_output[:500]  # 只显示前500字符预览检查格式
