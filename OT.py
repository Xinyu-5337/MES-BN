import numpy as np# 导入numpy库，用于数值计算（矩阵运算、数组操作等核心数值处理）
import pdb# 导入Python调试器，用于代码调试（设置断点、查看变量等）
import time# 导入时间模块，用于测量程序运行时间，进行性能分析和计时
import csv# 导入csv模块，用于读取和写入csv格式文件
from igraph import *# 导入igraph库，用于图论计算（网络结构分析、可视化等）
import pandas as pd# 导入pandas库，用于数据处理和分析（结构化数据操作）
import tensorflow.compat.v1 as tf# 导入tensorflow兼容v1版本，用于实现Gumbel-Softmax采样（深度学习相关操作）
tf.disable_eager_execution()  # 禁用即时执行
from cvxopt.solvers import qp# 从cvxopt导入二次规划求解器，用于解决凸优化中的二次规划问题
from cvxopt import matrix# 从cvxopt导入matrix模块，用于优化问题中的矩阵表示
import networkx as nx# 导入networkx库，用于复杂网络分析（网络结构、属性分析等）
from cdt.metrics import precision_recall,SID# 从cdt库导入评估指标，precision_recall用于计算精确率和召回率，SID用于计算结构干预距离（评估因果发现模型性能）

# 计算变量X和Y之间的希尔伯特-施密特独立性准则（HSIC）
def hsic(x,y):
    x_y = np.dot(x,y)# 计算x和y的矩阵乘积（用于后续HSIC计算）
    n = x_y.shape[0]# 获取样本数量（矩阵的行数）
    # HSIC计算公式：迹/n² + 均值乘积 - 2*矩阵均值/n（衡量两个变量的独立性，值越大独立性越弱）
    h = np.trace(x_y)/n**2 + np.mean(x)*np.mean(y) - 2*np.mean(x_y)/n
    return h*n**2/(n-1)** 2# 对HSIC值进行标准化（消除样本数量的影响），返回标准化结果

# 计算样本的二阶HSIC（衡量单个变量与两个变量组合之间的独立性）
def hsic_second_order_fun(samples,sample_type,folder):
    feature_size = samples.shape[1]# 获取特征数量（即样本的列数，对应金融机构数量）
    # 结果列表初始化，第一行存储特征对的组合数量（n*(n-1)/2，n为特征数）
    result = [[int(feature_size*(feature_size-1)/2)]]
    # 初始化二阶样本矩阵：前两行存储节点索引对，从第三行开始存储两个节点的MES值之和
    # 矩阵形状为（样本数+2，组合数），组合数即feature_size*(feature_size-1)/2
    second_order_samples = np.zeros((samples.shape[0]+2,int(feature_size*(feature_size-1)/2)))
    index = 0# 组合索引初始化（用于遍历所有特征对）
    # 生成所有节点对（i,j）的组合（i < j，避免重复）
    for i in range(feature_size):
        for j in range(i+1,feature_size):
            second_order_samples[0:2,index] = [i,j]# 存储当前节点对的索引（i和j）
            # 存储两个机构的MES序列之和（第三行及以后为样本数据）
            second_order_samples[2:,index] = samples[:,i] + samples[:,j]
            index = index+1# 索引递增，处理下一个组合
    
    # 计算每个机构i与其他所有机构对(j,k)的二阶HSIC
    for i in range(feature_size):
        for j in range(second_order_samples.shape[1]):
            # 确保机构i不在当前组合(j,k)中（避免自身参与组合）
            if not second_order_samples[0:2,j].__contains__(float(i)):
                x = samples[:,i]# 获取机构i的MES时间序列
                y = second_order_samples[2:,j]# 获取机构j和k的MES和序列
                
                # 高斯核函数（将原始数据映射到高维空间，增强非线性关系捕捉能力）
                Kx = np.expand_dims(x,0) - np.expand_dims(x,1)# 计算x的差异矩阵（扩展维度后相减）
                dist_sq_x=np.sum(Kx**2,axis=1)
                sigma_sq_x=np.median(dist_sq_x)
                Kx = np.exp(-Kx**2/(2*sigma_sq_x))# 应用高斯核函数（exp(-距离平方)）
                Ky = np.expand_dims(y,0) - np.expand_dims(y,1)# 计算y的差异矩阵
                dist_sq_y=np.sum(Ky**2,axis=1)
                sigma_sq_y=np.median(dist_sq_y)
                Ky = np.exp(-Ky**2/(2*sigma_sq_y))# 应用高斯核函数
                
                # Tanh核函数（注释掉的备选核函数，用于不同的非线性映射）
                # Kx=np.expand_dims(x,0)*np.expand_dims(x,1)
                # Kx=np.tanh(Kx)
                # Ky=np.expand_dims(y,0)*np.expand_dims(y,1)
                # Ky=np.tanh(Ky)
                xy_hsic = hsic(Kx,Ky)# 计算x和y经过核映射后的HSIC值
                # 存储结果：[机构i，机构j，机构k，HSIC值]
                result.append([i]+second_order_samples[0:2,j].tolist()+[xy_hsic])
    
    # 生成结果文件名称（包含文件夹路径、二阶HSIC标识和样本类型）
    file_name = folder + 'hsic_second_order_' + '_'.join(sample_type.split('_')[1:])
    # 将结果写入csv文件
    with open(file_name, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        for row in result:
            writer.writerow(row)
    return result# 返回二阶HSIC计算结果

# 计算样本的一阶HSIC（衡量两个变量之间的独立性，用于优化阶段）
def hsic_first_order_fun(samples,sample_type,folder):
    feature_size = samples.shape[1]# 获取特征数量
    result = [feature_size]# 结果列表初始化，第一个元素存储节点数量
    # 计算所有机构对（i,j）的一阶HSIC（i < j，避免重复）
    for i in range(feature_size):
        for j in range(i+1,feature_size):
            x = samples[:,i]# 获取机构i的时间序列
            y = samples[:,j]# 获取机构j的时间序列
            # 高斯核函数（映射到高维空间）
            Kx = np.expand_dims(x,0) - np.expand_dims(x,1)# 计算x的差异矩阵
            dist_sq_x=np.sum(Kx**2,axis=1)
            sigma_sq_x=np.median(dist_sq_x)
            Kx = np.exp(-Kx**2/(2*sigma_sq_x))# 应用高斯核函数
            Ky = np.expand_dims(y,0) - np.expand_dims(y,1)# 计算y的差异矩阵
            dist_sq_y=np.sum(Ky**2,axis=1)
            sigma_sq_y=np.median(dist_sq_y)
            Ky = np.exp(-Ky**2/(2*sigma_sq_y))# 应用高斯核函数

            # Tanh核函数（注释掉的备选核函数）
            # Kx=np.expand_dims(x,0)*np.expand_dims(x,1)
            # Kx=np.tanh(Kx)
            # Ky=np.expand_dims(y,0)*np.expand_dims(y,1)
            # Ky=np.tanh(Ky)
            xy_hsic = hsic(Kx,Ky)# 计算x和y的HSIC值
            result.append(xy_hsic)# 将HSIC值存入结果列表
    # 生成结果文件名称
    file_name = folder + 'hsic_first_order_' + '_'.join(sample_type.split('_')[1:])
    # 将结果写入文本文件（以逗号分隔）
    np.savetxt(file_name,result,delimiter=',')
    return result# 返回一阶HSIC计算结果

# 生成Gumbel分布样本（用于Gumbel-Softmax采样）
def sample_gumbel(shape, eps=1e-20): 
    # 生成[0,1)区间的均匀分布随机数
    U = tf.random_uniform(shape, minval=0, maxval=1, dtype=tf.float64)
    # 基于均匀分布生成Gumbel噪声（Gumbel分布的采样公式）
    return -tf.log(-tf.log(U + eps) + eps)

# 生成Gumbel-Softmax样本（将Gumbel噪声加入logits后进行softmax，用于离散变量的近似采样）
def gumbel_softmax_sample(logits, temperature): 
    # logits除以温度参数（控制分布的离散程度），加上Gumbel噪声
    y = logits/temperature + sample_gumbel(tf.shape(logits))
    return tf.nn.softmax(y)# 应用softmax得到近似的离散分布

# 定义Gumbel-Softmax的梯度计算（硬采样模式下保留梯度）
def gumbel_softmax(logits, temperature, hard=True):
    y = gumbel_softmax_sample(logits, temperature)# 生成Gumbel-Softmax样本
    if hard:
        k = tf.shape(logits)[-1]# 获取类别数量
        # 硬采样：将概率最大的位置设为1，其余为0（模拟离散选择）
        y_hard = tf.cast(tf.equal(y, tf.reduce_max(y, 1, keepdims=True)), y.dtype)
        # 停止硬采样的梯度传播，保留软采样的梯度（确保反向传播有效）
        y = tf.stop_gradient(y_hard - y) + y
    return y

# OT算法的优化阶段（基于一阶HSIC选择初始边）
def optimal_component(first_order_samples):
    sess = tf.InteractiveSession()
    Node = int(first_order_samples[0])
    
    # 提取一阶HSIC值并重塑为向量
    first_order_vector = first_order_samples[1:].reshape(1, -1)
    N = int(Node * (Node - 1) / 2)  # 边的总数
    
    # 将一阶HSIC向量转换为邻接矩阵形式（对称矩阵）
    A_matrix = np.zeros((Node, Node))
    idx = 0
    for i in range(Node):
        for j in range(i + 1, Node):
            A_matrix[i, j] = first_order_vector[0, idx]
            A_matrix[j, i] = first_order_vector[0, idx]  # 对称矩阵
            idx += 1
    
    # 定义选择矩阵W（Node×Node）
    tau = tf.placeholder(tf.float64, shape=[])
    initial_gumbel = tf.Variable(tf.truncated_normal((Node, Node), dtype=tf.float64))
    
    # Gumbel-Softmax采样，每行选择一个边
    W_sample = gumbel_softmax(logits=initial_gumbel, temperature=tau, hard=True)
    
    # 论文公式(12): min_W -L(W) = ∥(1-W)A∥₂² - λ∥W∥₂
    # 重塑A_matrix为TensorFlow常量
    A_tf = tf.constant(A_matrix, dtype=tf.float64)
    
    # 计算 (1-W)⊙A，其中⊙表示逐元素相乘
    element_wise_product = tf.multiply((1 - W_sample), A_tf)
    
    # 计算 Frobenius 范数 ∥(1-W)A∥₂²
    frobenius_norm = tf.reduce_sum(tf.square(element_wise_product))
    
    # 计算正则化项 ∥W∥₂ (Frobenius范数)
    regularization = tf.sqrt(tf.reduce_sum(tf.square(W_sample)) + 1e-8)
    
    # 论文中的损失函数: -L(W) = -∥(1-W)A∥₂² + λ∥W∥₂
    lambda_reg = 0.01  # 正则化系数
    loss = -frobenius_norm + lambda_reg * regularization
    
    # 优化器
    opt = tf.train.AdamOptimizer(0.001)
    train = opt.minimize(loss)
    sess.run(tf.global_variables_initializer())
    
    # 训练过程
    for I in range(10001):
        train.run(feed_dict={tau: 0.1 / np.log(np.e + I)})
    
    # 获取被选中的边
    selected_edges = np.argmax(initial_gumbel.eval(), axis=1)
    result = np.zeros((Node, Node))
    
    # 构建邻接矩阵
    for i, j in enumerate(selected_edges):
        if i != j:  # 避免自环
            result[i, j] = 1
    
    return result

# OT算法的调优阶段（基于二阶HSIC修正边的选择和方向）
def correction_component(result,node_number,first_order_samples,second_order_samples):
    second_order_size = second_order_samples[0]# 二阶HSIC结果中的组合数量
    second_order_samples = second_order_samples[1:]# 提取二阶HSIC的具体数据（排除第一行的数量）

    # 将一阶HSIC结果重塑为N×N的矩阵（对称矩阵，表示无向边的强度）
    first_order_samples = first_order_samples[1:]# 提取一阶HSIC值（排除第一个元素的节点数）
    # 插入0值（填充对角线及下三角，因为原始数据只存储i<j的边）
    for i in range(node_number):
        first_order_samples = np.insert(first_order_samples,i*node_number,[0]*(i+1),axis=0)
    first_order_samples = np.reshape(first_order_samples,(node_number,node_number))# 重塑为矩阵
    first_order_samples = first_order_samples + first_order_samples.T# 对称化矩阵（确保i,j和j,i值相等）

    # 根据二阶HSIC规则删除不符合条件的边，并标记为-1
    for triple in second_order_samples:
        # 定义两条边：(j,i)和(k,i)（i为单个节点，j和k为节点对）
        edge1 = (int(float(triple[1])),int(triple[0]))
        edge2 = (int(float(triple[2])),int(triple[0]))
        # 确定两条边中一阶HSIC较大的（max_edge）和较小的（min_edge）
        max_edge,min_edge = [edge1,edge2] if first_order_samples[edge1] > first_order_samples[edge2] else [edge2,edge1]
        value = float(triple[3])# 二阶HSIC值

        # 若较小边的一阶HSIC大于二阶HSIC，且两条边均被选中，则删除这两条边（标记为-1）
        if first_order_samples[min_edge]>value and result[max_edge]+result[min_edge] == 2:
            result[min_edge] = -1
            result[max_edge] = -1
        # 若较大边的一阶HSIC大于二阶HSIC、较小边的一阶HSIC小于二阶HSIC，且较大边被选中，且该边不是节点j的最大强度边，则删除较大边
        if first_order_samples[max_edge]>value and first_order_samples[min_edge]<value \
                and result[max_edge] == 1 \
                and first_order_samples[max_edge]!=max(first_order_samples[max_edge[1],:]):
                    # pdb.set_trace()# 调试断点（注释掉）
                    result[max_edge] = -1

    # 根据二阶HSIC规则添加符合条件的边（包括恢复部分被删除的边）
    for triple in second_order_samples:
        edge1 = (int(triple[1]),triple[0])# 边(j,i)
        edge2 = (int(triple[2]),triple[0])# 边(k,i)
        # 确定max_edge和min_edge（同上述逻辑）
        max_edge,min_edge = [edge1,edge2] if first_order_samples[edge1] > first_order_samples[edge2] else [edge2,edge1]
        value = triple[3]# 二阶HSIC值

        # 若较大边的一阶HSIC小于二阶HSIC，且两条边当前未被选中（或被标记为删除），则选中这两条边
        if first_order_samples[max_edge]<value \
           and (result[edge1] + result[edge2] <= 0):
               result[edge1] = 1
               result[edge2] = 1

    result[result == -1] = 0# 将标记为-1的边正式设为0（删除）
    # 标记双向边（i,j和j,i均为1的边，需要确定方向）
    repeat_edges = []
    for i in range(result.shape[0]):
        for j in range(i+1,result.shape[1]):
            if result[i,j] == result[j,i] and result[i,j] == 1:
                repeat_edges.append((i,j))# 记录双向边
    
    # 基于二阶HSIC规则为双向边确定方向（选择更符合条件的单向边）
    # 将二阶HSIC数据转换为数组，前3列转为整数（节点索引）
    edge_triples = np.array(second_order_samples)[:,:3].astype(float).astype(int)
    second_order_samples = np.array(second_order_samples)
    second_order_samples[:,:3] = edge_triples# 更新二阶HSIC数据的节点索引为整数
    for repeat_edge in repeat_edges:
        # 提取与当前双向边相关的二阶HSIC数据
        edge_triples = second_order_samples[second_order_samples[:,0]==repeat_edge[0]]
        triple_result = edge_triples[edge_triples[:,1] == repeat_edge[1]]
        triple_result = np.r_[triple_result,edge_triples[edge_triples[:,2] == repeat_edge[1]]]
        edge_triples = second_order_samples[second_order_samples[:,0]==repeat_edge[1]]
        triple_result = np.r_[triple_result,edge_triples[edge_triples[:,1] == repeat_edge[0]]]
        triple_result = np.r_[triple_result,edge_triples[edge_triples[:,2] == repeat_edge[0]]]
        # 选择二阶HSIC值最大的三元组，确定边的方向
        selected_edge = triple_result[np.where(triple_result == max(triple_result[:,3]))[0]][0]
        if selected_edge[0] == repeat_edge[0]:
            # 若最大HSIC对应的节点是i，则删除(i,j)边，保留(j,i)边
            result[(int(repeat_edge[0]),int(repeat_edge[1]))] = 0
        else:
            # 否则删除(j,i)边，保留(i,j)边
            result[(int(repeat_edge[1]),int(repeat_edge[0]))] = 0
    return result# 返回调优后的邻接矩阵（有向边）


    # 最终检查是否还有环
    G_final = nx.DiGraph(result)
    final_cycles = list(nx.simple_cycles(G_final))
    if not final_cycles:
        print("去环完成：网络现在是无环的")
    else:
        print(f"警告：去环后仍然存在 {len(final_cycles)} 个环")
    
    return result

if __name__ == '__main__':
    # 实验参数设置
    N = [30]  # 节点数量：30家机构
    edges = [29]  # 边数量：29条边
    
    # 数据生成类型
    path_type = ['real_data']  # 使用真实MES数据
    
    for i in range(1, 2):  # 只运行一次实验
        folder = 'E:/Python/TEST/'  # 实验数据文件夹路径
        
        for selected_type in path_type:
            for node_number, edge_number in zip(N, edges):
                # 使用真实的MES数据文件
                sample_path = 'real_data.csv'  # 替换为你的真实MES数据文件
                
                # 从csv文件加载样本数据
                samples = np.loadtxt(folder + sample_path, dtype='float', delimiter=',') 
                nodes = samples.shape[1]  # 确认节点数量
                
                # 计算一阶HSIC
                hsic_first_order = np.array(hsic_first_order_fun(samples, sample_path, folder))
                
                # 计算二阶HSIC
                hsic_second_order = hsic_second_order_fun(samples, sample_path, folder)
                
                # 运行OT算法的优化阶段
                result = optimal_component(hsic_first_order)
                
                # 运行调优阶段，得到原始DAG（OT算法的最终输出）
                original_dag = correction_component(result, node_number, hsic_first_order, hsic_second_order)
                
                print(f"原始DAG边数: {np.sum(original_dag)}")
                
                # === 边的硬控制：在原始DAG基础上进行处理 ===
                # 将一阶HSIC结果重塑为对称矩阵
                first_order_values = hsic_first_order[1:]  # 提取一阶HSIC值
                for i in range(node_number):
                    first_order_values = np.insert(first_order_values, i * node_number, [0] * (i + 1), axis=0)
                hsic_matrix = np.reshape(first_order_values, (node_number, node_number))
                hsic_matrix = hsic_matrix + hsic_matrix.T  # 对称化
                
                # 创建硬控制后的DAG（初始化为原始DAG的副本）
                hard_controlled_dag = original_dag.copy()
                
                # 对于每个节点（作为子节点），检查其父节点
                for child in range(node_number):
                    # 找出当前节点的所有父节点
                    parents = []
                    for parent in range(node_number):
                        if original_dag[parent, child] == 1:  # 在原始DAG中存在从parent到child的边
                            parents.append((parent, hsic_matrix[parent, child]))
                    
                    # 如果有多个父节点，只保留HSIC值最大的那个，删除其他
                    if len(parents) > 1:
                        # 按HSIC值降序排序
                        parents.sort(key=lambda x: x[1], reverse=True)
                        # 只保留HSIC值最大的父节点
                        best_parent = parents[0][0]
                        # 删除其他父节点的边
                        for parent, _ in parents[1:]:
                            hard_controlled_dag[parent, child] = 0
                        print(f"节点{child}: 保留父节点{best_parent}(HSIC={parents[0][1]:.6f}), 删除其他{len(parents)-1}个父节点")
                
                # === 检查是否有环 ===
                def has_cycle(adj_matrix):
                    """检查有向图是否有环"""
                    n = adj_matrix.shape[0]
                    visited = [0] * n  # 0: 未访问, 1: 访问中, 2: 已访问
                    
                    def dfs(node):
                        visited[node] = 1  # 标记为访问中
                        for neighbor in range(n):
                            if adj_matrix[node, neighbor] == 1:
                                if visited[neighbor] == 1:  # 遇到访问中的节点，说明有环
                                    return True
                                elif visited[neighbor] == 0 and dfs(neighbor):
                                    return True
                        visited[node] = 2  # 标记为已访问
                        return False
                    
                    for i in range(n):
                        if visited[i] == 0:
                            if dfs(i):
                                return True
                    return False
                
                # 检查硬控制后的DAG是否有环
                if has_cycle(hard_controlled_dag):
                    print("警告: 硬控制后的图存在环!")
                else:
                    print("硬控制后的图是无环的DAG")
                
                # 保存结果
                np.savetxt(folder + 'original_dag.csv', original_dag, delimiter=',')
                np.savetxt(folder + 'hard_controlled_dag.csv', hard_controlled_dag, delimiter=',')
                
                # 输出统计信息
                original_edges = np.sum(original_dag)
                controlled_edges = np.sum(hard_controlled_dag)
                
                print(f"\n=== 结果统计 ===")
                print(f"节点数量: {node_number}")
                print(f"原始DAG边数: {int(original_edges)}")
                print(f"硬控制后DAG边数: {int(controlled_edges)}")
                print(f"删除的边数: {int(original_edges - controlled_edges)}")
                
                # 计算源节点数量（没有父节点的节点）
                source_nodes = 0
                for node in range(node_number):
                    if np.sum(hard_controlled_dag[:, node]) == 0:  # 没有入边
                        source_nodes += 1
                
                print(f"源节点数量: {source_nodes}")
