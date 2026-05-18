import json
import torch
import os
import spacy
from collections import defaultdict
import glob


# 加载英文核心模型
nlp = spacy.load("en_core_web_sm") 

# 将边列表转化为邻接矩阵
def elist_to_adj(edge_list):
    # 自动计算节点数量（0到最大节点编号）
    max_node = max(max(edge) for edge in edge_list)
    n_nodes = max_node + 1  # 确定节点总数

    # 创建空邻接矩阵（无向图，默认不包含自环）
    adj_matrix = torch.zeros((n_nodes, n_nodes), dtype=torch.float)

    # 处理重复边并填充矩阵（无向图对称填充）
    seen = set()  # 记录已处理过的边
    for u, v in edge_list:
        # 将边标准化为有序元组（避免重复）
        edge = (min(u, v), max(u, v))
        
        if edge not in seen:
            seen.add(edge)
            adj_matrix[u, v] = 1  # 上三角填充
            adj_matrix[v, u] = 1  # 下三角填充（对称）
    # 移除自连接对角线
    adj_matrix.fill_diagonal_(0)
    return adj_matrix

def build_adj_matrix(sentences):
    # 批量处理句子获得文档对象
    docs = list(nlp.pipe(sentences))  # 管道处理优化速度‌:ml-citation{ref="3" data="citationList"}
    
    # 生成词集（过滤空格并小写）
    keyword_sets = [
        {token.text.lower() for token in doc if not token.is_space}
        for doc in docs
    ]

    # 构建倒排索引加速匹配
    inverted_index = defaultdict(set)
    for idx, words in enumerate(keyword_sets):
        for word in words:
            inverted_index[word].add(idx)
    
    n = len(sentences)
    adj_matrix = torch.zeros((n, n), dtype=torch.uint8)

    # GPU并行化顺序连接
    indices = torch.arange(n-1)
    adj_matrix[indices, indices+1] = 1  # 向量化赋值代替循环‌:ml-citation{ref="2" data="citationList"}
    adj_matrix[indices+1, indices] = 1

    # 基于倒排索引的共现检测
    for word, indices in inverted_index.items():
        if len(indices) > 1:
            ids = torch.tensor(list(indices))
            # 使用meshgrid实现矩阵块赋值‌:ml-citation{ref="6" data="citationList"}
            rows, cols = torch.meshgrid(ids, ids, indexing='ij')
            adj_matrix[rows, cols] = 1
    
     # 移除自连接对角线
    adj_matrix.fill_diagonal_(0)
    return adj_matrix

def process_and_save_graphs_torch(input_json, output_dir="Data/Output_data"):
    """
    处理并分图保存数据
    :param input_json: 输入数据（字典列表）
    :param output_dir: 输出目录（默认graph_data）
    :return: 所有图的文件路径列表
    """
    
    os.makedirs(output_dir, exist_ok=True)
    graph_paths = []
    
    for idx, entry in enumerate(input_json):
        # 1. 节点特征矩阵
        allx = torch.tensor(entry["emb"], dtype=torch.float32)  # 所有句子特征
        query_features =  torch.tensor(entry["query_emb"], dtype=torch.float32)  # 查询特征
        features_num = query_features.shape[0]
        
        # 2. 标签矩阵
        ally = torch.tensor(entry["label"], dtype=torch.long)
        
        # 3. 邻接矩阵
        edge_list = entry["conects"]
        adj_matrix = elist_to_adj(edge_list)
        
        # 4. 保存边的权重
        sim_matrix = torch.cosine_similarity(allx.unsqueeze(1), allx.unsqueeze(0), dim=-1)
        # sim_matrix = torch.tensor(cosine_similarity(allx.numpy()), dtype=torch.float32).to(device)
        edge_attr = torch.zeros_like(sim_matrix, dtype=torch.float32)  # 初始化边的权重矩阵（边的权重）
        # 将邻接矩阵作为掩码，构建带权重的边属性矩阵‌
        edge_attr = torch.where(adj_matrix.bool(), sim_matrix, torch.tensor(0.0))
        edge_attr.fill_diagonal_(0)  # 确保节点与自身的权重为0

        # 保存为.pt文件
        graph_path = f"{output_dir}/graph_{idx}.pt"

        torch.save({
            "allx": allx,
            "ally": ally,
            "graph": adj_matrix,
            "edge_attr": edge_attr,
            "query_features": query_features,
            "features_num": features_num
        }, graph_path)
        graph_paths.append(graph_path)
        print(f"graph_{idx}.pt has saved")
    
    return graph_paths

# 示例用法
if __name__ == "__main__":
    # 1. 加载多个原始JSON数据（示例）
    # 获取文件列表（支持通配符）
    if isinstance("/Hotpot/Relation/*.json", str):
        file_paths = sorted(glob.glob("/Hotpot/Relation/*.json"))
    merged_data = []
    for file_path in file_paths:
        with open(file_path) as f:
            file_data = json.load(f)
            merged_data.extend(file_data)

    output_dir="Data/Output_data"
    # 2. 处理并保存所有图
    saved_files = process_and_save_graphs_torch(merged_data, output_dir)
    print("已处理完所有图，并保存完毕")
    
    # # 3. 验证数据加载
    # loaded_graphs = []
    # graph_files = [os.path.join(output_dir, f) for f in os.listdir(output_dir) if f.endswith(".pt")]
    # for file_path in graph_files:
    #     sample_graph_data = torch.load(file_path)
    #     print(f"加载文件: {file_path}")
    #     print("特征矩阵示例:", sample_graph_data["allx"][:2])
    #     print("标签示例:", sample_graph_data["ally"])
    #     print("邻接矩阵示例:", sample_graph_data["graph"])
    #     print("连边权重示例:", sample_graph_data["edge_attr"])
    #     print("query特征:", sample_graph_data["query_features"])
    #     print("特征数量:", sample_graph_data["features_num"])
    #     loaded_graphs.append({
    #         "allx": sample_graph_data["allx"],     # 节点特征矩阵 ‌:ml-citation{ref="1,2" data="citationList"}
    #         "ally": sample_graph_data["ally"],     # 节点标签向量 ‌:ml-citation{ref="1,2" data="citationList"}
    #         "graph": sample_graph_data["graph"],    # 邻接矩阵 ‌:ml-citation{ref="1,2" data="citationList"}
    #         "edge_attr": sample_graph_data["edge_attr"],    # 权重矩阵 ‌:ml-citation{ref="1,2" data="citationList"}
    #         "query_features": sample_graph_data["query_features"],    # 查询特征 ‌:ml-citation{ref="1,2" data="citationList"}
    #         "features_num": sample_graph_data["features_num"]    # 特征数量 ‌:ml-citation{ref="1,2" data="citationList"}
    #     })

