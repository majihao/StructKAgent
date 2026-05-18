import json
import torch
from torch_geometric.data import Data, Dataset
import os
from Agent_Retriever_new  import  AgentNet
import torch.nn.functional as F

from sklearn.metrics import recall_score
import numpy as np

from tqdm import tqdm

def Edges_None(edges):
    num_nodes = max(max(edge) for edge in edges) + 1
    # 初始化邻接矩阵
    adj_matrix = np.zeros((num_nodes, num_nodes), dtype=int)
    # 填充邻接矩阵
    for src, dst in edges:
        adj_matrix[src, dst] = 1
        adj_matrix[dst, src] = 1      
    return adj_matrix   

def Edges_Have(edges):

    
    # 确定节点数量
    num_nodes = max(max(edge[:2]) for edge in edges) + 1
    # 初始化邻接矩阵
    adj_matrix = np.zeros((num_nodes, num_nodes), dtype=float)
    # 填充邻接矩阵
    for src, dst, weight in edges:
        adj_matrix[src, dst] = weight
        adj_matrix[dst, src] = weight   
    return adj_matrix 


  
# # 读取 JSON 文

def run(data0,model,n):        
    
    x=torch.Tensor(data0['emb'])
    query_emb=torch.Tensor(data0['query_emb'])
    edges_none=data0['conects']
    #print(edges_none) 
    edges_ve=[]
    for i in edges_none:
        edges_ve.append([i[0],i[1],F.cosine_similarity(x[i[0]],x[i[1]],dim=0).float().item()])      

    edges_none=Edges_None(edges_none)
    edges_ve=Edges_Have(edges_ve)

    edge_feat=torch.Tensor(edges_none)
    adj=torch.Tensor(edges_ve)
    #print(adj,edge_feat)

    
    x=x.to('cuda')
    edge_feat=edge_feat.to('cuda')
    query_emb=query_emb.to('cuda') 
    adj=adj.to('cuda') 
    output = model(x=x, edge_feat=edge_feat, external_node_feat=query_emb, adj=adj)

    probs = torch.sigmoid(output).squeeze()
    
    values, indices = torch.topk(probs, k=n)
     
    #print(indices) 
    
    marked_tensor = torch.zeros_like(probs)

    # 将前 5 大的索引对应的值标记为 1
    marked_tensor[indices] = 1
    marked=marked_tensor.int().tolist() 

    y = data0["label"]

    #print(f"数据原始标记为：{y}")
    #print(f"模型预测为：{marked}")
     
    return marked,y 


def run2(query_emb,emb,conects,model,n,device):        
    
    x=torch.Tensor(emb)
    query_emb=torch.Tensor(query_emb)
    edges_none=conects
    #print(edges_none) 
    edges_ve=[]
    for i in edges_none:
        edges_ve.append([i[0],i[1],F.cosine_similarity(x[i[0]],x[i[1]],dim=0).float().item()])      

    edges_none=Edges_None(edges_none)
    edges_ve=Edges_Have(edges_ve)

    edge_feat=torch.Tensor(edges_none)
    adj=torch.Tensor(edges_ve)
    #print(adj,edge_feat)

 
    x=x.to(device)
    edge_feat=edge_feat.to(device)
    query_emb=query_emb.to(device) 
    adj=adj.to(device) 

    output = model(x=x, edge_feat=edge_feat, external_node_feat=query_emb, adj=adj)

    probs = torch.sigmoid(output).squeeze()
    
    values, indices = torch.topk(probs, k=n)
     
    #print(indices) 
    
    marked_tensor = torch.zeros_like(probs)
    # 将前 5 大的索引对应的值标记为 1
    marked_tensor[indices] = 1
    marked=marked_tensor.int().tolist() 
    #print(f"数据原始标记为：{y}")
    #print(f"模型预测为：{marked}")
    return marked





with open('/Hotpot/Relation/train_data13.json', 'r', encoding='utf-8') as f:
    data = json.load(f)


data0=data[2]


x=torch.Tensor(data0['emb'])
#AgentNet(num_features=x.shape[1], hidden_units=768, num_out_classes=1, dropout=0.5, num_steps=32, num_agents=4, reduce='mean', node_readout=True, use_step_readout_lin=False, pos_weight=pos_weight).to(device)
 
print(x.shape[1])  
 
model = AgentNet(num_features=x.shape[1], hidden_units=768, num_out_classes=1, dropout=0.5, num_steps=32, num_agents=4, reduce='mean', node_readout=True, use_step_readout_lin=False).to('cpu')

state_dict = torch.load("./Model/model/Saved_Model2/best_model.pth",
                        map_location='cpu') 

model.load_state_dict(state_dict)
model.to('cuda:0')
#print(run(data0,model,3))

print(run2(data0["query_emb"],data0['emb'],data0['conects'],model,3,'cuda:0'))


#recall=[]
#for i,item in  tqdm(enumerate(data[1:2])):
#    
#    try:      
#        pre,y=run(item,model,3)
#    except RuntimeError:
#        continue
 
#    rec=recall_score(y,pre,pos_label=1)  
#    recall.append(rec)

#recall_average=sum(recall)/len(recall)

#print(recall_average)

 



