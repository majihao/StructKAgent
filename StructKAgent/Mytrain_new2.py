import torch
from torch_geometric.data import DataLoader
from Agent_Retriever_new import AgentNet
from torch_geometric.data import Data, Dataset
import torch.optim as optim
from torch_geometric.data import Data
import os
from tqdm import tqdm
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.model_selection import KFold
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CyclicLR
import numpy as np

import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--device', type=str, default='cuda:1', help='指定运行设备 (cpu 或 cuda)')
args=parser.parse_args()


def hinge_loss(logits, labels,embeddings,query):
    
    Masks=torch.Tensor(labels).bool()    
    Tsample = torch.squeeze(logits[Masks])     
    mean_Tsample=Tsample.mean()    
       
   
    inverted_Masks = ~Masks 
    Fsample = torch.squeeze(logits[inverted_Masks])
    mean_Fsample=Fsample.mean()
    
    loss = torch.clamp(1 + mean_Tsample - mean_Fsample, min=0)      
    
    return loss

class AdaptiveCombinedLoss2(nn.Module):
    def __init__(self, base_pos_weight=5.0, fp_penalty=0.1, fn_penalty=1.0, contrastive_margin=0.5, device=args.device):
        super().__init__()
        self.base_pos_weight = base_pos_weight
        self.fp_penalty = fp_penalty
        self.fn_penalty = fn_penalty
        self.device = device
        self.contrastive_margin = contrastive_margin
        
    def forward(self, logits, labels, embeddings, query):
        Masks=torch.Tensor(labels).bool()    
        Tsample = torch.squeeze(logits[Masks])     
        mean_Tsample=Tsample.mean()    
       
   
        inverted_Masks = ~Masks 
        Fsample = torch.squeeze(logits[inverted_Masks])
        mean_Fsample=Fsample.mean()
    
        loss = torch.clamp(1 + mean_Tsample - mean_Fsample, min=0)      
    
        return loss


class AdaptiveCombinedLoss(nn.Module):
    def __init__(self, base_pos_weight=5.0, fp_penalty=0.1, fn_penalty=1.0, contrastive_margin=0.5, device=args.device):
        super().__init__()
        self.base_pos_weight = base_pos_weight
        self.fp_penalty = fp_penalty
        self.fn_penalty = fn_penalty
        self.device = device
        self.contrastive_margin = contrastive_margin
        
    def forward(self, inputs, targets, embeddings, query):
        inputs = inputs.squeeze()
        targets = targets.float()

        hard_neg_global_indices = torch.tensor([], dtype=torch.long, device=self.device) 
      
        with torch.no_grad():
            # 计算相似度（保持原逻辑）
            similarity = F.cosine_similarity(embeddings, query.expand_as(embeddings), dim=-1)

            # 动态确定负采样数量：仅从真实负类中采样
            pos_mask = (targets == 1)  # 正样本掩码
            neg_mask = (targets == 0)  # 真实负类掩码

            # 保证至少有一个负样本
            if neg_mask.sum() == 0:
                contrastive_loss = torch.tensor(0.0, device=self.device)
            else:
                # 从真实负类中选择相似度最低的作为困难负样本
                neg_similarity = similarity[neg_mask]
                neg_sample_num = min(2 * pos_mask.sum().int(), len(neg_similarity))
                _, hard_neg_indices = torch.topk(-neg_similarity, k=neg_sample_num)
                hard_neg_global_indices = torch.where(neg_mask)[0][hard_neg_indices]

                # 构建对比标签（正样本=1，困难负样本=-1，其他=0）
                contrastive_labels = torch.zeros_like(targets)
                contrastive_labels[pos_mask] = 1  # 正样本
                contrastive_labels[hard_neg_global_indices] = -1  # 困难负样本

        # === 动态加权交叉熵 === #
        pos_ratio = targets.mean()
        dynamic_pos_weight = self.base_pos_weight * (1 / (pos_ratio + 1e-6))
        
        ce_loss = F.binary_cross_entropy_with_logits(
            inputs, targets,
            pos_weight=torch.tensor([dynamic_pos_weight], device=self.device)
        )

        # === 对比损失 === #  !!! 新增对比损失项
        pos_sim = similarity[pos_mask]
        hard_neg_sim = similarity[hard_neg_global_indices]

        if len(pos_sim) > 0 and len(hard_neg_sim) > 0:
            # 更稳定的对比损失公式
            contrastive_loss = F.relu(
                self.contrastive_margin - (pos_sim.mean() - hard_neg_sim.mean())
            ).mean()
        else:
            contrastive_loss = torch.tensor(0.0, device=self.device)

        # 动态focal_loss
        probs = torch.sigmoid(inputs)
        pt = torch.where(targets == 1, probs, 1 - probs)
        focal_loss = -((1 - pt) ** (2 + 10*pos_ratio)) * torch.log(pt + 1e-6)
        
        # 对称惩罚项
        try:
            _, index = torch.topk(probs, k=2)
            marked_tensor = torch.zeros_like(probs)
            marked_tensor[index] =1
            preds = marked_tensor.int()
        except RuntimeError:
            _, index = torch.topk(probs, k=1)
            marked_tensor = torch.zeros_like(probs)
            marked_tensor[index] =1
            preds = marked_tensor.int()
        fp = (preds == 1) & (targets == 0)   # 把0预测为1
        fn = (preds == 0) & (targets == 1)   # 把1预测为0
        penalty = self.fp_penalty * fp.float().mean() + self.fn_penalty * fn.float().mean()
        
        return ce_loss + 0.5*focal_loss.mean() + penalty + 0.3*contrastive_loss

class GraphDataset(Dataset):
    def __init__(self, root_dir):
        super(GraphDataset, self).__init__()
        self.root_dir = root_dir
        # self.file_list = [f for f in os.listdir(root_dir) if f.endswith('.pt')]
        self.file_list = sorted([f for f in os.listdir(root_dir) if f.endswith(".pt")],
                               key=lambda x: int(x.split("_")[-1].split(".")[0]))
        self.weights = self._calculate_weights()

    def len(self):
        return len(self.file_list)

    def _calculate_weights(self):
        label_counts = torch.zeros(2)
        for f in self.file_list:
            data = torch.load(os.path.join(self.root_dir, f))
            label_counts += torch.bincount(data['ally'], minlength=2)
        return 1.0 / (label_counts + 1e-6)
    
    def get(self, idx):
        data = torch.load(os.path.join(self.root_dir, self.file_list[idx]))
        return Data(
            x=data['allx'],     # 节点特征 [num_nodes, num_features]
            adj=data['graph'],    # 邻接矩阵 [num_node, num_node]
            edge_attr=data['edge_attr'],    # 边特征 [num_edges, edge_dim]
            y=data['ally'],             # 节点标签 [num_nodes]
            query=data['query_features']     # 外部节点特征 [1, query_dim]
        )

def calculate_metrics(preds, targets):
    tp = ((preds == 1) & (targets == 1)).sum().item()
    fp = ((preds == 1) & (targets == 0)).sum().item()
    tn = ((preds == 0) & (targets == 0)).sum().item()
    fn = ((preds == 0) & (targets == 1)).sum().item()
    
    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-6)
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': (tp, fp, tn, fn)
    }


def train(model, device, loader, optimizer, criterion):
    model.train()
    total_loss = 0
    metrics = {'tp':0, 'fp':0, 'tn':0, 'fn':0}

    # 使用整个数据集训练
    for batch in tqdm(loader, desc="Training"):
        batch = batch.to(device)
        # 清零梯度
        optimizer.zero_grad()
        # 前向传播
        output = model(x=batch.x, edge_feat=batch.edge_attr, external_node_feat=batch.query, adj=batch.adj)
    
        # 动态调整分类阈值
        probs = torch.sigmoid(output).squeeze()
        try:
            _, index = torch.topk(probs, k=2)
            marked_tensor = torch.zeros_like(probs)
            marked_tensor[index] =1
            preds = marked_tensor.int()
        except RuntimeError:
            _, index = torch.topk(probs, k=1)
            marked_tensor = torch.zeros_like(probs)
            marked_tensor[index] =1
            preds = marked_tensor.int()
        
        # 计算损失和准确率
        embeddings = batch.x
        query = batch.query
        loss = criterion(output, batch.y, embeddings, query)

        # 反向传播
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # 梯度裁剪
        optimizer.step()

        # 统计指标
        total_loss += loss.item() * batch.num_graphs
        m = calculate_metrics(preds, batch.y)
        metrics['tp'] += m['confusion_matrix'][0]
        metrics['fp'] += m['confusion_matrix'][1]
        metrics['tn'] += m['confusion_matrix'][2]
        metrics['fn'] += m['confusion_matrix'][3]

    # 计算综合指标
    precision = metrics['tp'] / (metrics['tp'] + metrics['fp'] + 1e-6)
    recall = metrics['tp'] / (metrics['tp'] + metrics['fn'] + 1e-6)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-6)
    acc = (metrics['tp'] + metrics['tn'])/ (metrics['tp'] + metrics['tn']+ metrics['fp'] + metrics['fn']+ 1e-6)
    specificity = metrics['tn'] / (metrics['tn'] + metrics['fp'] + 1e-6)
    
    return total_loss / len(loader.dataset), f1, precision, recall, acc, specificity


def evaluate(model, device, loader, criterion):
    model.eval()
    total_loss = 0
    metrics = {'tp':0, 'fp':0, 'tn':0, 'fn':0}
    with torch.no_grad():
        for data in tqdm(loader, desc="Evaluating"):
            data = data.to(device)
            out = model(x=data.x, edge_feat=data.edge_attr, external_node_feat=data.query, adj=data.adj)
        
            # 动态调整分类阈值
            probs = torch.sigmoid(out).squeeze()
            try:
                _, index = torch.topk(probs, k=2)
                marked_tensor = torch.zeros_like(probs)
                marked_tensor[index] =1
                preds = marked_tensor.int()
            except RuntimeError:
                _, index = torch.topk(probs, k=1)
                marked_tensor = torch.zeros_like(probs)
                marked_tensor[index] =1
                preds = marked_tensor.int()

            embeddings = data.x
            query = data.query
            loss = criterion(out, data.y, embeddings, query)
            
            total_loss += loss.item() * data.num_graphs
            m = calculate_metrics(preds, data.y)
            metrics['tp'] += m['confusion_matrix'][0]
            metrics['fp'] += m['confusion_matrix'][1]
            metrics['tn'] += m['confusion_matrix'][2]
            metrics['fn'] += m['confusion_matrix'][3]

    precision = metrics['tp'] / (metrics['tp'] + metrics['fp'] + 1e-6)
    recall = metrics['tp'] / (metrics['tp'] + metrics['fn'] + 1e-6)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-6)
    acc = (metrics['tp'] + metrics['tn'])/ (metrics['tp'] + metrics['tn']+ metrics['fp'] + metrics['fn']+ 1e-6)
    specificity = metrics['tn'] / (metrics['tn'] + metrics['fp'] + 1e-6)
    
    return total_loss / len(loader.dataset), f1, precision, recall, acc, specificity


if __name__ == '__main__':
     # 设备配置
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    # 加载数据集
    dataset = GraphDataset(root_dir="Data/Output_data")

    # 固定随机种子保证可重复性
    torch.manual_seed(42)
    np.random.seed(42)
    
    # 划分训练测试集 (8:1:1)
    train_dataset = torch.utils.data.Subset(dataset, list(range(0, 25999)))
    val_dataset = torch.utils.data.Subset(dataset, list(range(26000, 27999)))
    test_dataset = torch.utils.data.Subset(dataset, list(range(28000, 28999)))

    # 创建数据加载器（单图模式）
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, pin_memory=True)

    # 计算pos_weight
    pos_count = sum([data.y.sum().item() for data in dataset])
    pos_weight = (len(dataset) - pos_count) / (pos_count + 1e-6)
    
    # model = AgentNet(num_features=dataset.num_node_features, hidden_units=64, num_out_classes=7, dropout=0.5, num_steps=32, num_agents=4, reduce='sum', node_readout=True, use_step_readout_lin=False)
    model = AgentNet(num_features=dataset[0].x.shape[1], hidden_units=768, num_out_classes=1, dropout=0.5, num_steps=32, num_agents=4, reduce='mean', node_readout=True, use_step_readout_lin=False, pos_weight=pos_weight).to(device)
    
    # 参数初始化
    def weights_init(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
    model.apply(weights_init)

    # 组合损失函数
    criterion = AdaptiveCombinedLoss().to(device)
    
    # 优化器配置
    optimizer = optim.AdamW(model.parameters(), lr=0.0001, weight_decay=1e-3)
    scheduler = CyclicLR(optimizer, base_lr=1e-5, max_lr=3e-4, step_size_up=200, cycle_momentum=False)
    
    # 训练参数
    best_f1 = 0.0
    best_recall = 0.0
    save_path = "./Saved_Model2/best_model.pth"
    early_stop_patience = 15
    no_improve_epochs = 0
    log_file = "training_log.txt"
    
    # 训练循环
    for epoch in range(1, 201):
        print(f"\nEpoch {epoch}/200")
        # 训练阶段
        train_loss, train_f1, train_prec, train_rec, train_acc, train_spec = train(model, device, train_loader, optimizer, criterion)
        # 验证阶段
        val_loss, val_f1, val_prec, val_rec, val_acc, val_spec = evaluate(model, device, val_loader, criterion)

        # 更新学习率
        scheduler.step(val_rec)
        
        # 保存最佳模型
        if val_rec > best_recall:
            best_recall = val_rec
            torch.save(model.state_dict(), save_path)
            no_improve_epochs = 0
            log_best_model = (
            f"New best model saved with val recall: {val_rec:.4f}\n"
            )
            with open(log_file, 'a') as f:  
                f.write(log_best_model)
            print(f"New best model saved with val recall: {val_rec:.4f}")
        else:
            no_improve_epochs += 1

        # 早停检测
        if no_improve_epochs >= early_stop_patience:
            
            print(f"No improvement for {early_stop_patience} epochs, early stopping!")
            break
        
        # 构建日志字符串
        log_content = (
            f"\nEpoch {epoch:03d}\n"
            f"Train Loss: {train_loss:.4f} | F1: {train_f1:.4f} | Prec: {train_prec:.4f} | Rec: {train_rec:.4f} | Acc: {train_acc:.4f} | Spec: {train_spec}\n"
            f"Val Loss: {val_loss:.4f} | F1: {val_f1:.4f} | Prec: {val_prec:.4f} | Rec: {val_rec:.4f} | Acc: {val_acc:.4f} | Spec: {val_spec}\n"
        )
        # 新增：写入日志文件
        with open(log_file, 'a') as f:  # 使用追加模式
            f.write(log_content)
        
        # 打印日志
        print(f"\nEpoch {epoch:03d}")
        print(f"Train Loss: {train_loss:.4f} | F1: {train_f1:.4f} | Prec: {train_prec:.4f} | Rec: {train_rec:.4f} | Acc: {train_acc:.4f} | Spec: {train_spec}")
        print(f"Val Loss:   {val_loss:.4f} | F1: {val_f1:.4f} | Prec: {val_prec:.4f} | Rec: {val_rec:.4f} | Acc: {val_acc:.4f} | Spec: {val_spec}")
    
    # 最终测试
    print("\nTesting best model...")
    model.load_state_dict(torch.load(save_path))
    test_loss, test_f1, test_prec, test_rec, test_acc, test_spec = evaluate(model, device, test_loader, criterion)
    # 记录最终测试结果
    final_test_log = (
        "\nFinal Test Results:\n"
        f"F1: {test_f1:.4f} | Precision: {test_prec:.4f} | Recall: {test_rec:.4f} | "
        f"Acc: {test_acc:.4f} | Spec: {test_spec}\n"
    )
    with open(log_file, 'a') as f:
        f.write(final_test_log)

    print(f"\nFinal Test Results:")
    print(f"F1: {test_f1:.4f} | Precision: {test_prec:.4f} | Recall: {test_rec:.4f} | Acc: {test_acc:.4f} | Spec: {test_spec}")
