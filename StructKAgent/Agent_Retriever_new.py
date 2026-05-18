import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool
from torch_scatter import scatter_max
from typing import Optional
from torch_scatter import scatter_softmax
import heapq

class AgentNet(nn.Module):
    def __init__(self, num_features, hidden_units, num_out_classes, dropout, num_steps, num_agents, reduce, node_readout, use_step_readout_lin,dim=768,
                 post_ln=True, attn_dropout=0.0, no_time_cond=False, mlp_width_mult=1, activation_function='leaky_relu', negative_slope=0.01, input_mlp=False, random_agent=False,
                 global_agent_pool=False, basic_agent=False, bias_attention=False, visited_decay=0.9, sparse_conv=False, num_edge_features=0, edge_negative_slope=0.2, pos_weight=10.0):
        super(AgentNet, self).__init__()

        self.dim = hidden_units
        self.node_dim = hidden_units * 2
        self.dropout = dropout
        self.num_steps = num_steps
        self.num_agents = num_agents
        self.reduce = reduce
        self.node_readout = node_readout
        self.use_step_readout_lin = use_step_readout_lin
        self.post_ln = post_ln   
        self.attn_dropout = attn_dropout
        self.time_cond = not no_time_cond
        self.activation_function = activation_function
        self.negative_slope = negative_slope
        self.input_mlp = input_mlp
        self.random_agent = random_agent
        self.global_agent_pool = global_agent_pool
        self.basic_agent = basic_agent
        self.bias_attention = bias_attention
        self.visited_decay = visited_decay
        self.sparse_conv = sparse_conv
        self.num_edge_features = num_edge_features
        self.edge_negative_slope = edge_negative_slope
        self.num_out_classes = num_out_classes
        self.device = "cuda:1"
        # 新增动态探索参数
        self.min_explore = 0.05  # 最小探索概率
        self.max_explore = 0.5   # 最大探索概率
        self.visited_decay = 0.95  # 访问衰减系数
        self.diversity_coeff = 0.1  # 群体多样性系数
        # 新增历史记录模块
        self.register_buffer('visit_counts', None)
        self.register_buffer('last_visit', None)
        # 修改后的agent初始化
        self.agent_types = nn.Parameter(torch.randn(num_agents, self.dim))  # 学习不同agent的偏好
        # 记录当前步骤
        self.current_step = 0
        
        # 温度缩放参数
        self.temperature = nn.Parameter(torch.ones(1) * 1.0)
        # 将正样本权重pos_weight作为持久化的非可训练参数存储在模块中，用于后续计算损失时调整正样本的权重
        self.register_buffer('pos_weight', torch.tensor([pos_weight]))

        # Activation function
        if self.activation_function == 'gelu':
            activation = nn.GELU()
        elif self.activation_function == 'relu':
            activation = nn.ReLU()
        else:
            activation = nn.LeakyReLU(negative_slope=self.negative_slope)

        # Input projection，用于将外部特征维度转化为与内部使用维度相同
        if self.input_mlp:
            #self.input_proj = nn.Sequential(nn.Linear(num_features, self.dim*2), activation, nn.Linear(self.dim*2, self.dim))
            self.input_proj = nn.Sequential(nn.Linear(num_features, self.dim))

        else:
            self.input_proj = nn.Sequential(nn.Identity())

        # 定义 LayerNorm 层，或者如果不使用 LayerNorm 就是 Identity 层
        if self.post_ln:
            self.agent_ln = nn.LayerNorm(self.dim)
            self.node_ln = nn.LayerNorm(self.dim)  # 如果使用 LayerNorm
            self.conv_ln = nn.LayerNorm(self.dim)
        else:
            self.agent_ln = nn.Identity()
            self.node_ln = nn.Identity()  # 否则直接使用 Identity，不做额外处理
            self.conv_ln = nn.Identity()
            
        # Layers for agent-node interactions
        self.agent_node_edge_lin = None
        if num_edge_features > 0:
            self.agent_node_ln = nn.Sequential(
                (nn.Identity() if self.post_ln else nn.LayerNorm(self.dim + num_edge_features)),
                nn.Linear(self.dim + num_edge_features, self.dim),
                nn.LeakyReLU(self.edge_negative_slope) if self.edge_negative_slope > 0 else nn.ReLU()
            )
        else:
            self.agent_node_ln = nn.Identity()
        
        # Message passing layer for nodes and agents
        self.message_val = nn.Sequential(
            (nn.Identity() if self.post_ln else nn.LayerNorm(self.dim + num_edge_features)),
            nn.Linear(self.dim + num_edge_features, self.dim),
            nn.LeakyReLU(self.edge_negative_slope) if self.edge_negative_slope > 0 else nn.ReLU()
        )

        # MLP for convolutional operations
        self.conv_mlp = nn.Sequential(
            (nn.Identity() if self.post_ln else nn.LayerNorm(self.dim * 2)),
            nn.Linear(self.dim * 2, self.dim * 2 * mlp_width_mult),
            activation,
            nn.Dropout(self.dropout),
            nn.Linear(self.dim * 2 * mlp_width_mult, self.dim),
            nn.Dropout(self.dropout)
        )

        # MLP for node updates
        self.node_mlp = nn.Sequential(
            (nn.Identity() if self.post_ln else nn.LayerNorm(self.dim * 2)),
            nn.Linear(self.dim * 2, self.dim * 2 * mlp_width_mult),
            activation,
            nn.Dropout(self.dropout),
            nn.Linear(self.dim * 2 * mlp_width_mult, self.dim),
            nn.Dropout(self.dropout)
        )

        # MLP for agent updates
        self.agent_mlp = nn.Sequential(
            (nn.Identity() if self.post_ln else nn.LayerNorm(self.dim * 2 + num_edge_features)),
            nn.Linear(self.dim * 2 + num_edge_features, self.dim * 2 * mlp_width_mult),
            activation,
            nn.Dropout(self.dropout),
            nn.Linear(self.dim * 2 * mlp_width_mult, self.dim),
            nn.Dropout(self.dropout)
        )

        # 定义连边特征的门控权重生成器，平衡多源特征交互关系
        self.edge_gate = nn.Sequential(  
            nn.Linear(self.dim * 2 + 1, self.dim * 2),  
            nn.Sigmoid()  
        )

        self.nei_weight=nn.Parameter(torch.randn(self.dim,self.dim)) 
        # Final readout layer

        self.final_mlp = nn.Sequential(
            nn.Linear(self.dim, self.dim * 2),
            nn.LeakyReLU(negative_slope=0.1),
            nn.Dropout(dropout/2),
            nn.Linear(self.dim * 2, num_out_classes)
        )

    def reset_history(self, num_nodes):
        """重置访问历史记录"""
        # 表示每个代理访问每个节点的累计次数（初始为0）‌
        self.visit_counts = torch.zeros((self.num_agents, num_nodes), device=self.device)
        # 表示每个代理最后一次访问每个节点的时间步（初始为-1，表示未访问）‌
        self.last_visit = -torch.ones((self.num_agents, num_nodes), device=self.device)

    def update_history(self, agent_pos):
        """更新访问历史"""
        step = self.current_step
        mask = torch.zeros_like(self.visit_counts)
        for i in range(self.num_agents):
            mask[i, agent_pos[i]] = 1
        self.visit_counts = self.visit_counts * self.visited_decay + mask
        self.last_visit = torch.where(mask.bool(), step, self.last_visit)

    def get_diversity_bonus(self, agent_pos, num_nodes, neighbor_ids):
        """计算群体多样性奖励
        agent_pos: [num_agents]
        neighbor_ids: [num_edges]
        """
        # 初始化每个节点被访问的次数
        pos_counts = torch.zeros(num_nodes, device=self.device)   # [num_nodes]
        # scatter_add_累加计数，统计节点被访问次数
        pos_counts.scatter_add_(0, agent_pos, torch.ones_like(agent_pos).float())  # [num_nodes]
        return 1.0 / (1 + pos_counts[neighbor_ids])  # 计算agent所在节点的奖励，节点访问次数越少奖励越高, [num_edges]
    
    def compute_attention(self, node_emb, agent_pos, agent_neighbor_indices, edge_feat, external_node_feat, agent_row_idx):
        """
        计算代理与节点之间的注意力分数。
        
        agent_emb: 当前代理的嵌入 (tensor of shape [num_agents, dim])
        node_emb: 当前节点的嵌入 (tensor of shape [num_nodes, dim])
        agent_neighbour: 代理的邻居节点索引 (tensor of shape [2, num_edges])
        edge_feat: 边的特征 (optional, tensor of shape [num_nodes, num_nodes])
        
        return: 代理与节点之间的注意力分数 (tensor of shape [num_agents, num_nodes])
        """
        # 获取代理与其邻居节点之间的关系
        agent_ids = agent_neighbor_indices[:, 0]  # 获取agent的索引
        neighbor_ids = agent_neighbor_indices[:, 1]  # 获取邻居节点的索引
        num_agents = len(agent_pos)

        # 动态掩码生成
        agent_mask = (agent_ids.view(1,-1) == agent_pos.view(-1,1))  # [num_agents, num_edges]
        max_neighbors = (agent_mask.sum(dim=1)).max()   # max_neighbors就是num_edges

        # 统一填充邻居索引（解决索引错误）
        padded_neighbors = torch.full((num_agents, max_neighbors), -1, device=self.device)
        for i in range(num_agents):
            valid = agent_neighbor_indices[:,1][agent_mask[i]][:max_neighbors]
            padded_neighbors[i, :len(valid)] = valid
        
        # 构建分组特征矩阵 [num_agents, max_neighbors, dim]
        node_features_grouped = node_emb[padded_neighbors.clamp(min=0)]  # [num_agents, max_neighbors, dim]
        node_features_grouped = F.normalize(node_features_grouped, p=2, dim=-1)

        # 计算缩放点积注意力
        # 计算外部节点与邻居节点的相似度
        dim = node_emb.size(-1)
        external_node_feat = external_node_feat.expand(num_agents, -1)   # 扩展至[num_agents, dim]
        external_feat = external_node_feat.unsqueeze(1)  # [num_agents,1,dim]
        similarity = torch.matmul(external_feat, node_features_grouped.transpose(1,2))   # 点积
        similarity /= dim**0.5  # 缩放因子
        # 添加多样性奖励
        raw_diversity = self.get_diversity_bonus(agent_pos, node_emb.size(0), neighbor_ids)
        padded_diversity = torch.zeros(num_agents, max_neighbors, device=self.device)
        for i in range(num_agents):
            valid_edge_indices = torch.where(agent_mask[i])[0]  # shape=[num_valid]
            num_valid = len(valid_edge_indices)
            dv_i = raw_diversity[valid_edge_indices]  # shape=[num_valid]
            padded_diversity[i, :num_valid] = dv_i
        diversity_bonus = self.diversity_coeff * padded_diversity
        similarity += diversity_bonus.unsqueeze(1)
        # 添加历史惩罚
        hp = 0.2 * self.visit_counts[agent_row_idx, neighbor_ids]
        padded_hp = torch.zeros(num_agents, max_neighbors, device=self.device)
        for i in range(num_agents):
            valid_edge_indices = torch.where(agent_mask[i])[0]
            hp_i = hp[valid_edge_indices]              # [num_valid]
            padded_hp[i, :len(hp_i)] = hp_i
        history_penalty = padded_hp
        similarity -= history_penalty.unsqueeze(1)
        # 时间衰减补偿
        tsl = (self.current_step - self.last_visit[agent_row_idx, neighbor_ids]) / self.num_steps
        padded_tsl = torch.zeros(num_agents, max_neighbors, device=self.device)
        for i in range(num_agents):
            valid_edge_indices = torch.where(agent_mask[i])[0]
            tsl_i = tsl[valid_edge_indices]
            padded_tsl[i, :len(tsl_i)] = tsl_i
        time_since_last = padded_tsl
        similarity += 0.1 * torch.exp(-time_since_last).unsqueeze(1)


        # 如果提供了边特征，可以将其与相似度结合(利用门控机制)
        if edge_feat is not None: 
            edge_weights_grouped = torch.zeros(num_agents, max_neighbors, device=self.device)
            for i in range(num_agents):
                mask_i = agent_mask[i]
                edge_weights_grouped[i, :mask_i.sum()] = edge_feat[agent_ids[mask_i], neighbor_ids[mask_i]]  
            gate = torch.sigmoid(edge_weights_grouped.unsqueeze(1))  # [num_agents,1,max_neighbors]
            similarity = gate * similarity + (1-gate) * edge_weights_grouped.unsqueeze(1)
        
        # 分组带掩码的 Scatter Softmax
        valid_mask = (padded_neighbors != -1).flatten()
        flat_sim = similarity.view(-1) * valid_mask.float()  # 置零无效位置
        group_idx = torch.repeat_interleave(torch.arange(num_agents, device=self.device), max_neighbors)
        scores = scatter_softmax(flat_sim, group_idx).view_as(similarity) * valid_mask.view_as(similarity)

        # 生成注意力矩阵
        attention_scores = torch.zeros(num_agents, node_emb.size(0), device=self.device)
        row_idx = torch.arange(num_agents, device=self.device)[:, None].expand(-1, max_neighbors).flatten()
        col_idx = padded_neighbors.flatten()
        valid_mask = col_idx >= 0
        attention_scores[row_idx[valid_mask], col_idx[valid_mask]] = scores.flatten()[valid_mask]
            
        return attention_scores

    def compute_node_update(self, agent_pos, node_emb, active_nodes, agent_emb, edge_feat):
        """
        计算节点嵌入的更新。
        
        node_emb: 当前节点的嵌入 (tensor of shape [num_nodes, dim])
        active_nodes: agent准备移动的节点(需要更新的节点的索引) (tensor of shape [num_active_nodes])
        agent_node: 代理与节点的关系 (tensor of shape [2, num_agents])
        agent_emb: 当前代理的嵌入 (tensor of shape [num_agents, dim])
        edge_feat: 边的特征 (optional, tensor of shape [num_nodes, num_nodes])
        
        return: 更新后的节点嵌入 (tensor of shape [num_active_nodes, dim])
        """
        # 获取agent和其邻居节点的位置
        agent_ids = agent_pos  # 获取当前agent的索引
        next_node_ids = active_nodes  # 获取下一时刻节点的索引
        
        # 获取agent的嵌入和所在节点的嵌入
        agent_features = agent_emb  # [num_agents, dim]
        node_features = node_emb[next_node_ids]    # [num_agents, dim]
        
        if edge_feat is not None:
            # agent_pos是agent当前所在位置，active_nodes是agent的下一时刻位置
            edge_weights = edge_feat[agent_ids, next_node_ids]  
            
            # 连边映射
            edge_weights = edge_weights.unsqueeze(-1)        # 形状变为 [num_agent, 1]
            # 拼接原始特征
            concat_features = torch.cat([agent_features, node_features, edge_weights], dim=1)
            # 生成门控掩码并融合  
            gate_mask = self.edge_gate(concat_features)  # [num_agents, 2*dim]
            gate_mask_agent = gate_mask[:, :self.dim]  # 双路掩码
            gate_mask_node = gate_mask[:, self.dim:]
            node_update = torch.cat([gate_mask_agent * agent_features, gate_mask_node * node_features], dim=1)  # [num_agents, 2*dim]
        else:
            node_update = torch.cat([agent_features, node_features], dim=-1)
        return node_update

    def compute_agent_update(self, agent_emb, last_agent_pos, now_agent_pos, node_emb, agent_node, edge_feat):
        """
        代理特征更新：基于当前位置的节点和边特征
        """
        # 1. 获取agent当前所在节点特征
        current_node_features = node_emb[now_agent_pos]  # [num_agents, dim*2]
        
        if edge_feat is not None:
            edge_weights = edge_feat[last_agent_pos, now_agent_pos]  # 特定位置边的权重
            # 计算注意力权重
            attention_weights = F.softmax(edge_weights, dim=0)
            # 加权融合（保持维度dim）  
            agent_weighted = agent_emb * attention_weights.unsqueeze(-1)  # [num_agents, dim]  
            node_weighted = current_node_features * attention_weights.unsqueeze(-1)    # [num_agents, dim] 
            agent_update = torch.cat([agent_weighted, node_weighted], dim=1)
        else:
            agent_update = torch.cat([agent_emb, current_node_features], dim=-1)
        return agent_update

    def move_agents(self, attn_scores, agent_pos, agent_neighbor_mask):
        """带探索的移动策略（限制在邻居范围内）"""
        """
        确保返回的new_pos维度为 [num_agents]
        参数:
            attn_scores: [num_agents, num_nodes]
            agent_pos: [num_agents] 当前agent所在节点索引
            agent_neighbor_mask: [num_agents, num_nodes], agent的当前邻居节点掩码
        返回:
            new_pos: [num_agents] 新节点索引
        """
        # 动态调整探索概率
        progress = self.current_step / self.num_steps
        curr_explore = self.max_explore - (self.max_explore - self.min_explore) * progress
        # ε-greedy探索
        explore_mask = torch.rand(self.num_agents, device=self.device) < curr_explore
        new_pos = torch.zeros_like(agent_pos)

        # 探索阶段：带偏好的随机游走
        if explore_mask.any():
            # 在邻居范围内随机选择
            valid_neighbors = [torch.nonzero(mask).flatten() for mask in agent_neighbor_mask[explore_mask]]
            random_idx = [torch.randint(0, len(n), ()).item() for n in valid_neighbors]
            new_pos[explore_mask] = torch.tensor([n[i] for n,i in zip(valid_neighbors, random_idx)], device=self.device)

        # 确定性选择, 选择最大注意力节点
        if not explore_mask.all():
            _, exploit_pos = torch.max(attn_scores[~explore_mask], dim=1)
            # 带随机扰动的确定性选择
            exploit_pos = torch.argmax(attn_scores[~explore_mask] + 0.1*torch.randn_like(attn_scores[~explore_mask]), dim=1)
            new_pos[~explore_mask] = exploit_pos
        return new_pos
    
    def neighbor_message(self,node_emb, adj):
        adj_feature = torch.zeros_like(adj)
        message = []
        for i, edgei, in enumerate(adj):
            indices_list=[]
            indices = torch.nonzero(edgei == 1).flatten()
            indices=indices.tolist()
            indices_list.extend(indices)
            #print(indices_list)
            for indice in indices_list:
                #print(i)
                #print(indice)
                #print(node_emb[i])
                #print(node_emb[indice])
                #print(F.cosine_similarity(node_emb[i], node_emb[indice], dim=0))
                adj_feature[i, indice] = F.cosine_similarity(node_emb[i], node_emb[indice], dim=0)

        #print(adj_feature)
        # 输出: tensor([1])

        for i, edgei in enumerate(adj_feature):
            max_index = torch.argmax(edgei)
            message.append(node_emb[max_index].unsqueeze(0))
        message = torch.cat(message, dim=0)

        return message     

    def forward(self, x: torch.Tensor, edge_feat: Optional[torch.Tensor] = None, external_node_feat: torch.Tensor = None, adj: torch.Tensor = None):
        # 不使用batch
        # 单图模式下直接忽略 batch 参数
        num_nodes = x.size(0)
        self.reset_history(num_nodes)

        # 节点数量太少，直接生成结果
        if num_nodes < self.num_agents:
            node_emb = self.input_proj(x)
            out = self.final_mlp(node_emb)
        
        else: 
            #scores_list=[]
            #for emb in x:
            #    scores_list.append(F.cosine_similarity(emb, external_node_feat, dim=0).tolist())
             
            #two_largest_with_indices = heapq.nlargest(2, enumerate(scores_list), key=lambda x: x[1]) 
            #max_index1, max_index2 = two_largest_with_indices[0][0], two_largest_with_indices[1][0] 
            #max_list=[max_index1,max_index2]
            #for i in range(adj.size(0)):
            #    if i not in max_list:
            #        for j in max_list:
            #            adj[i,j]=1
            #            adj[j,i]=1            
 
            # 节点特征投影
            node_emb = self.input_proj(x)  # [num_nodes, dim]
            #node_emb=x
            # 外部节点特征处理（假设是单图，external_node_feat形状为 [1, num_features]）
            external_node_emb = self.input_proj(external_node_feat)  # [1, dim]
            #external_node_emb=external_node_feat
            # 初始化代理特征（重复 num_agents 次）
            agent_emb = external_node_emb.repeat(self.num_agents, 1)  # [num_agents, dim]
            agent_emb = agent_emb + 0.1 * self.agent_types  # 注入多样性

            # 初始位置：选择与外部节点最相似的 num_agents 个节点
            similarity = F.cosine_similarity(external_node_emb, node_emb, dim=1)  # [num_nodes]
            topk_nodes = torch.topk(similarity, self.num_agents).indices  # [num_agents]

            # 迭代更新
            for step in range(self.num_steps):
                self.current_step = step
                self.update_history(topk_nodes)

                agent_pos = topk_nodes
                # 获取agent所在当前节点的邻居掩码
                agent_neighbor_mask = adj[topk_nodes].to_dense()  # [num_agents, num_nodes]
                # 将邻接掩码转换为邻居节点索引
                neighbor_indices_old = torch.nonzero(agent_neighbor_mask)   # [num_agents*num_nodes, 2], old表示agent虚拟索引按照0,1,2,3
                # 提取代理行索引
                agent_row_idx = neighbor_indices_old[:, 0]  # 原始代理索引（0-3）
                # 映射到agent的真实节点索引
                real_agent_idx = agent_pos[agent_row_idx]  # 通过agent_pos转换真实索引
                neighbor_indices = torch.stack([
                    real_agent_idx, 
                    neighbor_indices_old[:, 1]  # 保留原始邻居列索引
                ], dim=1)

                # 计算注意力并更新位置
                attention = self.compute_attention(node_emb, agent_pos, neighbor_indices, edge_feat, external_node_emb, agent_row_idx)
                topk_nodes = self.move_agents(attention, agent_pos, agent_neighbor_mask)
                
                # 更新节点和agent特征
                active_nodes = topk_nodes   # 下一时刻的agent的位置
                node_update = self.compute_node_update(agent_pos, node_emb, active_nodes, agent_emb, edge_feat)
                node_emb[active_nodes] = self.node_ln(node_emb[active_nodes] + self.node_mlp(node_update))
                
                #nei_message=self.neighbor_message(node_emb,adj)
             
                #node_emb=node_emb+torch.matmul(nei_message,self.nei_weight)
                 
                agent_update = self.compute_agent_update(agent_emb, agent_pos, active_nodes, node_emb, neighbor_indices, edge_feat)
                agent_emb = self.agent_ln(agent_emb + self.agent_mlp(agent_update))
            out = self.final_mlp(node_emb)
        return out / self.temperature  # 应用温度缩放
