import copy
import torch
from torch import nn
from torch.nn import functional as F

from .query_utils import Stack, spmm_max
from .tasks import build_relation_graph, edge_match
from .base_nbfnet import index_to_mask
from torch_geometric.data import Data,Batch


class UltraQuery(nn.Module):
    """
    用于回答多跳逻辑查询的查询执行器

    参数:
        model (nn.Module): 返回节点分数分布的GNN模型(Ultra)
        logic (str, optional): 使用的模糊逻辑系统，``godel``, ``product`` 或 ``lukasiewicz``
        dropout_ratio (float, optional): 遍历dropout的比例
        threshold (float, optional): 仅在1跳链接预测上预训练的归纳模型的分数阈值
        more_dropout (float, optional): 额外的边dropout用于正则化
    """

    stack_size = 32  # 增加栈大小以支持复杂查询

    def __init__(self, model, logic="product", dropout_ratio=0.25, threshold=0.0, more_dropout=0.0):
        super(UltraQuery, self).__init__()
        self.model = RelationProjection(model, threshold)
        self.symbolic_model = SymbolicTraversal()
        self.logic = logic
        self.dropout_ratio = dropout_ratio
        self.more_dropout = more_dropout

    def traversal_dropout(self, graph, h_prob, r_index):
        """丢弃可直接遍历的边以创建不完整图"""
        sample, h_index = h_prob.nonzero().t()
        r_index = r_index[sample]

        # p1: 查找所有尾部
        direct_ei = torch.vstack([graph.edge_index[0], graph.edge_type])
        direct_query = torch.vstack([h_index, r_index])
        direct_mask = edge_match(direct_ei, direct_query)[0]
        # p2: 查找具有逆关系的头部
        inverse_ei = torch.vstack([graph.edge_type, graph.edge_index[1]])
        inverse_rel_plus_one = getattr(graph, 'inverse_rel_plus_one', False)
        if inverse_rel_plus_one:
            inverse_r_index = r_index ^ 1
        else:
            inverse_r_index = torch.where(r_index >= graph.num_relations // 2, r_index - graph.num_relations // 2, r_index + graph.num_relations // 2)
        inv_query = torch.vstack([inverse_r_index, h_index])
        inverse_mask = edge_match(inverse_ei, inv_query)[0]

        edge_index = torch.cat([direct_mask, inverse_mask])

        # 不移除会将图分成独立连通分量的边
        h_index, t_index = graph.edge_index
        degree_h = h_index.bincount()
        degree_t = t_index.bincount()
        h_index, t_index = graph.edge_index[:, edge_index]
        must_keep = (degree_h[h_index] <= 1) | (degree_t[t_index] <= 1)
        edge_index = edge_index[~must_keep]

        is_sampled = torch.rand(len(edge_index), device=graph.edge_index.device) <= self.dropout_ratio
        edge_index = edge_index[is_sampled]

        if self.more_dropout > 0.0:
            # 更通用的边dropout
            more_drop_mask = torch.rand(graph.edge_index.shape[1], device=graph.edge_index.device) <= self.more_dropout
            more_drop_edges = more_drop_mask.nonzero().squeeze(1)
            h_index, t_index = graph.edge_index[:, more_drop_edges]
            must_keep = (degree_h[h_index] <= 1) | (degree_t[t_index] <= 1)
            more_drop_edges = more_drop_edges[~must_keep]
            # 添加到主边dropout
            edge_index = torch.cat([edge_index, more_drop_edges]).unique()

        mask = ~index_to_mask(edge_index, graph.num_edges)

        graph = copy.copy(graph)
        graph.edge_index = graph.edge_index[:, mask]
        graph.edge_type = graph.edge_type[mask]

        return graph

    def execute(self, graph, query, symbolic_traversal):
        """在图上的执行查询"""
        self.symbolic_traversal = symbolic_traversal
        if self.training:
            assert self.symbolic_traversal is True, "训练时需要symbolic_traversal进行dropout"

        # 使用栈执行后缀表示法
        batch_size = len(query)
        # 同时执行神经模型和符号模型
        # 符号模型用于训练时的遍历dropout
        # 栈中的元素是模糊集
        self.stack = Stack(batch_size, self.stack_size, graph.num_nodes, device=query.device)
        self.var = Stack(batch_size, query.shape[1], graph.num_nodes, device=query.device)

        if self.symbolic_traversal:
            self.symbolic_stack = Stack(batch_size, self.stack_size, graph.num_nodes, device=query.device)
            self.symbolic_var = Stack(batch_size, query.shape[1], graph.num_nodes, device=query.device)
        
        # 指令指针
        self.IP = torch.zeros(batch_size, dtype=torch.long, device=query.device)
        all_sample = torch.ones(batch_size, dtype=torch.bool, device=query.device)
        op = query[all_sample, self.IP]

        while not op.is_stop().all():
            is_operand = op.is_operand()
            is_intersection = op.is_intersection()
            is_union = op.is_union()
            is_negation = op.is_negation()
            is_projection = op.is_projection()
            if is_operand.any():
                h_index = op[is_operand].get_operand()
                self.apply_operand(is_operand, h_index, graph.num_nodes)
            if is_intersection.any():
                self.apply_intersection(is_intersection)
            if is_union.any():
                self.apply_union(is_union)
            if is_negation.any():
                self.apply_negation(is_negation)
            # 只有在没有其他操作时才执行投影
            # 因为投影是最昂贵的，我们希望最大化并行性
            if not (is_operand | is_negation | is_intersection | is_union).any() and is_projection.any():
                r_index = op[is_projection].get_operand()
                self.apply_projection(is_projection, graph, r_index)
            op = query[all_sample, self.IP]

        if (self.stack.SP > 1).any():
            raise ValueError("操作数多于预期")

    def forward(self, graph, query, symbolic_traversal=True):
        """前向传播"""
        self.execute(graph, query, symbolic_traversal)

        # 将概率转换为logit以保持兼容性
        t_prob = self.stack.pop()
        t_logit = ((t_prob + 1e-10) / (1 - t_prob + 1e-10)).log()
        return t_logit


    def apply_operand(self, mask, h_index, num_node):
        """应用操作数"""
        h_prob = F.one_hot(h_index, num_node).float()
        self.stack.push(mask, h_prob)
        self.var.push(mask, h_prob)
        if self.symbolic_traversal:
            self.symbolic_stack.push(mask, h_prob)
            self.symbolic_var.push(mask, h_prob)
        self.IP[mask] += 1

    def apply_intersection(self, mask):
        """应用交集操作"""
        y_prob = self.stack.pop(mask)
        x_prob = self.stack.pop(mask) 
        z_prob = self.conjunction(x_prob, y_prob)
        self.stack.push(mask, z_prob)
        self.var.push(mask, z_prob)
        if self.symbolic_traversal:
            sym_y_prob = self.symbolic_stack.pop(mask)
            sym_x_prob = self.symbolic_stack.pop(mask)
            sym_z_prob = self.conjunction(sym_x_prob, sym_y_prob)
            self.symbolic_stack.push(mask, sym_z_prob)
            self.symbolic_var.push(mask, sym_z_prob)
        self.IP[mask] += 1

    def apply_union(self, mask):
        """应用并集操作"""
        y_prob = self.stack.pop(mask)
        x_prob = self.stack.pop(mask) 
        z_prob = self.disjunction(x_prob, y_prob)
        self.stack.push(mask, z_prob)
        self.var.push(mask, z_prob)
        if self.symbolic_traversal:
            sym_y_prob = self.symbolic_stack.pop(mask)
            sym_x_prob = self.symbolic_stack.pop(mask)
            sym_z_prob = self.disjunction(sym_x_prob, sym_y_prob)
            self.symbolic_stack.push(mask, sym_z_prob)
            self.symbolic_var.push(mask, sym_z_prob)
        self.IP[mask] += 1

    def apply_negation(self, mask):
        """应用否定操作"""
        x_prob = self.stack.pop(mask)
        y_prob = self.negation(x_prob)
        self.stack.push(mask, y_prob)
        self.var.push(mask, y_prob)
        if self.symbolic_traversal:
            sym_x_prob = self.symbolic_stack.pop(mask)
            sym_y_prob = self.negation(sym_x_prob)
            self.symbolic_stack.push(mask, sym_y_prob)
            self.symbolic_var.push(mask, sym_y_prob)
        self.IP[mask] += 1

    def apply_projection(self, mask, graph, r_index):
        """应用投影操作"""
        h_prob = self.stack.pop(mask)
        if self.training:
            sym_h_prob = self.symbolic_stack.pop(mask)
            # 基于符号模型的输出应用遍历dropout
            graph = self.traversal_dropout(graph, sym_h_prob, r_index)
            # 由于主图改变，也改变关系图
            graph = build_relation_graph(graph)
        else:
            if self.symbolic_traversal:
                sym_h_prob = self.symbolic_stack.pop(mask)

        # 分离变量以稳定训练
        h_prob = h_prob.detach()
        t_prob = self.model(graph, h_prob, r_index)
        self.stack.push(mask, t_prob)
        self.var.push(mask, t_prob)

        if self.symbolic_traversal:
            sym_t_prob = self.symbolic_model(graph, sym_h_prob, r_index)
            self.symbolic_stack.push(mask, sym_t_prob)
            self.symbolic_var.push(mask, sym_t_prob)
            
        self.IP[mask] += 1

    def conjunction(self, x, y):
        """合取操作"""
        if self.logic == "godel":
            return torch.min(x, y)
        elif self.logic == "product":
            return x * y
        elif self.logic == "lukasiewicz":
            return (x + y - 1).clamp(min=0)
        else:
            raise ValueError("未知模糊逻辑 `%s`" % self.logic)

    def disjunction(self, x, y):
        """析取操作"""
        if self.logic == "godel":
            return torch.max(x, y)
        elif self.logic == "product":
            return x + y - x * y
        elif self.logic == "lukasiewicz":
            return (x + y).clamp(max=1)
        else:
            raise ValueError("未知模糊逻辑 `%s`" % self.logic)

    def negation(self, x):
        """否定操作"""
        return 1 - x


class RelationProjection(nn.Module):
    """用于关系投影的GNN模型包装器"""

    def __init__(self, model, threshold=0.0):
        super(RelationProjection, self).__init__()
        self.model = model
        self.threshold = threshold

    def forward(self, graph, h_prob, r_index):
        """前向传播"""
        bs = r_index.shape[0]

        # GNN模型：获取以查询r_index为条件的关系表示
        rel_reprs = self.model.relation_model(graph.relation_graph, query=r_index) # (bs, num_rel, dim) 
        query = rel_reprs[torch.arange(bs, device=r_index.device), r_index]  # (bs, dim)

        # 使用模糊集和查询关系初始化输入
        input = torch.einsum("bn, bd -> bnd", h_prob, query)

        # 在链接预测上训练的GNN存在多源传播问题（见论文）
        # 我们可以通过阈值化中间分数部分缓解这个问题
        if self.threshold > 0.0:
            temp_prob = h_prob.clone()
            temp_prob[temp_prob <= self.threshold] = 0.0
            input = torch.einsum("bn, bd -> bnd", temp_prob, query)
        
        # GNN模型：运行实体级推理器以获取节点上的标量分布
        output = self.model.entity_model(graph, input, rel_reprs, query)
        # 转换为概率
        t_prob = F.sigmoid(output)

        return t_prob



class SymbolicTraversal(nn.Module):
    """符号遍历算法"""

    def forward(self, graph, h_prob, r_index):
        """符号遍历前向传播"""
        batch_size = len(h_prob)

        # 对于r_index批次中的每个查询关系，我们需要提取由这些边类型诱导的子图
        mask = torch.vmap(lambda t1, t2: t1 == t2 )(graph.edge_type.repeat(batch_size,1), r_index.unsqueeze(1))
        # 从一个spmm_max函数调用中的所有子图创建一个大图
        graph = Batch.from_data_list([
            Data(edge_index=graph.edge_index[:, mask[i]], num_nodes=graph.num_nodes, device=graph.edge_index.device) for i in range(batch_size)
        ])

        t_prob = spmm_max(graph.edge_index.flip(0), torch.ones(graph.num_edges, device=h_prob.device), graph.num_nodes, graph.num_nodes, h_prob.view(-1, 1)).clamp(min=0)

        return t_prob.view_as(h_prob)