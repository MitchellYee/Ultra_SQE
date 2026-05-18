import csv
import copy
import torch
import torch.nn.functional as F
from torch import Tensor
from torch import distributed as dist
import re

from torch_scatter import scatter_add, scatter_mean, scatter_max

from . import variadic
from . import datasets_query



class Query(torch.Tensor):
    """逻辑查询的后缀表示张量存储"""

    projection = 1 << 58
    intersection = 1 << 59
    union = 1 << 60
    negation = 1 << 61
    stop = 1 << 62
    operation = projection | intersection | union | negation | stop
    stack_size = 32  # 增加栈大小以支持复杂查询

    def __new__(cls, data, device=None):
        query = torch.as_tensor(data, dtype=torch.long, device=device)
        query = torch.Tensor._make_subclass(cls, query)
        return query

    @classmethod
    def from_sqe(cls, sqe_str):
        """
        从严格SQE字符串构造Query对象
        
        参数:
            sqe_str: SQE字符串，如"(p,(94),(e,(333)))"
        """
        nested = cls._sqe_str_to_nested(sqe_str)
        return cls.from_nested(nested)

    @classmethod
    def from_nested(cls, nested, binary_op=True):
        """从嵌套元组构造逻辑查询"""
        if not binary_op:
            raise ValueError("当前实现不支持nary操作")
        query = cls.nested_to_postfix(nested, binary_op=binary_op)
        query.append(cls.stop)
        return cls(query)
    
    @classmethod
    def nested_to_postfix(cls, nested, binary_op=True):
        """递归将嵌套元组转换为后缀表示法"""
        query = []

        if len(nested) == 2 and isinstance(nested[-1][-1], int):
            var, unary_ops = nested
            if isinstance(var, tuple):
                query += cls.nested_to_postfix(var, binary_op=binary_op)
            else:
                query.append(var)
            for op in unary_ops:
                if op == -2:
                    query.append(cls.negation)
                else:
                    query.append(cls.projection | op)
        else:
            if len(nested[-1]) > 1:
                vars, nary_op = nested, cls.intersection
            else:
                vars, nary_op = nested[:-1], cls.union
            num_args = 2 if binary_op else len(vars)
            op = nary_op | num_args
            for i, var in enumerate(vars):
                query += cls.nested_to_postfix(var)
                if i + 1 >= num_args:
                    query.append(op)

        return query

    @staticmethod
    def _sqe_str_to_nested(sqe_str):
        """
        严格解析 SQE 字符串，仅支持标准形式：
          - 投影: (p,(REL),(SUB))  其中 REL 为整数（可有或无外层括号）
          - 实体: (e,(ENT))        ENT 为整数
          - 交集: (i,SUB1,SUB2,...)  每个 SUB 必须是完整的子查询字符串（以 '(' 开始）
          - 并集: (u,SUB1,SUB2,...)  同上
          - 否定: (n,SUB)
        不再尝试兼容其它宽松写法，遇到非严格格式会抛出错误。
        """
        s = re.sub(r'\s+', '', sqe_str)

        def split_sqe_parts(s):
            """在外层逗号处分割，返回部分列表（保持每个部分的完整括号结构）"""
            parts = []
            depth = 0
            start = 0
            for i, ch in enumerate(s):
                if ch == '(':
                    depth += 1
                elif ch == ')':
                    depth -= 1
                elif ch == ',' and depth == 0:
                    parts.append(s[start:i])
                    start = i + 1
            if start < len(s):
                parts.append(s[start:])
            return parts

        def parse_int_str(x):
            """严格解析仅为整数，允许被外层括号包裹，例如 '94' 或 '(94)'"""
            x = x.strip()
            if x.startswith('(') and x.endswith(')'):
                x = x[1:-1]
            if re.fullmatch(r'-?\d+', x):
                return int(x)
            raise ValueError(f"预期整数，但得到: {x}")

        def parse_sqe_inner(s):
            if not (s.startswith('(') and s.endswith(')')):
                raise ValueError(f"子表达式必须用括号包裹: {s}")

            # 去掉最外层括号
            inner = s[1:-1]
            # tag 在最前面，后面必须以逗号分隔出参数
            if inner.startswith('p,'):
                rest = inner[2:]
                parts = split_sqe_parts(rest)
                if len(parts) != 2:
                    raise ValueError(f"严格投影格式要求两个参数(rel, sub)，例如 (p,(94),(e,(333))). 发现: {s}")
                rel_part, sub_part = parts
                # relation 必须是整数（可被括号包裹）
                rel = parse_int_str(rel_part)
                # 子查询必须是一个完整的子表达式（以 '(' 开头）
                if not sub_part.startswith('('):
                    raise ValueError(f"投影的子查询必须是完整子表达式，例如 (e,(333))，但得到: {sub_part}")
                nested_subq = parse_sqe_inner(sub_part)
                return (nested_subq, (rel,))
            elif inner.startswith('e,'):
                rest = inner[2:]
                # 实体必须写为 (ENT) 或 ENT ，但我们严格要求 (ENT)
                if not (rest.startswith('(') and rest.endswith(')')):
                    raise ValueError(f"严格实体格式要求 (e,(ENT))，例如 (e,(333)). 发现: {s}")
                ent = parse_int_str(rest)
                return ent
            elif inner.startswith('i,'):
                rest = inner[2:]
                parts = split_sqe_parts(rest)
                if len(parts) < 2:
                    raise ValueError(f"交集至少需要两个子项: {s}")
                # 每个子项必须是完整子查询
                children = []
                for p in parts:
                    if not p.startswith('('):
                        raise ValueError(f"交集子项必须为完整子查询，例如 (p,(...),(...))，但得到: {p}")
                    children.append(parse_sqe_inner(p))
                return tuple(children)
            elif inner.startswith('u,'):
                rest = inner[2:]
                parts = split_sqe_parts(rest)
                if len(parts) < 2:
                    raise ValueError(f"并集至少需要两个子项: {s}")
                children = []
                for p in parts:
                    if not p.startswith('('):
                        raise ValueError(f"并集子项必须为完整子查询，例如 (p,(...),(...))，但得到: {p}")
                    children.append(parse_sqe_inner(p))
                return (tuple(children), ("u",))
            elif inner.startswith('n,'):
                rest = inner[2:]
                if not rest.startswith('('):
                    raise ValueError(f"否定子项必须为完整子查询: {s}")
                sub = parse_sqe_inner(rest)
                return (sub, (-2,))
            else:
                raise ValueError(f"不支持的或非严格 SQE 操作: {s}")

        try:
            nested = parse_sqe_inner(s)
            return nested
        except Exception as e:
            raise ValueError(f"解析严格 SQE 字符串失败: {s}, 错误: {e}")

    def to_readable(self):
        """将逻辑查询转换为可读字符串"""
        if self.ndim > 1:
            raise ValueError("readable()只能对单个查询调用")

        num_variable = 0
        stack = []
        lines = []
        for op in self:
            if op.is_operand():
                entity = op.get_operand().item()
                stack.append(str(entity))
            else:
                var = chr(ord("A") + num_variable)
                if op.is_projection():
                    relation = op.get_operand().item()
                    line = "%s <- projection_%d(%s)" % (var, relation, stack.pop())
                elif op.is_intersection():
                    num_args = op.get_operand()
                    args = stack[-num_args:]
                    stack = stack[:-num_args]
                    line = "%s <- intersection(%s)" % (var, ", ".join(args))
                elif op.is_union():
                    num_args = op.get_operand().item()
                    args = stack[-num_args:]
                    stack = stack[:-num_args]
                    line = "%s <- union(%s, %s)" % (var, ", ".join(args))
                elif op.is_negation():
                    line = "%s <- negation(%s)" % (var, stack.pop())
                elif op.is_stop():
                    break
                else:
                    raise ValueError("未知操作符 `%d`" % op)
                lines.append(line)
                stack.append(var)
                num_variable += 1

        if len(stack) > 1:
            raise ValueError("无效查询。操作数多于预期")
        line = "\n".join(lines)
        return line

    def computation_graph(self):
        """获取逻辑查询的计算图，用于可视化"""
        query = self.view(-1, self.shape[-1])
        stack = Stack(len(query), self.stack_size, dtype=torch.long, device=query.device)
        # 指向消费此操作符输出的下一个操作符的指针
        pointer = -torch.ones(query.shape, dtype=torch.long, device=query.device)
        # 计算图中每个操作符的深度
        depth = -torch.ones(query.shape, dtype=torch.long, device=query.device)
        # 每个操作符覆盖的子树宽度
        width = -torch.ones(query.shape, dtype=torch.long, device=query.device)

        for i, op in enumerate(query.t()):
            is_operand = op.is_operand()
            is_unary = op.is_projection() | op.is_negation()
            is_binary = op.is_intersection() | op.is_union()
            is_stop = op.is_stop()
            if is_operand.any():
                stack.push(is_operand, i)
                depth[is_operand, i] = 0
                width[is_operand, i] = 1
            if is_unary.any():
                prev = stack.pop(is_unary)
                pointer[is_unary, prev] = i
                depth[is_unary, i] = depth[is_unary, prev] + 1
                width[is_unary, i] = width[is_unary, prev]
                stack.push(is_unary, i)
            if is_binary.any():
                prev_y = stack.pop(is_binary)
                prev_x = stack.pop(is_binary)
                pointer[is_binary, prev_y] = i
                pointer[is_binary, prev_x] = i
                depth[is_binary, i] = torch.max(depth[is_binary, prev_x], depth[is_binary, prev_y]) + 1
                width[is_binary, i] = width[is_binary, prev_x] + width[is_binary, prev_y]
                stack.push(is_binary, i)
            if is_stop.all():
                break

        # 每个操作符覆盖叶节点 [left, right)
        left = torch.where(depth > 0, 0, -1)
        right = torch.where(depth > 0, width.max(), -1)
        # 回溯更新left和right
        for i in reversed(range(query.shape[-1])):
            has_pointer = pointer[:, i] != -1
            ptr = pointer[has_pointer, i]
            depth[has_pointer, i] = depth[has_pointer, ptr] - 1
            left[has_pointer, i] = left[has_pointer, ptr] + width[has_pointer, ptr] - width[has_pointer, i]
            right[has_pointer, i] = left[has_pointer, i] + width[has_pointer, i]
            width[has_pointer, ptr] -= width[has_pointer, i]

        pointer = pointer.view_as(self)
        depth = depth.view_as(self)
        left = left.view_as(self)
        right = right.view_as(self)
        return pointer, depth, left, right

    def is_operation(self):
        return (self & self.operation > 0)

    def is_operand(self):
        return ~(self & self.operation > 0)

    def is_projection(self):
        return self & self.projection > 0

    def is_intersection(self):
        return self & self.intersection > 0

    def is_union(self):
        return self & self.union > 0

    def is_negation(self):
        return self & self.negation > 0

    def is_stop(self):
        return self & self.stop > 0

    def get_operation(self):
        return self & self.operation

    def get_operand(self):
        return self & ~self.operation

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

class Stack(object):
    """
    Batch of stacks implemented in PyTorch.

    Parameters:
        batch_size (int): batch size
        stack_size (int): max stack size
        shape (tuple of int, optional): shape of each element in the stack
        dtype (torch.dtype): dtype
        device (torch.device): device
    """

    def __init__(self, batch_size, stack_size, *shape, dtype=None, device=None):
        self.stack = torch.zeros(batch_size, stack_size, *shape, dtype=dtype, device=device)
        self.SP = torch.zeros(batch_size, dtype=torch.long, device=device)
        self.batch_size = batch_size
        self.stack_size = stack_size

    def push(self, mask, value):
        if (self.SP[mask] >= self.stack_size).any():
            raise ValueError("Stack overflow")
        self.stack[mask, self.SP[mask]] = value
        self.SP[mask] += 1

    def pop(self, mask=None):
        if (self.SP[mask] < 1).any():
            raise ValueError("Stack underflow")
        if mask is None:
            mask = torch.ones(self.batch_size, dtype=torch.bool, device=self.stack.device)
        self.SP[mask] -= 1
        return self.stack[mask, self.SP[mask]]

    def top(self, mask=None):
        if (self.SP < 1).any():
            raise ValueError("Stack is empty")
        if mask is None:
            mask = torch.ones(self.batch_size, dtype=torch.bool, device=self.stack.device)
        return self.stack[mask, self.SP[mask] - 1]


def gather_results(pred, target, rank, world_size, device):
    # 解包 pred 和 target
    ranking, num_pred = pred
    type, answer_ranking, num_easy, num_hard = target

    # 调试信息 - 添加形状检查
    print(f"DEBUG: rank {rank}, ranking shape: {ranking.shape}, type shape: {type.shape}")
    
    all_size_r = torch.zeros(world_size, dtype=torch.long, device=device)
    all_size_ar = torch.zeros(world_size, dtype=torch.long, device=device)
    all_size_p = torch.zeros(world_size, dtype=torch.long, device=device)
    all_size_t = torch.zeros(world_size, dtype=torch.long, device=device)  # 新增：用于 type
    
    all_size_r[rank] = len(ranking)
    all_size_ar[rank] = len(answer_ranking)
    all_size_p[rank] = len(num_pred)
    all_size_t[rank] = len(type)  # 新增：记录 type 的数量
    
    if world_size > 1:
        dist.all_reduce(all_size_r, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_size_ar, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_size_p, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_size_t, op=dist.ReduceOp.SUM)  # 新增

    # 获取所有排名
    cum_size_r = all_size_r.cumsum(0)
    cum_size_ar = all_size_ar.cumsum(0)
    cum_size_p = all_size_p.cumsum(0)
    cum_size_t = all_size_t.cumsum(0)  # 新增

    all_ranking = torch.zeros(all_size_r.sum(), dtype=torch.long, device=device)
    all_num_pred = torch.zeros(all_size_p.sum(), dtype=torch.long, device=device)
    all_types = torch.zeros(all_size_t.sum(), dtype=torch.long, device=device)  # 使用 all_size_t
    all_answer_ranking = torch.zeros(all_size_ar.sum(), dtype=torch.long, device=device)
    all_num_easy = torch.zeros(all_size_p.sum(), dtype=torch.long, device=device)
    all_num_hard = torch.zeros(all_size_p.sum(), dtype=torch.long, device=device)

    # 填充数据
    if all_size_r[rank] > 0:
        all_ranking[cum_size_r[rank] - all_size_r[rank]: cum_size_r[rank]] = ranking
    if all_size_p[rank] > 0:
        all_num_pred[cum_size_p[rank] - all_size_p[rank]: cum_size_p[rank]] = num_pred
    if all_size_t[rank] > 0:  # 新增条件检查
        all_types[cum_size_t[rank] - all_size_t[rank]: cum_size_t[rank]] = type
    if all_size_ar[rank] > 0:
        all_answer_ranking[cum_size_ar[rank] - all_size_ar[rank]: cum_size_ar[rank]] = answer_ranking
    if all_size_p[rank] > 0:
        all_num_easy[cum_size_p[rank] - all_size_p[rank]: cum_size_p[rank]] = num_easy
        all_num_hard[cum_size_p[rank] - all_size_p[rank]: cum_size_p[rank]] = num_hard

    if world_size > 1:
        dist.all_reduce(all_ranking, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_num_pred, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_types, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_answer_ranking, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_num_easy, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_num_hard, op=dist.ReduceOp.SUM)
    
    return (all_ranking.cpu(), all_num_pred.cpu()), (all_types.cpu(), all_answer_ranking.cpu(), all_num_easy.cpu(), all_num_hard.cpu())

# def batch_evaluate(pred, target, limit_nodes=None):
#     type, easy_answer, hard_answer = target

#     num_easy = easy_answer.sum(dim=-1)
#     num_hard = hard_answer.sum(dim=-1)
#     num_answer = num_easy + num_hard
    
#     # 添加：检查哪些查询有硬答案
#     queries_with_hard_answers = (num_hard > 0)
    
#     # 如果没有查询有硬答案，直接返回空结果
#     if queries_with_hard_answers.sum() == 0:
#         empty_ranking = torch.zeros(0, dtype=torch.long, device=pred.device)
#         empty_answer_ranking = torch.zeros(0, dtype=torch.long, device=pred.device)
#         return empty_ranking, type, empty_answer_ranking, num_easy, num_hard, torch.zeros_like(num_hard)

#     answer2query = torch.repeat_interleave(num_answer)

#     num_entity = pred.shape[-1]
    
#     # 添加：检查硬答案是否在实体范围内
#     if hard_answer.any():
#         hard_indices = hard_answer.nonzero(as_tuple=True)
#         if len(hard_indices[1]) > 0:
#             max_hard_index = hard_indices[1].max().item()
#             min_hard_index = hard_indices[1].min().item()
            
#             # 检查是否有超出范围的硬答案
#             out_of_range = (hard_indices[1] >= num_entity)
#             if out_of_range.any():
#                 print(f"DEBUG: 警告! 有 {out_of_range.sum().item()} 个硬答案超出实体范围")
                
#                 # 过滤掉超出范围的硬答案
#                 valid_hard_mask = hard_indices[1] < num_entity
#                 if valid_hard_mask.any():
#                     print(f"DEBUG: 保留 {valid_hard_mask.sum().item()} 个有效硬答案")
                    
#                     # 重新创建硬答案掩码
#                     new_hard_answer = torch.zeros_like(hard_answer)
#                     valid_indices = (hard_indices[0][valid_hard_mask], hard_indices[1][valid_hard_mask])
#                     new_hard_answer[valid_indices] = 1
#                     hard_answer = new_hard_answer
#                     num_hard = hard_answer.sum(dim=-1)
#                 else:
#                     print("DEBUG: 没有有效的硬答案，返回空排名")
#                     empty_ranking = torch.zeros(0, dtype=torch.long, device=pred.device)
#                     empty_answer_ranking = torch.zeros(0, dtype=torch.long, device=pred.device)
#                     return empty_ranking, type, empty_answer_ranking, num_easy, num_hard, torch.zeros_like(num_hard)

#     if limit_nodes is not None:
#         keep_mask = torch.zeros(num_entity, dtype=torch.bool, device=limit_nodes.device)
#         keep_mask[limit_nodes] = 1
#         pred[:, ~keep_mask] = float('-inf')
    
#     # 使用稳定的排序算法，避免相同分数的问题
#     order = pred.argsort(dim=-1, descending=True, stable=True)
#     range_tensor = torch.arange(num_entity, device=pred.device)
    
#     # 计算排名（从0开始）
#     ranking_matrix = scatter_add(range_tensor.expand_as(order), order, dim=-1)

#     easy_ranking = ranking_matrix[easy_answer]
#     hard_ranking = ranking_matrix[hard_answer]
    
#     # 调试：检查原始排名
#     # print(f"DEBUG: easy_ranking 数量: {len(easy_ranking)}, hard_ranking 数量: {len(hard_ranking)}")
    
#     # 如果 hard_ranking 为空，说明硬答案不在预测范围内
#     if len(hard_ranking) == 0:
#         print(f"DEBUG: 硬答案排名为空，但 {queries_with_hard_answers.sum().item()} 个查询应该有硬答案")
        
#         empty_ranking = torch.zeros(0, dtype=torch.long, device=pred.device)
#         empty_answer_ranking = torch.zeros(0, dtype=torch.long, device=pred.device)
#         return empty_ranking, type, empty_answer_ranking, num_easy, num_hard, torch.zeros_like(num_hard)
    
#     # unfiltered rankings of all answers
#     answer_ranking = variadic._extend(easy_ranking, num_easy, hard_ranking, num_hard)[0]
#     order_among_answer = variadic.variadic_sort(answer_ranking, num_answer)[1]
#     order_among_answer = order_among_answer + (num_answer.cumsum(0) - num_answer)[answer2query]
#     ranking_among_answer = scatter_add(variadic.variadic_arange(num_answer), order_among_answer)

#     # 修复：确保过滤排名不小于1
#     raw_ranking = answer_ranking - ranking_among_answer + 1
#     ranking = torch.clamp(raw_ranking, min=1)  # 确保排名至少为1
    
#     ends = num_answer.cumsum(0)
#     starts = ends - num_hard
#     hard_mask = variadic.multi_slice_mask(starts, ends, ends[-1])
    
#     # filtered rankings of hard answers
#     ranking = ranking[hard_mask]

#     # 答案集基数预测
#     num_pred = (F.sigmoid(pred) > 0.5).sum(dim=-1)
        
#     return ranking, type, answer_ranking, num_easy, num_hard, num_pred

# query_utils.py

# 确保引入了必要的库



import torch
import torch.nn.functional as F
from torch_scatter import scatter_add, scatter_mean
from . import variadic # 假设你的目录下有 variadic.py (ULTRA自带)

def batch_evaluate(pred, target, limit_nodes=None):
    """
    修改后的评分逻辑，复刻自 other_model (task.py)。
    移除了防御性检查，采用标准的 Filtered Ranking 逻辑。
    """
    # 解包 target，这里对应 run_query_many.py 传入的 (query_type, easy_answer, hard_answer)
    type, easy_answer, hard_answer = target

    # 计算每个 query 的答案数量
    num_easy = easy_answer.sum(dim=-1)
    num_hard = hard_answer.sum(dim=-1)
    num_answer = num_easy + num_hard
    
    # 构建 answer 到 query 的索引映射
    # answer2query 用于后续将排序还原回对应的 query
    answer2query = torch.repeat_interleave(
        torch.arange(num_answer.shape[0], device=num_answer.device),
        num_answer
    )

    num_entity = pred.shape[-1]

    # 如果需要限制节点范围（通常用于子图推理，如果不是子图则为None）
    if limit_nodes is not None:
        keep_mask = torch.zeros(num_entity, dtype=torch.bool, device=limit_nodes.device)
        keep_mask[limit_nodes] = 1
        pred[:, ~keep_mask] = float('-inf')
    
    # 1. 计算原始排名 (Raw Ranking)
    # argsort 得到分数的排序索引
    order = pred.argsort(dim=-1, descending=True)
    range_tensor = torch.arange(num_entity, device=pred.device)
    
    # scatter_add 生成每个实体的具体排名值
    # ranking 的形状与 pred 相同 [batch_size, num_entity]
    ranking = scatter_add(range_tensor.expand_as(order), order, dim=-1)

    # 2. 提取 Easy 和 Hard 答案的原始排名
    # 注意：easy_answer 和 hard_answer 是 Boolean Mask
    # 如果 pred 的维度比 mask 小（例如 subgraph），这里会报 Index 越界错误 —— 这正是我们想要的“不吞掉错误”
    easy_ranking = ranking[easy_answer]
    hard_ranking = ranking[hard_answer]
    
    # 3. 合并所有正确答案的排名
    # 对应 task.py: functional._extend(easy_ranking, num_easy, hard_ranking, num_hard)[0]
    # 这里使用 ULTRA 自带的 variadic 工具
    answer_ranking = variadic._extend(easy_ranking, num_easy, hard_ranking, num_hard)[0]
    
    # 4. 计算正确答案内部的相对排名
    # 例如：如果答案是 A(rank 5), B(rank 10)，那么 A 在答案内部排 0，B 排 1
    # 这一步是为了从 Raw Rank 中减去比当前答案排名更高的正确答案数量
    order_among_answer = variadic.variadic_sort(answer_ranking, num_answer)[1]
    
    # 调整 offset 以适应 variadic 操作
    order_among_answer = order_among_answer + (num_answer.cumsum(0) - num_answer)[answer2query]
    
    # 得到每个答案此前有多少个更好的正确答案
    ranking_among_answer = scatter_add(variadic.variadic_arange(num_answer), order_among_answer)

    # 5. 计算过滤后的排名 (Filtered Ranking)
    # 公式: Filtered_Rank = Raw_Rank - Count(Better_Correct_Answers) + 1
    # 结果包含 easy 和 hard 所有答案的 filtered rank
    ranking = answer_ranking - ranking_among_answer + 1
    
    # 6. 仅保留 Hard Answers 的排名
    # 通过切片操作，去掉前面的 easy answers，只留后面的 hard answers
    ends = num_answer.cumsum(0)
    starts = ends - num_hard
    hard_mask = variadic.multi_slice_mask(starts, ends, ends[-1])
    
    ranking = ranking[hard_mask]

    # 7. 预测数量 (用于 MAPE 等指标)
    num_pred = (F.sigmoid(pred) > 0.5).sum(dim=-1)
        
    # 返回结果
    # 注意：evaluate 函数期望的格式是 (ranking, type, answer_ranking, num_easy, num_hard, num_pred)
    # answer_ranking 在这里其实是 unfiltered 的所有答案排名，保留它用于可能的 debug 或其他指标
    return ranking, type, answer_ranking, num_easy, num_hard, num_pred

def evaluate(pred, target, metrics, id2type):
    ranking, num_pred = pred
    type, answer_ranking, num_easy, num_hard = target

    # 添加调试信息
    print(f"DEBUG: 评估阶段 - ranking形状: {ranking.shape}, 样本数: {len(ranking)}")
    print(f"DEBUG: ranking值范围 - min: {ranking.min().item() if len(ranking) > 0 else 'N/A'}, "
          f"max: {ranking.max().item() if len(ranking) > 0 else 'N/A'}")
    print(f"DEBUG: num_easy总和: {num_easy.sum()}, num_hard总和: {num_hard.sum()}")

    metric = {}
    for _metric in metrics:
        if _metric == "mrr":
            # 检查是否有硬答案
            if num_hard.sum() == 0:
                print("警告: 没有硬答案，MRR设为0")
                answer_score = torch.tensor([0.0])
                query_score = torch.tensor([0.0])
            else:
                answer_score = 1 / ranking.float()
                query_score = variadic.variadic_mean(answer_score, num_hard)
            type_score = scatter_mean(query_score, type, dim_size=len(id2type))
        elif _metric.startswith("hits@"):
            threshold = int(_metric[5:])
            # 检查是否有硬答案
            if num_hard.sum() == 0:
                print(f"警告: 没有硬答案，hits@{threshold}设为0")
                answer_score = torch.tensor([0.0])
                query_score = torch.tensor([0.0])
            else:
                answer_score = (ranking <= threshold).float()
                query_score = variadic.variadic_mean(answer_score, num_hard)
            type_score = scatter_mean(query_score, type, dim_size=len(id2type))
        elif _metric == "mape":
            query_score = (num_pred - num_easy - num_hard).abs() / (num_easy + num_hard).float()
            type_score = scatter_mean(query_score, type, dim_size=len(id2type))
        elif _metric == "spearmanr":
            type_score = []
            for i in range(len(id2type)):
                mask = type == i
                if mask.sum() > 0:
                    score = spearmanr(num_pred[mask], num_easy[mask] + num_hard[mask])
                    type_score.append(score)
                else:
                    type_score.append(torch.tensor(0.0))
            type_score = torch.stack(type_score)
        elif _metric == "auroc":
            ends = (num_easy + num_hard).cumsum(0)
            starts = ends - num_hard
            if len(answer_ranking) > 0:
                target = variadic.multi_slice_mask(starts, ends, len(answer_ranking)).float()
                answer_score = variadic_area_under_roc(answer_ranking, target, num_easy + num_hard)
                mask = (num_easy > 0) & (num_hard > 0)
                if mask.sum() > 0:
                    query_score = answer_score[mask]
                    type_score = scatter_mean(query_score, type[mask], dim_size=len(id2type))
                else:
                    type_score = torch.zeros(len(id2type), device=ranking.device)
            else:
                type_score = torch.zeros(len(id2type), device=ranking.device)
        else:
            raise ValueError("Unknown metric `%s`" % _metric)

        score = type_score.mean()
        is_neg = torch.tensor(["n" in t for t in id2type], device=ranking.device)
        is_epfo = ~is_neg

        # 新增：分布内(ID)和分布外(OOD)查询分类
        is_id = torch.tensor([not t.endswith('_ood') for t in id2type], device=ranking.device)
        is_ood = torch.tensor([t.endswith('_ood') for t in id2type], device=ranking.device)
        
        name = _metric
        
        # 原有：按查询类型输出
        for i, query_type in enumerate(id2type):
            metric["[%s] %s" % (query_type, name)] = type_score[i].item()
        
        # 原有：EPFO和Negation分类
        if is_epfo.any():
            epfo_score = variadic.masked_mean(type_score, is_epfo)
            metric["[EPFO] %s" % name] = epfo_score.item()
        if is_neg.any():
            neg_score = variadic.masked_mean(type_score, is_neg)
            metric["[negation] %s" % name] = neg_score.item()
        
        # 新增：分布内和分布外分类
        if is_id.any():
            id_score = variadic.masked_mean(type_score, is_id)
            metric["[In-Distribution] %s" % name] = id_score.item()
        if is_ood.any():
            ood_score = variadic.masked_mean(type_score, is_ood)
            metric["[Out-of-Distribution] %s" % name] = ood_score.item()
            
        metric[name] = score.item()

    return metric
    
def variadic_area_under_roc(pred, target, size):
    """
    Area under receiver operating characteristic curve (ROC) for sets with variadic sizes.

    Suppose there are :math:`N` sets, and the sizes of all sets are summed to :math:`B`.

    Parameters:
        pred (Tensor): prediction of shape :math:`(B,)`
        target (Tensor): target of shape :math:`(B,)`.
        size (Tensor): size of sets of shape :math:`(N,)`
    """

    index2graph = torch.repeat_interleave(size)
    _, order = variadic.variadic_sort(pred, size, descending=True)
    cum_size = (size.cumsum(0) - size)[index2graph]
    target = target[order + cum_size]
    total_hit = variadic.variadic_sum(target, size)
    total_hit = total_hit.cumsum(0) - total_hit
    hit = target.cumsum(0) - total_hit[index2graph]
    hit = torch.where(target == 0, hit, torch.zeros_like(hit))
    all = variadic.variadic_sum((target == 0).float(), size) * \
            variadic.variadic_sum((target == 1).float(), size)
    auroc = variadic.variadic_sum(hit, size) / (all + 1e-10)
    return auroc

def spearmanr(pred, target):
    """
    Spearman correlation between prediction and target.

    Parameters:
        pred (Tensor): prediction of shape :math: `(N,)`
        target (Tensor): target of shape :math: `(N,)`
    """

    def get_ranking(input):
        input_set, input_inverse = input.unique(return_inverse=True)
        order = input_inverse.argsort()
        ranking = torch.zeros(len(input_inverse), device=input.device)
        ranking[order] = torch.arange(1, len(input) + 1, dtype=torch.float, device=input.device)

        # for elements that have the same value, replace their rankings with the mean of their rankings
        mean_ranking = scatter_mean(ranking, input_inverse, dim=0, dim_size=len(input_set))
        ranking = mean_ranking[input_inverse]
        return ranking

    pred = get_ranking(pred)
    target = get_ranking(target)
    covariance = (pred * target).mean() - pred.mean() * target.mean()
    pred_std = pred.std(unbiased=False)
    target_std = target.std(unbiased=False)
    spearmanr = covariance / (pred_std * target_std + 1e-10)
    return spearmanr


def spmm_max(index: Tensor, value: Tensor, m: int, n: int,
         matrix: Tensor) -> Tensor:
    """
    The same spmm kernel from torch_sparse 
    https://github.com/rusty1s/pytorch_sparse/blob/master/torch_sparse/spmm.py#L29

    with the only change that instead of scatter_add aggregation 
    we keep scatter_max

    Matrix product of sparse matrix with dense matrix.

    Args:
        index (:class:`LongTensor`): The index tensor of sparse matrix.
        value (:class:`Tensor`): The value tensor of sparse matrix, either of
            floating-point or integer type. Does not work for boolean and
            complex number data types.
        m (int): The first dimension of sparse matrix.
        n (int): The second dimension of sparse matrix.
        matrix (:class:`Tensor`): The dense matrix of same type as
            :obj:`value`.

    :rtype: :class:`Tensor`
    """

    assert n == matrix.size(-2)

    row, col = index[0], index[1]
    matrix = matrix if matrix.dim() > 1 else matrix.unsqueeze(-1)

    out = matrix.index_select(-2, col)
    out = out * value.unsqueeze(-1)
    out = scatter_max(out, row, dim=-2, dim_size=m)[0]

    return out

def build_query_dataset(cfg):
    data_config = copy.deepcopy(cfg.dataset)
    cls = data_config.pop("class")

    ds_cls = getattr(datasets_query, cls)
    dataset = ds_cls(**data_config)

    return dataset

def cat(objs, *args, **kwargs):
    """
    Concatenate a list of nested containers with the same structure.
    """
    obj = objs[0]
    if isinstance(obj, torch.Tensor):
        return torch.cat(objs, *args, **kwargs)
    elif isinstance(obj, dict):
        return {k: cat([x[k] for x in objs], *args, **kwargs) for k in obj}
    elif isinstance(obj, (list, tuple)):
        return type(obj)(cat(xs, *args, **kwargs) for xs in zip(*objs))

    raise TypeError("Can't perform concatenation over object type `%s`" % type(obj))

def print_metrics(metrics, logger, roundto=4):
    order = sorted(list(metrics.keys()))
    for key in order:
        value = metrics[key]
        # 检查值是否为数值类型
        if isinstance(value, (int, float)):
            logger.warning(f"{key}: {round(value, roundto)}")
        else:
            logger.warning(f"{key}: {value}")

def print_metrics_to_file(metrics, results_file, roundto=4):
    # 只对数值类型的值进行四舍五入
    rounded_metrics = {}
    for k, v in metrics.items():
        if isinstance(v, (int, float)):
            rounded_metrics[k] = round(v, roundto)
        else:
            rounded_metrics[k] = v
    
    metrics = rounded_metrics
    
    with open(results_file, "a", newline='') as csv_file:
        fieldnames = sorted(list(metrics.keys())) 
        # 安全地移除 'dataset' 字段（如果存在）
        if 'dataset' in fieldnames:
            fieldnames.remove("dataset")
            fieldnames = ['dataset'] + fieldnames
        else:
            fieldnames = fieldnames
        
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames, delimiter=',')
        if csv_file.tell() == 0:
            writer.writeheader()
        writer.writerow(metrics)

def cuda(obj, *args, **kwargs):
    """
    Transfer any nested container of tensors to CUDA.
    """
    if hasattr(obj, "cuda"):
        return obj.cuda(*args, **kwargs)
    elif isinstance(obj, (str, bytes)):
        return obj
    elif isinstance(obj, dict):
        return type(obj)({k: cuda(v, *args, **kwargs) for k, v in obj.items()})
    elif isinstance(obj, (list, tuple)):
        return type(obj)(cuda(x, *args, **kwargs) for x in obj)

    raise TypeError("Can't transfer object type `%s`" % type(obj))