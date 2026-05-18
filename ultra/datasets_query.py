import json
import os
import pickle
from collections import defaultdict
from tqdm import tqdm
import glob

import torch
import numpy as np
from torch.nn import functional as F
from torch.utils import data as torch_data
from functools import partial

from torch_geometric.data import Data, InMemoryDataset, download_url, extract_zip

from .query_utils import Query
from .tasks import build_relation_graph
from .base_nbfnet import index_to_mask
from torch.utils import data as torch_data # 引入标准 Dataset


class LogicalQueryDataset(torch_data.Dataset):
    """逻辑查询数据集，支持SQE格式。"""

    # SQE查询结构与类型映射
    struct2type = {
        # ===== 分布内查询类型 (29种) =====
        "(p,(e))": "(p,(e))",
        "(p,(p,(e)))": "(p,(p,(e)))",
        "(p,(p,(p,(e))))": "(p,(p,(p,(e))))",
        "(p,(i,(p,(e)),(p,(e))))": "(p,(i,(p,(e)),(p,(e))))",
        "(p,(i,(p,(e)),(p,(p,(e)))))": "(p,(i,(p,(e)),(p,(p,(e)))))",
        "(p,(i,(n,(p,(e))),(p,(e))))": "(p,(i,(n,(p,(e))),(p,(e))))",
        "(p,(i,(p,(p,(e))),(p,(p,(e)))))": "(p,(i,(p,(p,(e))),(p,(p,(e)))))",
        "(p,(i,(n,(p,(e))),(p,(p,(e)))))": "(p,(i,(n,(p,(e))),(p,(p,(e)))))",
        "(p,(u,(p,(e)),(p,(e))))": "(p,(u,(p,(e)),(p,(e))))",
        "(p,(u,(p,(e)),(p,(p,(e)))))": "(p,(u,(p,(e)),(p,(p,(e)))))",
        "(p,(u,(p,(p,(e))),(p,(p,(e)))))": "(p,(u,(p,(p,(e))),(p,(p,(e)))))",
        "(i,(p,(e)),(p,(e)))": "(i,(p,(e)),(p,(e)))",
        "(i,(p,(e)),(p,(p,(e))))": "(i,(p,(e)),(p,(p,(e))))",
        "(i,(p,(e)),(p,(p,(p,(e)))))": "(i,(p,(e)),(p,(p,(p,(e)))))",
        "(i,(n,(p,(e))),(p,(e)))": "(i,(n,(p,(e))),(p,(e)))",
        "(i,(n,(p,(p,(e)))),(p,(e)))": "(i,(n,(p,(p,(e)))),(p,(e)))",
        "(i,(p,(p,(e))),(p,(p,(e))))": "(i,(p,(p,(e))),(p,(p,(e))))",
        "(i,(p,(p,(e))),(p,(p,(p,(e)))))": "(i,(p,(p,(e))),(p,(p,(p,(e)))))",
        "(i,(n,(p,(e))),(p,(p,(e))))": "(i,(n,(p,(e))),(p,(p,(e))))",
        "(i,(n,(p,(p,(e)))),(p,(p,(e))))": "(i,(n,(p,(p,(e)))),(p,(p,(e))))",
        "(i,(p,(p,(p,(e)))),(p,(p,(p,(e)))))": "(i,(p,(p,(p,(e)))),(p,(p,(p,(e)))))",
        "(i,(n,(p,(e))),(p,(p,(p,(e)))))": "(i,(n,(p,(e))),(p,(p,(p,(e)))))",
        "(i,(n,(p,(p,(e)))),(p,(p,(p,(e)))))": "(i,(n,(p,(p,(e)))),(p,(p,(p,(e)))))",
        "(u,(p,(e)),(p,(e)))": "(u,(p,(e)),(p,(e)))",
        "(u,(p,(e)),(p,(p,(e))))": "(u,(p,(e)),(p,(p,(e))))",
        "(u,(p,(e)),(p,(p,(p,(e)))))": "(u,(p,(e)),(p,(p,(p,(e)))))",
        "(u,(p,(p,(e))),(p,(p,(e))))": "(u,(p,(p,(e))),(p,(p,(e))))",
        "(u,(p,(p,(e))),(p,(p,(p,(e)))))": "(u,(p,(p,(e))),(p,(p,(p,(e)))))",
        "(u,(p,(p,(p,(e)))),(p,(p,(p,(e)))))": "(u,(p,(p,(p,(e)))),(p,(p,(p,(e)))))",

        # ===== 分布外查询类型 (29种) =====
        "(i,(i,(p,(e)),(p,(p,(p,(e))))),(p,(p,(e))))": "(i,(i,(p,(e)),(p,(p,(p,(e))))),(p,(p,(e))))_ood",
        "(u,(p,(e)),(p,(i,(n,(p,(e))),(p,(e)))))": "(u,(p,(e)),(p,(i,(n,(p,(e))),(p,(e)))))_ood",
        "(p,(u,(i,(n,(p,(e))),(p,(e))),(p,(e))))": "(p,(u,(i,(n,(p,(e))),(p,(e))),(p,(e))))_ood",
        "(i,(n,(p,(e))),(p,(u,(p,(e)),(p,(p,(e))))))": "(i,(n,(p,(e))),(p,(u,(p,(e)),(p,(p,(e))))))_ood",
        "(p,(i,(p,(e)),(u,(p,(p,(e))),(p,(p,(e))))))": "(p,(i,(p,(e)),(u,(p,(p,(e))),(p,(p,(e))))))_ood",
        "(i,(p,(p,(p,(e)))),(p,(u,(p,(e)),(p,(p,(e))))))": "(i,(p,(p,(p,(e)))),(p,(u,(p,(e)),(p,(p,(e))))))_ood",
        "(u,(i,(n,(p,(e))),(p,(p,(p,(e))))),(p,(p,(p,(e)))))": "(u,(i,(n,(p,(e))),(p,(p,(p,(e))))),(p,(p,(p,(e)))))_ood",
        "(i,(i,(p,(e)),(p,(p,(e)))),(p,(p,(p,(e)))))": "(i,(i,(p,(e)),(p,(p,(e)))),(p,(p,(p,(e)))))_ood",
        "(i,(n,(u,(p,(e)),(p,(e)))),(p,(p,(e))))": "(i,(n,(u,(p,(e)),(p,(e)))),(p,(p,(e))))_ood",
        "(u,(i,(p,(e)),(p,(p,(e)))),(p,(p,(e))))": "(u,(i,(p,(e)),(p,(p,(e)))),(p,(p,(e))))_ood",
        "(i,(p,(e)),(u,(p,(p,(p,(e)))),(p,(p,(p,(e))))))": "(i,(p,(e)),(u,(p,(p,(p,(e)))),(p,(p,(p,(e))))))_ood",
        "(p,(i,(i,(n,(p,(e))),(p,(p,(e)))),(n,(p,(e)))))": "(p,(i,(i,(n,(p,(e))),(p,(p,(e)))),(n,(p,(e)))))_ood",
        "(u,(i,(p,(p,(e))),(p,(p,(p,(e))))),(p,(p,(p,(e)))))": "(u,(i,(p,(p,(e))),(p,(p,(p,(e))))),(p,(p,(p,(e)))))_ood",
        "(p,(u,(i,(p,(e)),(p,(p,(e)))),(p,(p,(e)))))": "(p,(u,(i,(p,(e)),(p,(p,(e)))),(p,(p,(e)))))_ood",
        "(i,(i,(p,(p,(e))),(p,(p,(p,(e))))),(p,(p,(e))))": "(i,(i,(p,(p,(e))),(p,(p,(p,(e))))),(p,(p,(e))))_ood",
        "(i,(n,(p,(p,(e)))),(p,(i,(p,(e)),(p,(e)))))": "(i,(n,(p,(p,(e)))),(p,(i,(p,(e)),(p,(e)))))_ood",
        "(i,(p,(p,(e))),(u,(p,(e)),(p,(e))))": "(i,(p,(p,(e))),(u,(p,(e)),(p,(e))))_ood",
        "(i,(p,(e)),(u,(p,(p,(e))),(p,(p,(p,(e))))))": "(i,(p,(e)),(u,(p,(p,(e))),(p,(p,(p,(e))))))_ood",
        "(u,(i,(n,(p,(e))),(p,(p,(p,(e))))),(p,(p,(e))))": "(u,(i,(n,(p,(e))),(p,(p,(p,(e))))),(p,(p,(e))))_ood",
        "(i,(i,(p,(e)),(p,(p,(p,(e))))),(n,(p,(p,(e)))))": "(i,(i,(p,(e)),(p,(p,(p,(e))))),(n,(p,(p,(e)))))_ood",
        "(u,(i,(p,(p,(e))),(p,(p,(e)))),(p,(p,(p,(e)))))": "(u,(i,(p,(p,(e))),(p,(p,(e)))),(p,(p,(p,(e)))))_ood",
        "(i,(i,(p,(p,(e))),(p,(p,(p,(e))))),(n,(p,(p,(e)))))": "(i,(i,(p,(p,(e))),(p,(p,(p,(e))))),(n,(p,(p,(e)))))_ood",
        "(u,(i,(p,(e)),(p,(e))),(p,(p,(e))))": "(u,(i,(p,(e)),(p,(e))),(p,(p,(e))))_ood",
        "(u,(p,(i,(n,(p,(e))),(p,(p,(e))))),(p,(p,(e))))": "(u,(p,(i,(n,(p,(e))),(p,(p,(e))))),(p,(p,(e))))_ood",
        "(i,(p,(e)),(p,(i,(n,(p,(e))),(p,(p,(e))))))": "(i,(p,(e)),(p,(i,(n,(p,(e))),(p,(p,(e))))))_ood",
        "(u,(p,(p,(e))),(p,(u,(p,(p,(e))),(p,(p,(e))))))": "(u,(p,(p,(e))),(p,(u,(p,(p,(e))),(p,(p,(e))))))_ood",
        "(i,(n,(p,(e))),(u,(p,(p,(e))),(p,(p,(e)))))": "(i,(n,(p,(e))),(u,(p,(p,(e))),(p,(p,(e)))))_ood",
        "(p,(i,(n,(p,(e))),(u,(p,(e)),(p,(p,(e))))))": "(p,(i,(n,(p,(e))),(u,(p,(e)),(p,(p,(e))))))_ood",
        "(i,(n,(i,(n,(p,(e))),(p,(e)))),(p,(p,(p,(e)))))": "(i,(n,(i,(n,(p,(e))),(p,(e)))),(p,(p,(p,(e)))))_ood",
    }

    def __init__(self, root, transform=None, pre_transform=build_relation_graph, 
                 query_types=None, union_type="", train_patterns=None, name = None, **kwargs):
        # 保存路径
        self.root = root 
        self.name = name
        self.transform = transform
        self.pre_transform = pre_transform
        self.train_patterns = train_patterns
        
        self.query_types = query_types
        self.union_type = union_type

        # 从 config/kwargs 中读取自定义的 sqe 文件名（在 super().__init__ 之前设置）
        # 以便 process() 能使用这些文件名来查找数据
        self.train_file = kwargs.pop("train_file", None)
        self.valid_file = kwargs.pop("valid_file", None)
        self.test_file = kwargs.pop("test_file", None)

        # 2. 手动初始化数据加载，替代 PyG 的自动 process()
        self._load_data()

    def set_query_types(self):
        """设置查询类型"""
        query_types = self.query_types or self.struct2type.values()
        new_query_types = []
        for query_type in query_types:
            if query_type.endswith("_ood"):
                query_type = query_type[:-4]
            if query_type.endswith("-DNF"):
                query_type = query_type[:-4]
            # 只保留不含 u 和 n 的类型
            if "u" in query_type or "n" in query_type:
                continue
            if query_type not in new_query_types:
                new_query_types.append(query_type)
        self.id2type = sorted(new_query_types)
        self.type2id = {t: i for i, t in enumerate(self.id2type)}

    def _load_data(self):
        """核心加载逻辑"""
        self.set_query_types()
        
        # 直接使用 root 路径
        path = self.root
        print("================================================================")
        print(f"DEBUG: 正在从该目录加载基础数据: {path}")

        # 加载 id2ent.pkl, id2rel.pkl
        with open(os.path.join(path, "id2ent.pkl"), "rb") as fin:
            entity_vocab = pickle.load(fin)
        with open(os.path.join(path, "id2rel.pkl"), "rb") as fin:
            relation_vocab = pickle.load(fin)

        # train.txt 构建图结构：
        triplets = []
        train_path = os.path.join(path, "train.txt")
        
        if os.path.exists(train_path):
            with open(train_path) as fin:
                for line in fin:
                    h, r, t = [int(x) for x in line.split()]
                    triplets.append((h, t, r))

        if len(triplets) > 0:
            edges = torch.tensor([[t[0], t[1]] for t in triplets], dtype=torch.long).t()
            edge_types = torch.tensor([t[2] for t in triplets], dtype=torch.long)
            self.train_graph = Data(edge_index=edges, edge_type=edge_types, 
                                num_nodes=len(entity_vocab), num_relations=len(relation_vocab), 
                                inverse_rel_plus_one=True)
        else:
            print("Warning: 未找到 train.txt，将构建空图 (仅用于推理时如果不依赖全图结构则无所谓)")
            self.train_graph = Data(edge_index=torch.zeros((2, 0), dtype=torch.long), 
                                edge_type=torch.zeros(0, dtype=torch.long),
                                num_nodes=len(entity_vocab), num_relations=len(relation_vocab), 
                                inverse_rel_plus_one=True)

        self.valid_graph = self.train_graph
        self.test_graph = self.train_graph
        
        if self.pre_transform is not None:
            self.train_graph = self.pre_transform(self.train_graph)

        # 4. 处理测试文件路径
        if self.test_file:
            # 逻辑：如果 test_file 是绝对路径，直接用
            # 如果是文件名，拼接到 root 下
            if os.path.isabs(self.test_file):
                test_sqe_file = self.test_file
            else:
                test_sqe_file = os.path.join(path, "test", self.test_file)

            print("================================================================")
            print(f"DEBUG: 正在加载测试文件: {test_sqe_file}")
            
            if os.path.exists(test_sqe_file):
                self._process_test_sqe_queries(test_sqe_file)
            else:
                raise FileNotFoundError(f"测试文件不存在: {test_sqe_file}")
        else:
            # 如果没传 test_file，可能是在做 pre-processing 此时不报错
            pass

    def _process_test_sqe_queries(self, test_file_path):
        """只处理测试查询文件"""
        queries = []
        types = []
        easy_answers = []
        hard_answers = []
        
        print(f"从 {test_file_path} 加载测试 SQE查询...")
        
        if test_file_path.endswith('.json'):
            with open(test_file_path, "r", encoding='utf-8') as fin:
                sqe_queries_data = json.load(fin)
        else:
            with open(test_file_path, "rb") as fin:
                sqe_queries_data = pickle.load(fin)

        # 构建查询结构字符串到具体查询列表的映射
        type2queries = defaultdict(list)
        for query_struct, query_data in sqe_queries_data.items():
            if query_struct in self.struct2type:
                query_type = self.struct2type[query_struct]
                if query_type.endswith("_ood"):
                    query_type = query_type[:-4]
                if query_type.endswith("-DNF"):
                    query_type = query_type[:-4]
                # 只保留不含 u 和 n 的类型
                if "u" in query_type or "n" in query_type:
                    continue
                if query_type in self.type2id:
                    for concrete_query, answers in query_data.items():
                        type2queries[query_type].append({
                            'query_str': concrete_query,
                            'answers': answers
                        })

        # 修正答案分配逻辑 - 根据您的新要求
        query2easy_answers = {}
        query2hard_answers = {}
        for query_struct, query_data in sqe_queries_data.items():
            for concrete_query, answers in query_data.items():
                if isinstance(answers, dict):
                    # 获取训练答案作为 easy_answer
                    train_ans = answers.get('train_answers', [])
                    
                    # 优先使用 test_answers，如果没有则使用 valid_answers
                    test_ans = answers.get('test_answers', [])
                    if not test_ans:
                        test_ans = answers.get('valid_answers', [])
                    
                    # 确保答案是整数列表
                    if train_ans and isinstance(train_ans[0], str):
                        train_ans = [int(x) for x in train_ans]
                    if test_ans and isinstance(test_ans[0], str):
                        test_ans = [int(x) for x in test_ans]
                    
                    # easy_answer = train_answers
                    easy_ans = train_ans
                    
                    # hard_answer = test_answers - train_answers (差集)
                    hard_ans = list(set(test_ans) - set(train_ans))

                else:
                    # 简化格式：直接是答案列表，全部作为 easy_answer，没有 hard_answer
                    easy_ans = answers
                    if easy_ans and isinstance(easy_ans[0], str):
                        easy_ans = [int(x) for x in easy_ans]
                    hard_ans = []
                    print(f"警告: 查询 {concrete_query} 使用简化格式，全部答案作为 easy_answer")
                
                query2easy_answers[concrete_query] = easy_ans
                query2hard_answers[concrete_query] = hard_ans

        num_sample = sum([len(qs) for qs in type2queries.values()])
        print(f"总共找到 {num_sample} 个查询")
        
        pbar = tqdm(desc=f"处理测试 SQE查询", total=num_sample)
        queries_processed = 0
        
        for query_type in type2queries:
            for query_info in type2queries[query_type]:
                query_str = query_info['query_str']

                # 将SQE字符串转换为Query对象
                try:
                    query = Query.from_sqe(query_str)
                except Exception as e:
                    print(f"警告: 解析SQE查询 `{query_str}` 失败: {e}")
                    continue

                easy_answer_list = query2easy_answers.get(query_str, [])
                hard_answer_list = query2hard_answers.get(query_str, [])
                
                # 检查是否有答案
                if not easy_answer_list and not hard_answer_list:
                    print(f"警告: 查询 {query_str} 没有任何答案")
                    continue
                    
                easy_answers.append(easy_answer_list)
                hard_answers.append(hard_answer_list)
                queries.append(query)
                types.append(self.type2id[query_type])
                queries_processed += 1
                pbar.update(1)

        print(f"成功处理 {queries_processed} 个查询")
        print(f"easy_answer 分布: {len([x for x in easy_answers if x])} 个查询有 easy_answer")
        print(f"hard_answer 分布: {len([x for x in hard_answers if x])} 个查询有 hard_answer")
        # print(f"hard_answer 总数: {sum(len(x) for x in hard_answers)} 个答案")

        self.queries = queries
        self.types = types
        self.easy_answers = easy_answers
        self.hard_answers = hard_answers
        self.num_samples = [0, 0, len(queries)]  # 训练0，验证0，测试len(queries)
        self.max_query_length = max([len(q) for q in queries]) if queries else 0


    def _load_queries(self, path):
        with open(path, "r") as f:
            queries = json.load(f)
        self.queries = []
        self.types = []
        for q in queries:
            # 如果SQE格式有type字段，直接用
            if "query_type" in q:
                self.types.append(q["query_type"])
            else:
                # 否则根据query结构推断类型（需补充推断逻辑）
                self.types.append(self._infer_query_type(q))
            self.queries.append(q)

    def _infer_query_type(self, query):
        # 根据SQE query结构推断类型，需根据你的数据格式补充
        # 示例：如果query里有"intersections"字段，则为"2i"
        if "intersections" in query:
            return "2i"
        elif "path" in query:
            return "1p"
        # ...更多类型推断...
        return "unknown"

    def __getitem__(self, index):
        """获取单个查询项"""
        query = self.queries[index]
        easy_answer = torch.tensor(list(self.easy_answers[index]), dtype=torch.long)
        hard_answer = torch.tensor(list(self.hard_answers[index]), dtype=torch.long)
        return {
            "query": F.pad(query, (0, self.max_query_length - len(query)), value=query.stop),
            "type": self.types[index],
            "easy_answer": index_to_mask(easy_answer, self.train_graph.num_nodes),
            "hard_answer": index_to_mask(hard_answer, self.train_graph.num_nodes),
        }

    def __len__(self):
        return len(self.queries)

    def split(self):
        """分割数据集"""
        offset = 0
        splits = []
        for num_sample in self.num_samples:
            split = torch_data.Subset(self, range(offset, offset + num_sample))
            splits.append(split)
            offset += num_sample
        return splits

    def __repr__(self):
        return "%s()" % (self.name)

    @property
    def num_relations(self):
        return int(self.train_graph.num_relations)

    @property
    # def raw_dir(self):
    #     return os.path.join(self.root, self.name)

    # @property
    # def processed_dir(self):
    #     return os.path.join(self.root, self.name)

    def processed_file_names(self):
        return ["data.pt"]


class FB15kLogicalQuery(LogicalQueryDataset):
    name = "FB15k-betae"
    url = "http://snap.stanford.edu/betae/KG_data.zip"
    md5 = "d54f92e2e6a64d7f525b8fe366ab3f50"


class FB15k237LogicalQuery(LogicalQueryDataset):
    name = "FB15k-237-betae"
    url = "http://snap.stanford.edu/betae/KG_data.zip"
    md5 = "d54f92e2e6a64d7f525b8fe366ab3f50"


class NELL995LogicalQuery(LogicalQueryDataset):
    name = "NELL-betae"
    url = "http://snap.stanford.edu/betae/KG_data.zip"
    md5 = "d54f92e2e6a64d7f525b8fe366ab3f50"