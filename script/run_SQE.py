import os
import sys
import csv
import math
import time
import pprint
import glob
import copy
from itertools import islice
from tqdm import tqdm

import torch
import torch_geometric as pyg
from torch import optim
from torch import nn
from torch.nn import functional as F
from torch.utils import data as torch_data

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from ultra import datasets_query, tasks, util, query_utils
from ultra.models import Ultra
from ultra.ultraquery import UltraQuery
from ultra.query_utils import batch_evaluate, evaluate, gather_results
from ultra.variadic import variadic_softmax
from timeit import default_timer as timer

separator = ">" * 30
line = "-" * 30

def predict_and_target(model, graph, batch):
    query = batch["query"]
    query_type = batch["type"]
    easy_answer = batch["easy_answer"]
    hard_answer = batch["hard_answer"]
    
    pred = model(graph, query, symbolic_traversal=model.training)
    
    if not model.training:
        # eval 阶段
        target = (query_type, easy_answer, hard_answer)
        restrict_nodes = getattr(graph, "restrict_nodes", None)
        
        # 调用 query_utils 中的新版 batch_evaluate
        # 如果维度不匹配，这里会直接报错
        ranking, type, answer_ranking, num_easy, num_hard, num_pred = batch_evaluate(pred, target, restrict_nodes)

        # 检查是否有有效的排名
        # if len(ranking) == 0:
        #     print(f"警告: 没有生成任何排名，查询数量: {len(query)}")
        
        pred_result = (ranking, num_pred)
        target_result = (type, answer_ranking, num_easy, num_hard)
        
        return pred_result, target_result
    else:
        # train 阶段
        target = easy_answer.float()
        return pred, target

def get_dataset_type_from_filename(filename):
    """根据文件名判断数据集类型"""
    basename = os.path.basename(filename).lower()
    if "fb15k-237" in basename:
        return "FB15k-237-betae"
    elif "fb15k" in basename and "237" not in basename:
        return "FB15k-betae"
    elif "nell" in basename:
        return "NELL-betae"
    else:
        return "unknown"

def resolve_dataset_paths(cfg, config_file):
    """使用 cfg.dataset.path 解析 base path 和 raw root."""
    config_dir = os.path.dirname(os.path.abspath(config_file))
    dataset_path = os.path.expanduser(cfg.dataset.path)
    if not os.path.isabs(dataset_path):
        candidate = os.path.abspath(os.path.join(config_dir, dataset_path))
        if os.path.exists(candidate):
            dataset_path = candidate
        else:
            cur = config_dir
            found = False
            while True:
                candidate = os.path.abspath(os.path.join(cur, dataset_path))
                if os.path.exists(candidate):
                    dataset_path = candidate
                    found = True
                    break
                parent = os.path.dirname(cur)
                if parent == cur:
                    break
                cur = parent
            if not found:
                dataset_path = os.path.abspath(os.path.join(config_dir, dataset_path))
    else:
        dataset_path = os.path.abspath(dataset_path)

    if "root" in cfg.dataset and cfg.dataset.root is not None:
        dataset_root = os.path.expanduser(cfg.dataset.root)
        if not os.path.isabs(dataset_root):
            dataset_root = os.path.abspath(os.path.join(config_dir, dataset_root))
    else:
        raw_dir = os.path.join(dataset_path, "raw")
        dataset_root = raw_dir if os.path.isdir(raw_dir) else dataset_path

    cfg.dataset.path = dataset_path
    cfg.dataset.root = dataset_root
    return cfg


def resolve_runtime_paths(cfg, config_file):
    """Resolve paths before the experiment changes the working directory."""
    cfg = resolve_dataset_paths(cfg, config_file)
    config_dir = os.path.dirname(os.path.abspath(config_file))
    project_root = os.path.dirname(config_dir)

    output_dir = os.path.expanduser(cfg.output_dir)
    if not os.path.isabs(output_dir):
        output_dir = os.path.join(project_root, output_dir)
    cfg.output_dir = os.path.abspath(output_dir)

    for key in ("ultra_ckpt", "ultraquery_ckpt"):
        checkpoint = cfg.get(key)
        if checkpoint is None or checkpoint == "null":
            continue
        checkpoint = os.path.expanduser(checkpoint)
        if not os.path.isabs(checkpoint):
            checkpoint = os.path.abspath(checkpoint)
        cfg[key] = checkpoint

    return cfg


def get_files_from_split(cfg, split):
    """自动根据 split 获取标准命名的查询文件列表。"""
    if split == "test":
        if "test_files_pattern" in cfg.dataset and cfg.dataset.test_files_pattern is not None:
            pattern = cfg.dataset.test_files_pattern
            if not os.path.isabs(pattern):
                pattern = os.path.join(cfg.dataset.path, pattern)
            return sorted(glob.glob(pattern))
        patterns = [
            os.path.join(cfg.dataset.path, "test", "*_test*_queries_*.json"),
            os.path.join(cfg.dataset.path, "*_test*_queries_*.json"),
        ]
    elif split == "train":
        patterns = [
            os.path.join(cfg.dataset.path, "train", "*_train*_queries_*.json"),
            os.path.join(cfg.dataset.path, "*_train*_queries_*.json"),
        ]
    elif split == "valid":
        patterns = [
            os.path.join(cfg.dataset.path, "valid", "*_valid*_queries_*.json"),
            os.path.join(cfg.dataset.path, "*_valid*_queries_*.json"),
        ]
    else:
        return []

    return sorted({path for pattern in patterns for path in glob.glob(pattern)})

def test_multiple_files(cfg, model, device, logger):
    """测试多个文件，按数据集类型分组处理"""
    all_results = {}
    
    # 获取测试文件列表
    test_files = get_files_from_split(cfg, "test")
    
    if not test_files:
        logger.error(f"No test files found under: {os.path.join(cfg.dataset.path, 'test')}")
        return all_results
    
    logger.warning(f"Found {len(test_files)} test files")
    
    # 按数据集类型分组
    dataset_groups = {}
    for test_file in test_files:
        dataset_type = get_dataset_type_from_filename(test_file)
        if dataset_type not in dataset_groups:
            dataset_groups[dataset_type] = []
        dataset_groups[dataset_type].append(test_file)
    
    # 为每个数据集类型处理对应的图结构
    for dataset_type, files in dataset_groups.items():
        dataset_root = cfg.dataset.root
        dataset_base = cfg.dataset.path
        
        if not os.path.exists(dataset_root):
            logger.error(f"Dataset root does not exist: {dataset_root}")
            continue
        
        required_files = ["id2ent.pkl", "id2rel.pkl"]
        missing_files = []
        for req_file in required_files:
            req_path = os.path.join(dataset_root, req_file)
            if not os.path.exists(req_path):
                missing_files.append(req_file)
        
        if missing_files:
            logger.error(f"Missing required files in {dataset_root}: {missing_files}")
            continue
        
        base_dataset_config = copy.deepcopy(cfg.dataset)
        base_dataset_config.update({
            'root': dataset_root,
            'path': dataset_base,
            'train_file': None,
            'valid_file': None,
            'test_file': None,
            'name': dataset_type
        })
        
        # 处理这个数据集类型的所有测试文件
        for test_file in files:
            logger.warning(separator)
            logger.warning(f"Testing file: {os.path.basename(test_file)}")
            
            try:
                # 为每个测试文件创建数据集配置
                dataset_config = copy.deepcopy(base_dataset_config)
                dataset_config.update({
                    'test_file': test_file
                })
                
                # 创建数据集实例
                logger.warning(f"Loading dataset from: {dataset_root} (test files from {cfg.dataset.path}/test)")
                dataset = datasets_query.LogicalQueryDataset(**dataset_config)
                
                # 获取测试数据
                _, _, test_data = dataset.split()
                test_graph = dataset.test_graph
                
                print("获取测试数据完成")
                logger.warning(f"Loaded {len(test_data)} test queries")
                
                print("=========================运行测试============================")
                # 运行测试
                start = timer()
                metrics = test(cfg, model, test_graph, test_data, query_id2type=dataset.id2type, device=device, logger=logger)
                end = timer()
                
                # 存储结果
                all_results[os.path.basename(test_file)] = {
                    'metrics': metrics,
                    'time': end - start,
                    'dataset_type': dataset_type
                }
                
                logger.warning(f"测试 {os.path.basename(test_file)}文件所用时间为: {end - start:.2f}s")
                logger.warning(f"最终结果: MRR={metrics.get('mrr', 0):.4f}")
                
            except Exception as e:
                logger.error(f"Error testing file {test_file}: {str(e)}")
                import traceback
                logger.error(traceback.format_exc())
                all_results[os.path.basename(test_file)] = {
                    'metrics': {'error': str(e)},
                    'time': 0,
                    'dataset_type': dataset_type
                }
    
    return all_results

def save_combined_results(all_results, results_file, logger):
    """保存所有测试文件的合并结果"""
    if util.get_rank() == 0:
        # 按数据集类型分组计算平均指标
        dataset_results = {}
        
        for test_file, result in all_results.items():
            dataset_type = result.get('dataset_type', 'unknown')
            if dataset_type not in dataset_results:
                dataset_results[dataset_type] = []
            dataset_results[dataset_type].append(result)
        
        # 计算每个数据集的平均指标
        for dataset_type, results in dataset_results.items():
            successful_results = [r for r in results if 'error' not in r['metrics']]
            
            if successful_results:
                avg_metrics = {}
                metric_counts = {}
                
                for result in successful_results:
                    metrics = result['metrics']
                    for key, value in metrics.items():
                        # 只处理数值类型的指标
                        if isinstance(value, (int, float)):
                            if key not in avg_metrics:
                                avg_metrics[key] = 0
                                metric_counts[key] = 0
                            avg_metrics[key] += value
                            metric_counts[key] += 1
                        else:
                            # 对于非数值类型的指标，直接使用第一个值
                            if key not in avg_metrics:
                                avg_metrics[key] = value
                
                # 计算数值类型指标的平均值
                for key in list(avg_metrics.keys()):
                    if key in metric_counts:  # 只有数值类型的指标才会在metric_counts中
                        avg_metrics[key] = avg_metrics[key] / metric_counts[key]
                
                # 添加数据集信息
                avg_metrics['dataset'] = f'{dataset_type}_combined'
                
                # 写入文件
                dataset_results_file = results_file.replace('.csv', f'_{dataset_type}.csv')
                query_utils.print_metrics_to_file(avg_metrics, dataset_results_file)
                
                logger.warning(separator)
                logger.warning(f"Combined results for {dataset_type}:")
                query_utils.print_metrics(avg_metrics, logger)
        
        # 保存详细结果
        detailed_file = results_file.replace('.csv', '_detailed.csv')
        with open(detailed_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['test_file', 'dataset_type', 'mrr', 'hits@1', 'hits@3', 'hits@10', 'time', 'status'])
            for test_file, result in all_results.items():
                metrics = result['metrics']
                dataset_type = result.get('dataset_type', 'unknown')
                if 'error' in metrics:
                    writer.writerow([
                        test_file,
                        dataset_type,
                        0, 0, 0, 0,
                        result['time'],
                        f"Error: {metrics['error']}"
                    ])
                else:
                    writer.writerow([
                        test_file,
                        dataset_type,
                        metrics.get('mrr', 0),
                        metrics.get('hits@1', 0),
                        metrics.get('hits@3', 0),
                        metrics.get('hits@10', 0),
                        result['time'],
                        'Success'
                    ])
        
        logger.warning(f"Detailed results saved to: {detailed_file}")

        
@torch.no_grad()
def test(cfg, model, test_graph, test_data, query_id2type, device, logger, return_metrics=False):
    """测试函数"""
    # 添加调试信息
    print("=======以下为调试数据信息========")
    logger.info(f"测试数据长度: {len(test_data)}")
    logger.info(f"测试图节点数: {test_graph.num_nodes}")
    logger.info(f"测试图边数: {test_graph.num_edges}")
    
    if len(test_data) == 0:
        logger.error("测试数据为空！")
        return {}  # 返回空指标
    
    # 如果测试数据为空，直接返回空指标
    if len(test_data) == 0:
        logger.warning("No test data available")
        return {'mrr': 0, 'hits@1': 0, 'hits@3': 0, 'hits@10': 0}
    
    world_size = util.get_world_size()
    rank = util.get_rank()

    sampler = torch_data.DistributedSampler(test_data, world_size, rank)
    test_loader = torch_data.DataLoader(test_data, cfg.train.batch_size, sampler=sampler)

    model.eval()
    preds, targets = [], []
    all_types = []
    
    # 添加调试信息
    logger.warning(f"开始测试，共有 {len(test_data)} 个查询")
    
    for batch in tqdm(test_loader, desc=f"Testing {len(test_data)} samples"):
        if device.type == "cuda":
            test_graph = test_graph.to(device)
            batch = query_utils.cuda(batch, device=device)
        
        try:
            predictions, target = predict_and_target(model, test_graph, batch)
            preds.append(predictions)
            targets.append(target)
            all_types.append(batch["type"])
        except Exception as e:
            logger.error(f"处理批次时出错: {e}")
            continue
    
    if not preds:  # 如果没有预测结果
        logger.warning("没有生成任何预测结果")
        return {'mrr': 0, 'hits@1': 0, 'hits@3': 0, 'hits@10': 0}
    
    # 添加调试信息
    print("=========================生成测试结果============================")
    logger.warning(f"生成的预测数量: {len(preds)}")
    
    pred = query_utils.cat(preds)
    target = query_utils.cat(targets)
    types = query_utils.cat(all_types)

    # 添加调试信息
    logger.warning(f"预测张量形状: {pred[0].shape if isinstance(pred, tuple) else pred.shape}")
    logger.warning(f"类型张量形状: {types.shape}")

    target_with_types = (types, target[1], target[2], target[3])
    
    pred, target = gather_results(pred, target_with_types, rank, world_size, device)
    
    metrics = {}
    if rank == 0:
        # 检查是否有有效的排名结果
        if len(pred[0]) == 0:
            logger.warning("没有有效的排名结果，所有指标设为0")
            metrics = {'mrr': 0, 'hits@1': 0, 'hits@3': 0, 'hits@10': 0}
        else:
            metrics = evaluate(pred, target, cfg.task.metric, query_id2type)
            query_utils.print_metrics(metrics, logger)
    else:
        metrics['mrr'] = (1 / pred[0].float()).mean().item() if len(pred[0]) > 0 else 0.0
    util.synchronize()
    return metrics




if __name__ == "__main__":
    import pickle
    
    args, vars = util.parse_args()
    cfg = util.load_config(args.config, context=vars)
    cfg = resolve_runtime_paths(cfg, args.config)
    working_dir = util.create_working_directory(cfg)

    torch.manual_seed(args.seed + util.get_rank())

    script_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.join(script_root, "output")
    os.makedirs(output_dir, exist_ok=True)

    dataset_name = getattr(cfg.dataset, 'name', None) or os.path.basename(cfg.dataset.path)
    if isinstance(dataset_name, str):
        # 保留数据集名区分 FB15k 和 FB15k-237，同时去掉 -betae 后缀
        dataset_short = dataset_name.replace('-betae', '')
        dataset_short = dataset_short.replace(' ', '_')
    else:
        dataset_short = 'dataset'
    timestamp = time.strftime('%Y-%m-%d')
    log_file = os.path.join(output_dir, f"{dataset_short}_not_u_not_n_{timestamp}.txt")

    logger = util.get_root_logger(log_file=log_file)
    if util.get_rank() == 0:
        logger.warning("Random seed: %d" % args.seed)
        logger.warning("Config file: %s" % args.config)
        logger.warning(pprint.pformat(cfg))
    
    device = util.get_device(cfg)
    results_file = os.path.join(output_dir, f"{dataset_short}_not_u_not_n_{timestamp}.csv")
    
    # 创建模型
    model = UltraQuery(
        model=Ultra(
            rel_model_cfg=cfg.model.model.relation_model,
            entity_model_cfg=cfg.model.model.entity_model,
        ),
        logic=cfg.model.logic,
        dropout_ratio=cfg.model.dropout_ratio,
        threshold=cfg.model.threshold,
        more_dropout=cfg.model.get('more_dropout', 0.0),
    )

    # 加载预训练权重
    if "ultra_ckpt" in cfg and cfg.ultra_ckpt is not None and cfg.ultra_ckpt != "null":
        state = torch.load(cfg.ultra_ckpt, map_location="cpu")
        model.model.model.load_state_dict(state["model"])

    if "ultraquery_ckpt" in cfg and cfg.ultraquery_ckpt is not None and cfg.ultraquery_ckpt != "null":
        state = torch.load(cfg.ultraquery_ckpt, map_location="cpu")
        model.load_state_dict(state["model"])
    
    model = model.to(device)
    
    # 测试多个文件
    if util.get_rank() == 0:
        logger.warning(separator)
        logger.warning("Testing multiple files")
    
    all_results = test_multiple_files(cfg, model, device, logger)
    
    # 保存合并结果
    save_combined_results(all_results, results_file, logger)
