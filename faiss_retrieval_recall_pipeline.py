import os
import re
import json
import faiss
import torch
from tqdm import tqdm
import numpy as np
from typing import List, Tuple, Dict
import argparse


def parse_args():
    parser = argparse.ArgumentParser(description='FAISS检索系统参数')
    parser.add_argument('--embedding-path', type=str,
                       default="embedding_filtered.pth",
                       help='训练集embedding路径')
    parser.add_argument('--label-path', type=str,
                       default="labels.txt",
                       help='训练集标签路径')
    parser.add_argument('--embedding-path-dir', type=str,
                       default="",
                       help='包含多个embedding.pth和label.txt文件的目录')
    parser.add_argument('--test-embedding-path', type=str,
                       default="=embedding_filtered.pth",
                       help='测试集embedding路径')
    parser.add_argument('--test-labels-path', type=str,
                       default="labels_filtered.txt",
                       help='测试集标签路径')
    parser.add_argument('--output-path', type=str,
                       default="test_output.jsonl",
                       help='输出结果路径')
    parser.add_argument('--index-path', type=str,
                       default="",
                       help='索引保存/加载路径')
    parser.add_argument('--index-type', type=str,
                       default="FlatIP",
                       choices=["FlatL2", "FlatIP"],
                       help='索引类型: FlatL2 (L2距离) 或 FlatIP (内积)')
    parser.add_argument('--gpu-loading', type=int,
                       default=1,
                       help='是否使用GPU加载索引。1: GPU加载，0: CPU加载')
    parser.add_argument('--top-k', type=int,
                       default=1,
                       help='检索的top-K数量，默认10')
    parser.add_argument('--batch-size', type=int,
                       default=64,
                       help='批量处理大小，默认16')
    args = parser.parse_args()
    return args


class FaissIndexGPU:
    def __init__(self,
                 embedding_path: str = "",
                 label_path: str = "",
                 index_type: str = "FlatIP",
                 m: int = 32,
                 ef_construction: int = 64,
                 ef_search: int = 32,
                 embedding_dir: str = "",
                 gpu_loading: bool = True,
                 top_k: int = 5
                 ):
        self.embedding_path = embedding_path
        self.label_path = label_path
        self.index_type = index_type
        self.m = m
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.embedding_dir = embedding_dir
        self.gpu_loading = gpu_loading
        self.top_k = top_k

        self.embeddings = None
        self.labels = None
        self.label_id_to_label = None
        self.dim = None
        self.num_embeddings = None
        self.resources = self._init_gpu_resources() if self.gpu_loading else None
        self.index = None

        if self.embedding_dir and os.path.exists(self.embedding_dir):
            self._batch_load_from_directory()
        elif self.embedding_path and os.path.exists(self.embedding_path):
            self.labels = self._load_labels()
            self.label_id_to_label = {i: self.labels[i] for i in range(len(self.labels))}
            self._build_new_index()
        elif self.embedding_path:
            raise FileNotFoundError(f"embedding文件不存在: {self.embedding_path}")

    def _load_labels(self) -> List[str]:
        if not os.path.exists(self.label_path):
            raise FileNotFoundError(f"label文件不存在: {self.label_path}")
        with open(self.label_path, "r", encoding="utf-8") as f:
            return [line.strip() for line in f.readlines()]

    def _batch_load_from_directory(self):
        all_files = os.listdir(self.embedding_dir)
        embedding_files = [f for f in all_files if f.endswith('.pth')]

        if not embedding_files:
            raise ValueError(f"在目录 {self.embedding_dir} 中未找到.pth文件")

        all_embeddings = []
        all_labels = []

        for embedding_file in tqdm(embedding_files, desc="加载embedding文件"):
            embedding_path = os.path.join(self.embedding_dir, embedding_file)
            label_filename = re.sub(r'index_.*\.pth$', 'labels.txt', embedding_file)
            label_path = os.path.join(self.embedding_dir, label_filename)

            if not os.path.exists(label_path):
                print(f"警告: 未找到与 {embedding_file} 对应的label文件 {label_filename}")
                continue

            try:
                embedding_tensor = torch.load(embedding_path, map_location="cpu")
                if not isinstance(embedding_tensor, torch.Tensor):
                    print(f"警告: {embedding_file} 不是torch.Tensor类型")
                    continue
                all_embeddings.append(embedding_tensor.numpy().astype(np.float32))
            except Exception as e:
                print(f"加载 {embedding_file} 时出错: {str(e)}")
                continue

            try:
                with open(label_path, "r", encoding="utf-8") as f:
                    labels = [line.strip() for line in f.readlines()]
                    if len(labels) != embedding_tensor.shape[0]:
                        print(f"警告: {embedding_file} 的label数量({len(labels)})与embedding数量({embedding_tensor.shape[0]})不匹配")
                        continue
                    all_labels.extend(labels)
            except Exception as e:
                print(f"加载 {label_filename} 时出错: {str(e)}")
                if all_embeddings:
                    all_embeddings.pop()
                continue

        if not all_embeddings:
            raise ValueError(f"在目录 {self.embedding_dir} 中未能加载任何有效的embedding文件")

        self.embeddings = np.concatenate(all_embeddings, axis=0)
        self.labels = all_labels
        self.dim = self.embeddings.shape[1]
        self.num_embeddings = self.embeddings.shape[0]
        self.label_id_to_label = {i: self.labels[i] for i in range(len(self.labels))}

        self._build_index_from_embeddings()

    def _build_index_from_embeddings(self):
        d = self.embeddings.shape[1]
        if self.index_type == "FlatL2":
            cpu_index = faiss.IndexFlatL2(d)
        elif self.index_type == "FlatIP":
            cpu_index = faiss.IndexFlatIP(d)
        else:
            raise ValueError(f"Only support FlatL2 and FlatIP, but got {self.index_type}")

        if self.gpu_loading:
            co = faiss.GpuMultipleClonerOptions()
            co.shard = True
            co.useFloat16 = False
            co.verbose = True
            self.index = faiss.index_cpu_to_all_gpus(cpu_index, co)
            self.index.add(self.embeddings)
            print(f"新索引构建完成：{self.num_embeddings}个向量，维度{self.dim}，使用{faiss.get_num_gpus()}个GPU")
        else:
            self.index = cpu_index
            self.index.add(self.embeddings)
            print(f"新索引构建完成：{self.num_embeddings}个向量，维度{self.dim}，使用CPU")

    @classmethod
    def load_index(cls, index_type: str, load_path: str, label_path: str, gpu_loading: bool = True, top_k: int = 5) -> "FaissIndexGPU":
        if not os.path.exists(load_path):
            raise FileNotFoundError(f"索引文件不存在: {load_path}")

        cpu_index = faiss.read_index(load_path)
        dim = cpu_index.d
        num_embeddings = cpu_index.ntotal

        instance = cls(
            embedding_path="",
            label_path=label_path,
            index_type=index_type,
            gpu_loading=gpu_loading,
            top_k=top_k
        )

        instance.dim = dim
        instance.num_embeddings = num_embeddings

        if gpu_loading:
            instance.index = faiss.index_cpu_to_all_gpus(cpu_index)
            print(f"索引加载完成：{num_embeddings}个向量，维度{dim}，使用{faiss.get_num_gpus()}个GPU")
        else:
            instance.index = cpu_index
            print(f"索引加载完成：{num_embeddings}个向量，维度{dim}，使用CPU")

        return instance

    def _build_new_index(self):
        self.embeddings = self._load_embeddings()
        self.dim = self.embeddings.shape[1]
        self.num_embeddings = self.embeddings.shape[0]

        if len(self.embeddings) != len(self.labels):
            raise ValueError(f"embedding数量({len(self.embeddings)})与label数量({len(self.labels)})不匹配")

        self._build_index_from_embeddings()

    def _load_embeddings(self) -> np.ndarray:
        embedding_tensor = torch.load(self.embedding_path, map_location="cpu")
        if not isinstance(embedding_tensor, torch.Tensor):
            raise TypeError("embedding.pth必须存储torch.Tensor")
        return embedding_tensor.numpy().astype(np.float32)

    def _init_gpu_resources(self) -> faiss.StandardGpuResources:
        res = faiss.StandardGpuResources()
        return res

    def search(self, query_embedding: np.ndarray, k: int = None, gt_label=None) -> Dict:
        if k is None:
            k = self.top_k

        if len(query_embedding.shape) == 1:
            query_embedding = query_embedding.reshape(1, -1)
        if query_embedding.shape[1] != self.dim:
            raise ValueError(f"查询向量维度不匹配：输入{query_embedding.shape[1]}，预期{self.dim}")
        if query_embedding.dtype != np.float32:
            query_embedding = query_embedding.astype(np.float32)

        distances, indices = self.index.search(query_embedding, k)

        results = {"gt_label": gt_label, "retrieval": []}
        for i in range(k):
            label_id = indices[0][i]
            distance = distances[0][i]
            label = self.label_id_to_label.get(label_id, "未知标签")
            results["retrieval"].append({
                "label_id": str(label_id),
                "label": label,
                "distance": float(distance)
            })

        results["retrieval"].sort(key=lambda x: x["distance"])
        return results

    def batch_search(self, query_embeddings: np.ndarray, k: int = None, gt_labels=None) -> List[Dict]:
        if k is None:
            k = self.top_k

        if query_embeddings.dtype != np.float32:
            query_embeddings = query_embeddings.astype(np.float32)
        distances, indices = self.index.search(query_embeddings, k)

        batch_results = []
        if gt_labels:
            assert len(gt_labels) == query_embeddings.shape[0], "number of queries and labels mismatch"
        for i in range(query_embeddings.shape[0]):
            single_results = {"gt_label": gt_labels[i] if gt_labels else None, "retrieval": []}
            for j in range(k):
                label_id = indices[i][j]
                distance = distances[i][j]
                label = self.label_id_to_label.get(label_id, "未知标签")
                single_results["retrieval"].append({
                    "label_id": str(label_id),
                    "label": label,
                    "distance": float(distance)
                })
            single_results["retrieval"].sort(key=lambda x: x["distance"])
            batch_results.append(single_results)
        return batch_results

    def save_index(self, save_path: str):
        cpu_index = faiss.index_gpu_to_cpu(self.index)
        faiss.write_index(cpu_index, save_path)
        print(f"索引已保存到：{save_path}")


if __name__ == "__main__":
    args = parse_args()
    embedding_fp = args.embedding_path
    label_fp = args.label_path
    embedding_dir = args.embedding_path_dir
    test_embedding_path = args.test_embedding_path
    test_labels_fp = args.test_labels_path
    test_infer_fp = args.output_path

    index_fp = args.index_path
    index_type = args.index_type
    gpu_loading = True if args.gpu_loading else False
    top_k = args.top_k
    batch_size = args.batch_size

    if index_fp and os.path.exists(index_fp):
        print(f"Load index from saved file {index_fp}")
        faiss_index = FaissIndexGPU.load_index(
            index_type=index_type,
            load_path=index_fp,
            label_path=label_fp,
            gpu_loading=gpu_loading,
            top_k=top_k
        )
    else:
        print("Init index")
        if embedding_dir and os.path.exists(embedding_dir):
            faiss_index = FaissIndexGPU(
                index_type=index_type,
                embedding_dir=embedding_dir,
                gpu_loading=gpu_loading,
                top_k=top_k
            )
        else:
            faiss_index = FaissIndexGPU(
                embedding_path=embedding_fp,
                label_path=label_fp,
                index_type=index_type,
                gpu_loading=gpu_loading,
                top_k=top_k
            )
        if index_fp:
            faiss_index.save_index(index_fp)

    test_embeddings = torch.load(test_embedding_path).numpy().astype(np.float32)
    with open(test_labels_fp, "r") as f:
        test_labels = [l.strip() for l in f]

    eval_result_list = []

    for batch_idx in tqdm(range(0, test_embeddings.shape[0], batch_size)):
        end_idx = min(batch_idx + batch_size, test_embeddings.shape[0])
        batch_queries = test_embeddings[batch_idx:end_idx]
        batch_labels = test_labels[batch_idx:end_idx]

        batch_results = faiss_index.batch_search(batch_queries, k=top_k, gt_labels=batch_labels)
        for single_result in batch_results:
            eval_result_list.append(json.dumps(single_result, ensure_ascii=False))

        if len(eval_result_list) % 10000 == 0:
            with open(test_infer_fp, "w", encoding="utf-8") as f:
                f.write("\n".join(eval_result_list))

    os.makedirs(os.path.dirname(test_infer_fp), exist_ok=True)
    with open(test_infer_fp, "w", encoding="utf-8") as f:
        f.write("\n".join(eval_result_list))
    print(f"检索完成，结果已保存到: {test_infer_fp}")
