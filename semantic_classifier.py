#!/usr/bin/env python3
# coding: utf-8
# File: semantic_classifier.py
# Description: 基于Sentence-BERT的语义相似度兜底分类器
#              实体列表直接从Neo4j读取（与图谱严格同步，避免词典冗余）

import os
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

MODEL_NAME = "shibing624/text2vec-base-chinese"

# Neo4j 连接配置
NEO4J_URI  = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASS = "zytneo4j"

# 向量缓存文件路径
CACHE_DIR        = os.path.dirname(os.path.abspath(__file__))
CACHE_EMBED_PATH = os.path.join(CACHE_DIR, 'entity_embeddings_cache.npy')
CACHE_LIST_PATH  = os.path.join(CACHE_DIR, 'entity_list_cache.npy')


class SemanticClassifier:
    """
    语义相似度分类器
    核心功能：将用户问句与Neo4j图谱实体进行语义匹配，
    输出最相似的实体及其类型，作为规则层的兜底补充。

    与旧版的区别：实体列表从Neo4j直接读取（约2.6万），
    而非从词典文件加载（约4.3万），避免重复计算冗余向量。
    """

    def __init__(self, wdtype_dict: dict, top_k: int = 3, threshold: float = 0.70):
        """
        参数说明:
            wdtype_dict : 从QuestionClassifier传入的词→类型映射字典（用于类型查询）
            top_k       : 返回前k个最相似实体
            threshold   : 相似度阈值，低于此值视为无法识别
        """
        print("[SemanticClassifier] 正在加载BERT模型，首次加载约需30秒...")
        self.model       = SentenceTransformer(MODEL_NAME)
        self.wdtype_dict = wdtype_dict
        self.top_k       = top_k
        self.threshold   = threshold

        # 从Neo4j加载实体列表（只计算实际入库的实体）
        self.entity_list, self.entity_types = self._load_entities_from_neo4j()

        # 预计算向量（优先读缓存）
        self.entity_embeddings = self._load_or_build_embeddings()
        print("[SemanticClassifier] 初始化完成 ✓")

    # ================================================================
    # 从 Neo4j 加载实体
    # ================================================================
    def _load_entities_from_neo4j(self):
        """
        直接从Neo4j读取已入库的实体，确保向量与图谱严格同步。
        返回:
            entity_list  : 实体名称列表
            entity_types : 对应的实体类型列表（小写label）
        """
        try:
            from py2neo import Graph
            g = Graph(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))

            entity_list  = []
            entity_types = []

            label_map = {
                'Disease':    'disease',
                'Symptom':    'symptom',
                'Drug':       'drug',
                'Food':       'food',
                'Check':      'check',
                'Department': 'department',
            }

            for label, type_str in label_map.items():
                result = g.run(f"MATCH (n:{label}) RETURN n.name AS name").data()
                for row in result:
                    name = (row.get('name') or '').strip()
                    if name:
                        entity_list.append(name)
                        entity_types.append(type_str)

            print(f"[SemanticClassifier] 从Neo4j加载 {len(entity_list)} 个实体（图谱同步）")
            return entity_list, entity_types

        except Exception as e:
            # Neo4j 不可用时回退到 wdtype_dict
            print(f"[SemanticClassifier] Neo4j不可用（{e}），回退至词典模式")
            entity_list  = list(self.wdtype_dict.keys())
            entity_types = [self.wdtype_dict[e][0] if self.wdtype_dict[e] else 'unknown'
                            for e in entity_list]
            print(f"[SemanticClassifier] 词典模式加载 {len(entity_list)} 个实体")
            return entity_list, entity_types

    # ================================================================
    # 向量缓存管理
    # ================================================================
    def _load_or_build_embeddings(self) -> np.ndarray:
        """
        优先从缓存文件加载向量，缓存不存在或实体数量变化时重新计算。
        缓存文件：entity_embeddings_cache.npy / entity_list_cache.npy
        """
        n = len(self.entity_list)

        # 检查缓存是否存在且实体列表一致
        if os.path.exists(CACHE_EMBED_PATH) and os.path.exists(CACHE_LIST_PATH):
            try:
                cached_list = np.load(CACHE_LIST_PATH, allow_pickle=True).tolist()
                if len(cached_list) == n and cached_list == self.entity_list:
                    embeddings = np.load(CACHE_EMBED_PATH)
                    print(f"[SemanticClassifier] 命中缓存，加载 {n} 个实体向量 ✓")
                    return embeddings
                else:
                    print("[SemanticClassifier] 实体列表已变更，重新计算向量...")
            except Exception:
                print("[SemanticClassifier] 缓存读取失败，重新计算向量...")

        # 重新计算
        print(f"[SemanticClassifier] 正在预计算 {n} 个实体向量，请稍候...")
        embeddings = self.model.encode(
            self.entity_list,
            batch_size=256,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        # 保存缓存
        np.save(CACHE_EMBED_PATH, embeddings)
        np.save(CACHE_LIST_PATH,  np.array(self.entity_list, dtype=object))
        print(f"[SemanticClassifier] 向量已缓存至 {CACHE_EMBED_PATH}")

        return embeddings

    # ================================================================
    # 语义检索
    # ================================================================
    def semantic_search(self, question: str) -> list:
        """
        对输入问句进行语义检索，返回top_k个最相似实体
        """
        query_embedding = self.model.encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        scores      = cosine_similarity(query_embedding, self.entity_embeddings)[0]
        top_indices = np.argsort(scores)[::-1][:self.top_k]

        results = []
        for idx in top_indices:
            score  = float(scores[idx])
            entity = self.entity_list[idx]
            etype  = self.entity_types[idx]
            # 同时查 wdtype_dict 获取完整类型列表（可能多类型）
            types  = self.wdtype_dict.get(entity, [etype])
            results.append({
                'entity': entity,
                'types':  types,
                'score':  round(score, 4)
            })

        return results

    # ================================================================
    # 主分类接口（与规则层格式一致）
    # ================================================================
    def classify(self, question: str) -> dict:
        """
        语义兜底分类主函数，接口格式与 QuestionClassifier.classify() 保持一致
        """
        candidates = self.semantic_search(question)

        if not candidates:
            return {}

        best = candidates[0]

        if best['score'] < self.threshold:
            print(f"[SemanticClassifier] 最高相似度 {best['score']:.4f} < 阈值 {self.threshold}，放弃兜底")
            return {}

        matched_entity = best['entity']
        result = {
            'args':                {matched_entity: best['types']},
            'question_types':      [],
            'semantic_candidates': candidates,
            'from':                'semantic'
        }

        print(f"[SemanticClassifier] 语义匹配成功: '{matched_entity}' (score={best['score']:.4f})")
        return result


# ================================================================
# 混合问答入口（规则层 + 语义层协作）
# ================================================================
def hybrid_classify(rule_classifier, semantic_classifier, question: str) -> dict:
    rule_result = rule_classifier.classify(question)
    if rule_result:
        rule_result['from'] = 'rule'
        return rule_result

    print(f"[Hybrid] 规则层未命中，启用语义兜底: '{question}'")
    semantic_result = semantic_classifier.classify(question)

    if semantic_result:
        semantic_result = _fill_question_types(rule_classifier, semantic_result, question)
        return semantic_result

    return {}


def _fill_question_types(rule_classifier, semantic_result: dict, question: str) -> dict:
    types = []
    for type_ in semantic_result['args'].values():
        types += type_

    qc = rule_classifier

    if qc.check_words(qc.symptom_qwds, question) and 'disease' in types:
        semantic_result['question_types'].append('disease_symptom')
    if qc.check_words(qc.cause_qwds, question) and 'disease' in types:
        semantic_result['question_types'].append('disease_cause')
    if qc.check_words(qc.drug_qwds, question) and 'disease' in types:
        semantic_result['question_types'].append('disease_drug')
    if qc.check_words(qc.food_qwds, question) and 'disease' in types:
        deny = qc.check_words(qc.deny_words, question)
        semantic_result['question_types'].append('disease_not_food' if deny else 'disease_do_food')
    if qc.check_words(qc.prevent_qwds, question) and 'disease' in types:
        semantic_result['question_types'].append('disease_prevent')
    if qc.check_words(qc.cureway_qwds, question) and 'disease' in types:
        semantic_result['question_types'].append('disease_cureway')
    if qc.check_words(qc.check_qwds, question) and 'disease' in types:
        semantic_result['question_types'].append('disease_check')
    if qc.check_words(qc.lasttime_qwds, question) and 'disease' in types:
        semantic_result['question_types'].append('disease_lasttime')

    if not semantic_result['question_types'] and 'disease' in types:
        semantic_result['question_types'] = ['disease_desc']
    if not semantic_result['question_types'] and 'symptom' in types:
        semantic_result['question_types'] = ['symptom_disease']

    return semantic_result


# ================================================================
# 单元测试
# ================================================================
if __name__ == '__main__':
    import sys
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from question_classifier import QuestionClassifier

    print("=== 初始化规则分类器 ===")
    rule_cls = QuestionClassifier()

    print("\n=== 初始化语义分类器（从Neo4j加载实体）===")
    sem_cls = SemanticClassifier(
        wdtype_dict=rule_cls.wdtype_dict,
        top_k=3,
        threshold=0.70
    )

    test_cases = [
        "糖尿病有什么症状",
        "我头很痛是什么病",
        "血糖高了该怎么办",
        "心脏跳得很快是啥病",
        "完全无关的输入xyz123",
    ]

    print("\n=== 混合分类器测试 ===")
    print("-" * 60)
    for q in test_cases:
        result = hybrid_classify(rule_cls, sem_cls, q)
        src = result.get('from', 'none')
        print(f"问句: {q}")
        print(f"来源: [{src}]  实体: {result.get('args', {})}  意图: {result.get('question_types', [])}")
        if src == 'semantic':
            candidates = result.get('semantic_candidates', [])
            print(f"语义候选: {[(c['entity'], c['score']) for c in candidates]}")
        print("-" * 60)