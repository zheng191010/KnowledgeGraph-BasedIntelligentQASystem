#!/usr/bin/env python3
# coding: utf-8
# File: build_medicalgraph_v2.py
# Description: 基于清洗后CSV文件构建医疗知识图谱
#
# 数据流：
#   medical.json ──► data_builder.py ──► kg_data/*.csv（清洗后关系数据）
#                                              ↓
#                         build_medicalgraph_v2.py（本文件）
#                         ├── 节点属性：从 medical.json 读取（desc/cause/prevent等）
#                         └── 关系数据：从 kg_data/*.csv 读取（已完成清洗去重）
#                                              ↓
#                                           Neo4j

import os
import json
import csv
from py2neo import Graph, Node

# ================================================================
# 配置
# ================================================================
CUR_DIR    = os.path.dirname(os.path.abspath(__file__))
JSON_PATH  = os.path.join(CUR_DIR, 'medical.json')   # 原始数据（用于读取疾病属性）
CSV_DIR    = os.path.join(CUR_DIR)         # 清洗后CSV目录

NEO4J_URI  = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASS = "zytneo4j"


class MedicalGraphBuilder:
    def __init__(self):
        print('正在连接 Neo4j...')
        self.g = Graph(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))
        print('连接成功 ✓')

    # ================================================================
    # Step 1：从 medical.json 读取疾病属性字典
    # ================================================================
    def load_disease_attrs(self):
        """
        从原始 medical.json 提取疾病属性字段，构建 {name: attrs} 字典。
        关系数据不在此处处理，由 CSV 负责。
        """
        print('\n[Step 1] 从 medical.json 读取疾病属性...')
        disease_attrs = {}

        with open(JSON_PATH, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line)
                except Exception:
                    continue

                name = (data.get('name') or '').strip()
                if not name:
                    continue

                disease_attrs[name] = {
                    'desc':          (data.get('desc')         or ''),
                    'cause':         (data.get('cause')        or ''),
                    'prevent':       (data.get('prevent')      or ''),
                    'cure_way':      (data.get('cure_way')     or ''),
                    'cure_lasttime': (data.get('cure_lasttime') or ''),
                    'cured_prob':    (data.get('cured_prob')   or ''),
                    'easy_get':      (data.get('easy_get')     or ''),
                }

        print(f'  加载疾病属性：{len(disease_attrs)} 条')
        return disease_attrs

    # ================================================================
    # Step 2：从 kg_data/ 读取清洗后的 CSV 文件
    # ================================================================
    def load_csv(self, filename):
        """读取单个 CSV 文件，返回行列表（跳过表头）"""
        path = os.path.join(CSV_DIR, filename)
        rows = []
        with open(path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(row)
        return rows

    def load_all_csv(self):
        print('\n[Step 2] 从 kg_data/ 读取清洗后 CSV 文件...')

        nodes = {
            'disease':    set(r['name'] for r in self.load_csv('kg_data/node_disease.csv')),
            'symptom':    set(r['name'] for r in self.load_csv('kg_data/node_symptom.csv')),
            'drug':       set(r['name'] for r in self.load_csv('kg_data/node_drug.csv')),
            'food':       set(r['name'] for r in self.load_csv('kg_data/node_food.csv')),
            'check':      set(r['name'] for r in self.load_csv('kg_data/node_check.csv')),
            'department': set(r['name'] for r in self.load_csv('kg_data/node_department.csv')),
        }

        edges = {
            'has_symptom':    [(r['disease'], r['symptom']) for r in self.load_csv('kg_data/edge_has_symptom.csv')],
            'recommand_drug': [(r['disease'], r['drug']) for r in self.load_csv('kg_data/edge_recommends_drug.csv')],
            'acompany_with':  [(r['disease'], r['accompany_disease']) for r in self.load_csv(
                'kg_data/edge_accompany.csv')],
            'belongs_to':     [(r['disease'], r['department']) for r in self.load_csv('kg_data/edge_belongs_to.csv')],
            'need_check':     [(r['disease'], r['check']) for r in self.load_csv('kg_data/edge_need_check.csv')],
            'do_eat':         [(r['disease'], r['food']) for r in self.load_csv('kg_data/edge_do_eat.csv')],
            'no_eat':         [(r['disease'], r['food']) for r in self.load_csv('kg_data/edge_not_eat.csv')],
            'recommand_eat':  [(r['disease'], r['food']) for r in self.load_csv('kg_data/edge_recommends_eat.csv')],
        }

        for k, v in nodes.items():
            print(f'  {k}: {len(v)} 个节点')
        for k, v in edges.items():
            print(f'  {k}: {len(v)} 条关系')

        return nodes, edges

    # ================================================================
    # Step 3：创建节点
    # ================================================================
    def create_nodes(self, nodes, disease_attrs):
        print('\n[Step 3] 创建节点...')

        # Disease 节点：写入完整属性
        total = len(nodes['disease'])
        for i, name in enumerate(nodes['disease'], 1):
            attrs = disease_attrs.get(name, {})
            node  = Node('Disease',
                         name         = name,
                         desc         = attrs.get('desc',          ''),
                         cause        = attrs.get('cause',         ''),
                         prevent      = attrs.get('prevent',       ''),
                         cure_way     = attrs.get('cure_way',      ''),
                         cure_lasttime= attrs.get('cure_lasttime', ''),
                         cured_prob   = attrs.get('cured_prob',    ''),
                         easy_get     = attrs.get('easy_get',      ''))
            self.g.create(node)
            if i % 500 == 0 or i == total:
                print(f'  Disease: {i}/{total}')

        # 其他节点：只有 name 属性
        for label, name_set in [
            ('Symptom',    nodes['symptom']),
            ('Drug',       nodes['drug']),
            ('Food',       nodes['food']),
            ('Check',      nodes['check']),
            ('Department', nodes['department']),
        ]:
            for name in name_set:
                self.g.create(Node(label, name=name))
            print(f'  {label}: {len(name_set)} 个节点 ✓')

    # ================================================================
    # Step 4：创建索引（加速关系建立）
    # ================================================================
    def create_indexes(self):
        print('\n[Step 4] 创建索引...')
        for label in ['Disease', 'Symptom', 'Drug', 'Food', 'Check', 'Department']:
            self.g.run(f'CREATE INDEX IF NOT EXISTS FOR (n:{label}) ON (n.name)')
            print(f'  索引：{label}.name ✓')

    # ================================================================
    # Step 5：创建关系边
    # ================================================================
    def create_edges(self, edges):
        print('\n[Step 5] 创建关系边...')

        rel_configs = [
            ('has_symptom',   'Disease', 'Symptom',    'disease', 'symptom'),
            ('recommand_drug','Disease', 'Drug',        'disease', 'drug'),
            ('acompany_with', 'Disease', 'Disease',     'disease', 'accompany_disease'),
            ('belongs_to',    'Disease', 'Department',  'disease', 'department'),
            ('need_check',    'Disease', 'Check',       'disease', 'check'),
            ('do_eat',        'Disease', 'Food',        'disease', 'food'),
            ('no_eat',        'Disease', 'Food',        'disease', 'food'),
            ('recommand_eat', 'Disease', 'Food',        'disease', 'food'),
        ]

        for rel_type, src_label, dst_label, src_col, dst_col in rel_configs:
            edge_list = edges.get(rel_type, [])
            count = 0
            total = len(edge_list)
            for src, dst in edge_list:
                cypher = (
                    f"MATCH (p:{src_label} {{name:'{src}'}}), "
                    f"(q:{dst_label} {{name:'{dst}'}}) "
                    f"CREATE (p)-[:{rel_type}]->(q)"
                )
                try:
                    self.g.run(cypher)
                    count += 1
                except Exception as e:
                    pass
            print(f'  {rel_type}: {count}/{total} 条 ✓')

    # ================================================================
    # 主流程
    # ================================================================
    def build(self):
        print('=' * 55)
        print('  医疗知识图谱构建（基于清洗后CSV数据）')
        print('=' * 55)

        # 清空旧图谱
        print('\n[准备] 清空旧图谱...')
        self.g.run('MATCH (n) DETACH DELETE n')
        print('  清空完成 ✓')

        disease_attrs     = self.load_disease_attrs()
        nodes, edges      = self.load_all_csv()
        self.create_nodes(nodes, disease_attrs)
        self.create_indexes()
        self.create_edges(edges)

        print('\n' + '=' * 55)
        print('  医疗知识图谱构建完成 ✓')
        print('=' * 55)

        # 验证
        node_count = self.g.run('MATCH (n) RETURN count(n) AS c').data()[0]['c']
        edge_count = self.g.run('MATCH ()-[r]->() RETURN count(r) AS c').data()[0]['c']
        print(f'  节点总数：{node_count}')
        print(f'  关系总数：{edge_count}')


if __name__ == '__main__':
    builder = MedicalGraphBuilder()
    builder.build()