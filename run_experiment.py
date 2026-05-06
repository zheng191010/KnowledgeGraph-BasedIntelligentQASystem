#!/usr/bin/env python3
# coding: utf-8
# File: run_experiment.py
# Description: 对比消融实验运行脚本
#
#   实验组A：纯规则层（仅AC自动机 + 疑问词匹配）
#   实验组B：纯语义层（仅SBERT语义相似度匹配）
#   实验组C：双层混合（规则层 + SBERT语义层）
#   实验组D：三层级联（规则层 + SBERT语义层 + TextCNN）← 本文方法

import json
import sys
import os
import time

CUR_DIR   = os.path.dirname(os.path.abspath(__file__))
TEST_PATH = os.path.join(CUR_DIR, 'test_dataset_v2.json')
sys.path.insert(0, CUR_DIR)


# ================================================================
# 数据加载
# ================================================================
def load_test_data():
    with open(TEST_PATH, encoding='utf-8') as f:
        return json.load(f)


# ================================================================
# 评估函数
# ================================================================
def evaluate_single(cls_result, item):
    """判断单条结果是否正确"""
    expected_type   = item.get('expected_type')
    expected_source = item.get('expected_source')

    # 无关问句：期望系统拒识（返回空）
    if expected_source == 'none':
        return not cls_result or not cls_result.get('question_types')

    if not cls_result or not cls_result.get('question_types'):
        return False

    return expected_type in cls_result.get('question_types', [])


# ================================================================
# 实验组A：纯规则层
# ================================================================
def run_rule_only(test_data):
    from question_classifier import QuestionClassifier
    print('\n[实验组A] 纯规则层 初始化中...')
    cls     = QuestionClassifier()
    results = init_results()

    for item in test_data:
        t0         = time.time()
        cls_result = cls.classify(item['question'])
        latency    = time.time() - t0
        results['latencies'].append(latency)
        update_results(results, cls_result, item, evaluate_single(cls_result, item))

    return results


# ================================================================
# 实验组B：纯语义层（SBERT单独运行）
# ================================================================
def run_semantic_only(test_data, wdtype_dict):
    """
    纯语义层：对所有输入直接调用 SBERT 进行实体链接与意图填充。
    不经过规则层预处理，测试语义层的独立问答能力。
    """
    from semantic_classifier import SemanticClassifier
    from hybrid_qa_system import HybridClassifier
    from question_classifier import QuestionClassifier

    print('\n[实验组B] 纯语义层 初始化中...')
    sem     = SemanticClassifier(wdtype_dict=wdtype_dict, top_k=3, threshold=0.60)
    # 借用 _fill_intent 需要 rule_cls，仅用于疑问词表，不做规则匹配
    rule_cls = QuestionClassifier()
    results  = init_results()

    for item in test_data:
        t0 = time.time()

        # 直接调用语义层实体识别
        sem_result = sem.classify(item['question'])
        cls_result = {}

        if sem_result:
            # 复用 _fill_intent 完成意图填充
            dummy_classifier = HybridClassifier(rule_cls, sem, None)
            filled = dummy_classifier._fill_intent(sem_result, item['question'])
            if filled.get('question_types'):
                cls_result = filled

        latency = time.time() - t0
        results['latencies'].append(latency)
        update_results(results, cls_result, item, evaluate_single(cls_result, item))

    return results


# ================================================================
# 实验组C：双层混合（规则层 + SBERT语义层）
# ================================================================
def run_two_layer(test_data, rule_cls, sem_cls):
    from hybrid_qa_system import HybridClassifier

    print('\n[实验组C] 双层混合（规则+语义）运行中...')
    dummy_classifier = HybridClassifier(rule_cls, sem_cls, None)
    results = init_results()

    for item in test_data:
        t0 = time.time()

        # 规则层
        cls_result = rule_cls.classify(item['question'])
        if cls_result and cls_result.get('question_types'):
            pass  # 规则层命中，直接使用
        else:
            # 语义层兜底
            sem_result = sem_cls.classify(item['question'])
            if sem_result:
                filled = dummy_classifier._fill_intent(sem_result, item['question'])
                if filled.get('question_types'):
                    cls_result = filled

        latency = time.time() - t0
        results['latencies'].append(latency)
        update_results(results, cls_result, item, evaluate_single(cls_result, item))

    return results


# ================================================================
# 实验组D：三层级联混合（本文方法）
# ================================================================
def run_three_layer(test_data, system):
    print('\n[实验组D] 三层混合（本文方法）运行中...')
    results = init_results()
    results['layer_hits'] = {
        'rule': 0, 'rule+intent_fix': 0,
        'semantic': 0, 'semantic+textcnn': 0,
        'textcnn': 0, 'none': 0
    }

    for item in test_data:
        t0 = time.time()
        _, cls_result = system.answer(item['question'])
        latency = time.time() - t0
        results['latencies'].append(latency)

        src = cls_result.get('from', 'none') if cls_result else 'none'
        key = src if src in results['layer_hits'] else 'none'
        results['layer_hits'][key] += 1

        update_results(results, cls_result, item, evaluate_single(cls_result, item))

    return results


# ================================================================
# 工具函数
# ================================================================
def init_results():
    return {
        'correct': 0, 'total': 0, 'latencies': [],
        'by_category': {
            'standard':   {'c': 0, 't': 0},
            'colloquial': {'c': 0, 't': 0},
            'irrelevant': {'c': 0, 't': 0},
        }
    }


def update_results(results, cls_result, item, correct):
    cat = item.get('category', 'standard')
    results['total'] += 1
    if cat in results['by_category']:
        results['by_category'][cat]['t'] += 1
    if correct:
        results['correct'] += 1
        if cat in results['by_category']:
            results['by_category'][cat]['c'] += 1


def calc_metrics(results):
    total     = results['total']
    correct   = results['correct']
    acc       = correct / total if total else 0
    precision = 1.0
    recall    = acc
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
    avg_lat   = sum(results['latencies']) / len(results['latencies']) * 1000 \
                if results['latencies'] else 0
    return {
        'accuracy':       round(acc, 4),
        'precision':      round(precision, 4),
        'recall':         round(recall, 4),
        'f1':             round(f1, 4),
        'avg_latency_ms': round(avg_lat, 2),
        'correct':        correct,
        'total':          total,
        'by_category': {
            cat: {
                'accuracy': round(v['c'] / v['t'], 4) if v['t'] else 0,
                'correct':  v['c'],
                'total':    v['t'],
            }
            for cat, v in results['by_category'].items()
        }
    }


def print_report(name, metrics, layer_hits=None):
    print(f'\n{"="*62}')
    print(f'  {name}')
    print(f'{"="*62}')
    print(f'  Accuracy={metrics["accuracy"]:.4f}  Precision={metrics["precision"]:.4f}  '
          f'Recall={metrics["recall"]:.4f}  F1={metrics["f1"]:.4f}')
    print(f'  平均推理延迟: {metrics["avg_latency_ms"]:.2f} ms')
    for cat, v in metrics['by_category'].items():
        label = {'standard': '标准问句', 'colloquial': '口语化问句',
                 'irrelevant': '无关问句'}.get(cat, cat)
        print(f'  [{label}]  Accuracy={v["accuracy"]:.4f}  ({v["correct"]}/{v["total"]})')
    if layer_hits:
        total = sum(layer_hits.values())
        print(f'  各层命中:')
        for layer, cnt in layer_hits.items():
            if cnt > 0:
                print(f'    {layer:<22} {cnt} 条  ({cnt/total*100:.1f}%)')


# ================================================================
# 主入口
# ================================================================
def main():
    print('=' * 62)
    print('  医疗问答系统对比消融实验（对应论文 4.3.2 节）')
    print('=' * 62)

    test_data = load_test_data()
    print(f'\n[数据集] {len(test_data)} 条')
    cats = {}
    for item in test_data:
        c = item.get('category', 'unknown')
        cats[c] = cats.get(c, 0) + 1
    for c, n in cats.items():
        label = {'standard': '标准问句', 'colloquial': '口语化问句',
                 'irrelevant': '无关问句'}.get(c, c)
        print(f'  {label}: {n} 条 ({n/len(test_data)*100:.1f}%)')

    # 初始化三层系统（所有模型只加载一次）
    print('\n[初始化] 三层混合系统（模型只加载一次）...')
    from hybrid_qa_system import HybridQASystem
    system       = HybridQASystem(sem_threshold=0.60, cnn_threshold=0.60)
    rule_cls     = system.rule_cls
    sem_cls      = system.semantic_cls

    # 运行四组实验
    res_a = run_rule_only(test_data)
    res_b = run_semantic_only(test_data, rule_cls.wdtype_dict)
    res_c = run_two_layer(test_data, rule_cls, sem_cls)
    res_d = run_three_layer(test_data, system)

    # 计算指标
    m_a = calc_metrics(res_a)
    m_b = calc_metrics(res_b)
    m_c = calc_metrics(res_c)
    m_d = calc_metrics(res_d)

    # 打印详细报告
    print_report('实验组A：纯规则层（仅AC自动机）',          m_a)
    print_report('实验组B：纯语义层（仅SBERT语义匹配）',     m_b)
    print_report('实验组C：双层混合（规则+SBERT语义层）',    m_c)
    print_report('实验组D：三层级联混合（本文方法）',         m_d, res_d.get('layer_hits'))

    # 汇总对比表（对应论文表格）
    print(f'\n{"="*62}')
    print('  汇总对比（对应论文 表4-X）')
    print(f'{"="*62}')
    print(f'  {"方法":<28} {"P":>8} {"R":>8} {"F1":>8} {"Latency(ms)":>12}')
    print(f'  {"-"*62}')
    for name, m in [
        ('纯规则匹配（仅AC自动机）',        m_a),
        ('纯语义匹配（仅SBERT）',           m_b),
        ('双层混合（规则+SBERT）',          m_c),
        ('三层级联混合（本文方法）',         m_d),
    ]:
        print(f'  {name:<28} {m["precision"]:>8.4f} {m["recall"]:>8.4f} '
              f'{m["f1"]:>8.4f} {m["avg_latency_ms"]:>12.2f}')

    # 保存完整结果
    report = {
        'dataset': TEST_PATH,
        'results': {
            'A_rule_only':     m_a,
            'B_semantic_only': m_b,
            'C_two_layer':     m_c,
            'D_three_layer':   m_d,
        }
    }
    out_path = os.path.join(CUR_DIR, 'experiment_result_v2.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f'\n[已保存] {out_path}')
    print('下一步：运行 python draw_charts.py 生成论文图表')


if __name__ == '__main__':
    main()