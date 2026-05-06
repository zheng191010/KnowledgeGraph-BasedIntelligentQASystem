#!/usr/bin/env python3
# coding: utf-8
from py2neo import Graph


class AnswerSearcher:
    def __init__(self):
        self.g = Graph("bolt://localhost:7687", auth=("neo4j", "zytneo4j"))
        self.num_limit = 20

    def search_main(self, sqls):
        final_answers = []
        for sql_ in sqls:
            question_type = sql_['question_type']
            queries = sql_['sql']
            answers = []
            for query in queries:
                ress = self.g.run(query).data()
                answers += ress
            final_answer = self.answer_prettify(question_type, answers)
            if final_answer:
                final_answers.append(final_answer)
        return final_answers

    def answer_prettify(self, question_type, answers):
        if not answers:
            return ''
        final_answer = []

        def dedup(lst, limit=10):
            return list(dict.fromkeys(lst))[:limit]

        def safe_get(row, key, default='暂无相关信息'):
            val = row.get(key)
            if val is None or str(val).strip() in ('None', '', 'null'):
                return default
            return str(val).strip()

        def get_symptom_name(row):
            for key in ('n.name', 'symptom', 'name'):
                if key in row and row[key]:
                    return row[key]
            return None

        if question_type == 'symptom_disease':
            diseases = dedup([i['m.name'] for i in answers if i.get('m.name')], limit=10)
            symptom_name = get_symptom_name(answers[0])
            subject = symptom_name if symptom_name else '您描述的症状'
            final_answer.append(
                f"出现'{subject}'可能与以下疾病有关：{', '.join(diseases)}。\n"
                f"及时就医，祝您早日康复。"
            )

        elif question_type == 'disease_symptom':
            desc = dedup([i['n.name'] for i in answers if i.get('n.name')])
            subject = answers[0]['m.name']
            final_answer.append(f"疾病 '{subject}' 的常见症状有：{', '.join(desc)}。")

        elif question_type == 'disease_drug':
            desc = dedup([i['n.name'] for i in answers if i.get('n.name')])
            subject = answers[0]['m.name']
            final_answer.append(
                f"针对疾病 '{subject}'，通常推荐的药品有：{', '.join(desc)}。\n请遵医嘱服用，切勿自行用药。"
            )


        elif question_type == 'drug_disease':
            desc = dedup([i['m.name'] for i in answers if i.get('m.name')])
            subject = answers[0].get('n.name') or '该药品'
            final_answer.append(
                f"针对您的病症，可以服用「{subject}」，该药品主治：{', '.join(desc)}。\n请遵医嘱服用。"
            )

        elif question_type == 'disease_acompany':
            desc = dedup([i['n.name'] for i in answers if i.get('n.name')])
            subject = answers[0]['m.name']
            final_answer.append(f"疾病 '{subject}' 常见的并发症有：{', '.join(desc)}。")

        elif question_type == 'disease_not_food':
            desc = dedup([i['n.name'] for i in answers if i.get('n.name')])
            subject = answers[0]['m.name']
            final_answer.append(f"患有 '{subject}' 的人群，切忌食用：{', '.join(desc)}。")

        elif question_type == 'disease_do_food':
            desc = dedup([i['n.name'] for i in answers if i.get('n.name')])
            subject = answers[0]['m.name']
            final_answer.append(f"患有 '{subject}' 的人群，建议多食用：{', '.join(desc)}。")

        elif question_type == 'disease_check':
            desc = dedup([i['n.name'] for i in answers if i.get('n.name')])
            subject = answers[0]['m.name']
            final_answer.append(f"针对疾病 '{subject}'，通常需要进行的检查项目有：{', '.join(desc)}。")

        else:
            subject = answers[0].get('m.name', '')
            row = answers[0]

            if question_type == 'disease_desc':
                val = safe_get(row, 'm.desc')
                final_answer.append(f"【{subject}】\n{val}")

            elif question_type == 'disease_cause':
                val = safe_get(row, 'm.cause')
                final_answer.append(f"【{subject}】的发病原因：\n{val}")

            elif question_type == 'disease_prevent':
                val = safe_get(row, 'm.prevent')
                final_answer.append(f"【{subject}】的预防措施：\n{val}")

            elif question_type == 'disease_cureway':
                val = safe_get(row, 'm.cure_way')
                final_answer.append(f"【{subject}】的治疗方式：\n{val}")

            elif question_type == 'disease_easyget':
                val = safe_get(row, 'm.easy_get')
                final_answer.append(f"【{subject}】的易感人群：\n{val}")


            elif question_type == 'disease_lasttime':
                val = safe_get(row, 'm.cure_lasttime')
                if val == '暂无相关信息':
                    final_answer.append(f"【{subject}】的治疗周期暂无相关信息，建议及时就医，祝您早日康复。")
                else:
                    final_answer.append(f"【{subject}】的治疗周期：{val}")

            elif question_type == 'disease_cureprob':
                val = safe_get(row, 'm.cured_prob')
                final_answer.append(f"【{subject}】的治愈概率：{val}")

        return '\n'.join(final_answer)