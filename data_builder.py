import json
import re
import csv
import os


class MedicalDataCleaner:
    def __init__(self, input_file):
        self.input_file = input_file
        # 1. 初始化 6 大全局去重集合 (Nodes)
        self.disease_set = set()
        self.symptom_set = set()
        self.drug_set = set()
        self.food_set = set()
        self.check_set = set()
        self.department_set = set()

        # 2. 初始化 8 大关系列表 (Edges)
        self.edge_has_symptom = []  # 疾病 -> 症状
        self.edge_recommends_drug = []  # 疾病 -> 药品
        self.edge_accompany = []  # 疾病 -> 并发症(疾病)
        self.edge_belongs_to = []  # 疾病 -> 科室
        self.edge_need_check = []  # 疾病 -> 检查项目
        self.edge_do_eat = []  # 疾病 -> 宜吃食物
        self.edge_not_eat = []  # 疾病 -> 忌吃食物
        self.edge_recommends_eat = []  # 疾病 -> 推荐食物

    def clean_text(self, text):
        if not text: return ""
        text = re.sub(r'<[^>]+>', '', text)
        text = text.replace('\r', '').replace('\n', '').replace('\t', '')
        return text.strip().replace(',', '，')

    def process_data(self):
        print(" 开始读取并清洗全量 JSON 数据...")
        valid_count = drop_count = 0

        with open(self.input_file, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line)
                except:
                    continue

                disease_name = self.clean_text(data.get('name', ''))
                if not disease_name:
                    drop_count += 1
                    continue

                self.disease_set.add(disease_name)
                valid_count += 1

                # 1. 提取症状
                for sym in data.get('symptom', []):
                    sym_clean = self.clean_text(sym)
                    if sym_clean and len(sym_clean) < 30:
                        self.symptom_set.add(sym_clean)
                        self.edge_has_symptom.append((disease_name, sym_clean))

                # 2. 提取药品 (兼容错别字 recommand_drug)
                drugs = data.get('recommand_drug', []) or data.get('recommend_drug', [])
                for drug in drugs:
                    drug_clean = self.clean_text(drug)
                    if drug_clean and len(drug_clean) < 30:
                        self.drug_set.add(drug_clean)
                        self.edge_recommends_drug.append((disease_name, drug_clean))

                # 3. 提取并发症 (兼容错别字 acompany)
                accompanies = data.get('acompany', []) or data.get('accompany', [])
                for acc in accompanies:
                    acc_clean = self.clean_text(acc)
                    if acc_clean:
                        self.disease_set.add(acc_clean)
                        self.edge_accompany.append((disease_name, acc_clean))

                # 4. 提取科室
                departments = data.get('cure_department', [])
                if isinstance(departments, str): departments = [departments]
                for dep in departments:
                    dep_clean = self.clean_text(dep)
                    if dep_clean:
                        self.department_set.add(dep_clean)
                        self.edge_belongs_to.append((disease_name, dep_clean))

                # 5. 提取检查项目
                checks = data.get('check', [])
                for chk in checks:
                    chk_clean = self.clean_text(chk)
                    if chk_clean:
                        self.check_set.add(chk_clean)
                        self.edge_need_check.append((disease_name, chk_clean))

                # 6. 提取食物 (宜吃、忌吃、推荐吃)
                food_mappings = [
                    ('do_eat', self.edge_do_eat),
                    ('not_eat', self.edge_not_eat),
                    ('recommand_eat', self.edge_recommends_eat)
                ]
                for f_type, e_list in food_mappings:
                    for f in data.get(f_type, []):
                        f_clean = self.clean_text(f)
                        if f_clean and len(f_clean) < 30:
                            self.food_set.add(f_clean)
                            e_list.append((disease_name, f_clean))

        print(f" 清洗完成！有效疾病: {valid_count} 条。")
        print(
            f" 节点统计：疾病({len(self.disease_set)}), 症状({len(self.symptom_set)}), 药品({len(self.drug_set)}), 食物({len(self.food_set)}), 检查({len(self.check_set)}), 科室({len(self.department_set)})")

    def export_to_csv(self, output_dir="kg_data"):
        if not os.path.exists(output_dir): os.makedirs(output_dir)
        print(" 开始导出 14 个 CSV 文件...")

        # 导出 6 大节点
        self._write_csv(os.path.join(output_dir, 'node_disease.csv'), ['d_id', 'name'], enumerate(self.disease_set))
        self._write_csv(os.path.join(output_dir, 'node_symptom.csv'), ['s_id', 'name'], enumerate(self.symptom_set))
        self._write_csv(os.path.join(output_dir, 'node_drug.csv'), ['drug_id', 'name'], enumerate(self.drug_set))
        self._write_csv(os.path.join(output_dir, 'node_food.csv'), ['f_id', 'name'], enumerate(self.food_set))
        self._write_csv(os.path.join(output_dir, 'node_check.csv'), ['c_id', 'name'], enumerate(self.check_set))
        self._write_csv(os.path.join(output_dir, 'node_department.csv'), ['dep_id', 'name'],
                        enumerate(self.department_set))

        # 导出 8 大关系
        self._write_csv(os.path.join(output_dir, 'edge_has_symptom.csv'), ['disease', 'symptom'], self.edge_has_symptom)
        self._write_csv(os.path.join(output_dir, 'edge_recommends_drug.csv'), ['disease', 'drug'],
                        self.edge_recommends_drug)
        self._write_csv(os.path.join(output_dir, 'edge_accompany.csv'), ['disease', 'accompany_disease'],
                        self.edge_accompany)
        self._write_csv(os.path.join(output_dir, 'edge_belongs_to.csv'), ['disease', 'department'],
                        self.edge_belongs_to)
        self._write_csv(os.path.join(output_dir, 'edge_need_check.csv'), ['disease', 'check'], self.edge_need_check)
        self._write_csv(os.path.join(output_dir, 'edge_do_eat.csv'), ['disease', 'food'], self.edge_do_eat)
        self._write_csv(os.path.join(output_dir, 'edge_not_eat.csv'), ['disease', 'food'], self.edge_not_eat)
        self._write_csv(os.path.join(output_dir, 'edge_recommends_eat.csv'), ['disease', 'food'],
                        self.edge_recommends_eat)

        print(" 全量节点与关系导出成功！")

    def _write_csv(self, filepath, headers, data_iterable):
        with open(filepath, 'w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            for item in data_iterable: writer.writerow(item)


if __name__ == '__main__':
    cleaner = MedicalDataCleaner('medical.json')
    cleaner.process_data()
    cleaner.export_to_csv()