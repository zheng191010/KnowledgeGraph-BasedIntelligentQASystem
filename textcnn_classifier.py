#!/usr/bin/env python3
# coding: utf-8
# File: textcnn_classifier.py
# Description: TextCNN 问题意图分类器
#   输入：中文问句（字符级）
#   输出：14种问题意图类型
#   特点：纯端到端深度学习，不依赖任何规则词典

import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from collections import Counter

# ================================================================
# 全局配置
# ================================================================
CONFIG = {
    'max_len':      64,       # 最大序列长度（字符级，中文问句足够）
    'embed_dim':    128,      # 字符嵌入维度
    'num_filters':  128,      # 每种卷积核的通道数
    'kernel_sizes': [2, 3, 4],# 多尺度卷积核（捕捉不同长度的 n-gram）
    'dropout':      0.5,
    'batch_size':   64,
    'epochs':       20,
    'lr':           1e-3,
    'min_freq':     1,        # 字符最小出现频率（字符级无需过滤低频）
    'data_dir':     'textcnn_data',
    'model_path':   'textcnn_data/textcnn_best.pt',
}

# 14种意图标签（与 question_classifier.py 保持一致）
INTENT_LABELS = [
    'disease_symptom', 'disease_cause',    'disease_drug',
    'disease_do_food', 'disease_not_food', 'disease_check',
    'disease_prevent', 'disease_cureway',  'disease_lasttime',
    'disease_cureprob','disease_easyget',  'disease_acompany',
    'symptom_disease', 'drug_disease',
]
LABEL2ID = {l: i for i, l in enumerate(INTENT_LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}
NUM_CLASSES = len(INTENT_LABELS)

# ================================================================
# 词表构建（字符级）
# ================================================================
class Vocab:
    """字符级词表：将每个汉字/字符映射为整数 ID"""
    PAD, UNK = '<PAD>', '<UNK>'

    def __init__(self):
        self.char2id = {self.PAD: 0, self.UNK: 1}
        self.id2char = {0: self.PAD, 1: self.UNK}

    def build(self, texts, min_freq=1):
        counter = Counter(ch for text in texts for ch in text)
        for ch, cnt in counter.items():
            if cnt >= min_freq and ch not in self.char2id:
                idx = len(self.char2id)
                self.char2id[ch] = idx
                self.id2char[idx] = ch
        print(f'词表大小: {len(self.char2id)} 个字符')

    def encode(self, text, max_len):
        ids = [self.char2id.get(ch, 1) for ch in text[:max_len]]
        # 填充到 max_len
        ids += [0] * (max_len - len(ids))
        return ids

    def __len__(self):
        return len(self.char2id)

    def save(self, path):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.char2id, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        v = cls()
        with open(path, encoding='utf-8') as f:
            v.char2id = json.load(f)
        v.id2char = {i: ch for ch, i in v.char2id.items()}
        return v


# ================================================================
# Dataset
# ================================================================
class IntentDataset(Dataset):
    def __init__(self, data_path, vocab, max_len):
        with open(data_path, encoding='utf-8') as f:
            data = json.load(f)
        self.samples = data
        self.vocab   = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item  = self.samples[idx]
        text  = item['text']
        label = LABEL2ID[item['label']]
        ids   = self.vocab.encode(text, self.max_len)
        return torch.tensor(ids, dtype=torch.long), torch.tensor(label, dtype=torch.long)


# ================================================================
# TextCNN 模型
# ================================================================
class TextCNN(nn.Module):
    """
    TextCNN 结构（Kim 2014）：
      Embedding → 多尺度并行卷积 → MaxPooling → Concat → Dropout → FC → Softmax

    论文图示：
      Input(seq_len) → Embed(seq_len × embed_dim)
        ├─ Conv1D(kernel=2) → ReLU → MaxPool → vec_128
        ├─ Conv1D(kernel=3) → ReLU → MaxPool → vec_128
        └─ Conv1D(kernel=4) → ReLU → MaxPool → vec_128
      Concat(384) → Dropout(0.5) → Linear(384 → 14) → Softmax
    """
    def __init__(self, vocab_size, embed_dim, num_filters, kernel_sizes,
                 num_classes, dropout=0.5, pad_idx=0):
        super().__init__()

        # 字符嵌入层（可学习）
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)

        # 多尺度并行卷积层
        # Conv2d(in_channels=1, out_channels=num_filters, kernel_size=(k, embed_dim))
        self.convs = nn.ModuleList([
            nn.Conv2d(1, num_filters, (k, embed_dim)) for k in kernel_sizes
        ])

        self.dropout    = nn.Dropout(dropout)
        self.fc         = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x):
        # x: (batch, seq_len)
        emb = self.embedding(x)             # (batch, seq_len, embed_dim)
        emb = emb.unsqueeze(1)              # (batch, 1, seq_len, embed_dim) — 添加通道维

        # 每个卷积核独立处理，再 MaxPooling
        pooled = []
        for conv in self.convs:
            c = F.relu(conv(emb))           # (batch, num_filters, seq_len-k+1, 1)
            c = c.squeeze(3)                # (batch, num_filters, seq_len-k+1)
            c = F.max_pool1d(c, c.size(2))  # (batch, num_filters, 1) — 全局最大池化
            c = c.squeeze(2)               # (batch, num_filters)
            pooled.append(c)

        cat = torch.cat(pooled, dim=1)      # (batch, num_filters * len(kernel_sizes))
        out = self.dropout(cat)
        out = self.fc(out)                  # (batch, num_classes)
        return out


# ================================================================
# 训练函数
# ================================================================
def train(config=CONFIG):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')

    data_dir   = config['data_dir']
    train_path = os.path.join(data_dir, 'train.json')
    val_path   = os.path.join(data_dir, 'val.json')
    vocab_path = os.path.join(data_dir, 'vocab.json')

    # 构建词表（只用训练集）
    with open(train_path, encoding='utf-8') as f:
        train_data = json.load(f)
    vocab = Vocab()
    vocab.build([s['text'] for s in train_data], min_freq=config['min_freq'])
    vocab.save(vocab_path)

    # 数据加载
    train_ds = IntentDataset(train_path, vocab, config['max_len'])
    val_ds   = IntentDataset(val_path,   vocab, config['max_len'])
    train_dl = DataLoader(train_ds, batch_size=config['batch_size'], shuffle=True)
    val_dl   = DataLoader(val_ds,   batch_size=config['batch_size'])

    # 模型
    model = TextCNN(
        vocab_size   = len(vocab),
        embed_dim    = config['embed_dim'],
        num_filters  = config['num_filters'],
        kernel_sizes = config['kernel_sizes'],
        num_classes  = NUM_CLASSES,
        dropout      = config['dropout'],
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'])
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    best_val_acc = 0.0
    history = []

    print(f'\n开始训练，共 {config["epochs"]} 轮...')
    print('-' * 55)

    for epoch in range(1, config['epochs'] + 1):
        # ── 训练 ──
        model.train()
        total_loss, correct, total = 0, 0, 0
        for ids, labels in train_dl:
            ids, labels = ids.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(ids)
            loss   = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
            correct    += (logits.argmax(1) == labels).sum().item()
            total      += len(labels)
        train_acc  = correct / total
        train_loss = total_loss / total

        # ── 验证 ──
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for ids, labels in val_dl:
                ids, labels = ids.to(device), labels.to(device)
                logits = model(ids)
                val_correct += (logits.argmax(1) == labels).sum().item()
                val_total   += len(labels)
        val_acc = val_correct / val_total

        scheduler.step()
        history.append({'epoch': epoch, 'train_acc': train_acc, 'val_acc': val_acc})

        # 保存最优模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'model_state': model.state_dict(),
                'vocab_path':  vocab_path,
                'config':      config,
            }, config['model_path'])
            flag = '← best ✓'
        else:
            flag = ''

        print(f'Epoch {epoch:>2}/{config["epochs"]}  '
              f'loss={train_loss:.4f}  train_acc={train_acc:.4f}  '
              f'val_acc={val_acc:.4f}  {flag}')

    print(f'\n训练完毕！最优验证集准确率: {best_val_acc:.4f}')
    return history


# ================================================================
# 推理类（供混合架构调用）
# ================================================================
class TextCNNPredictor:
    """
    TextCNN 推理封装，接口设计与 SemanticClassifier 一致
    """
    def __init__(self, model_path=CONFIG['model_path'], threshold=0.6):
        self.threshold = threshold
        device_name    = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device    = torch.device(device_name)

        checkpoint = torch.load(model_path, map_location=self.device)
        cfg        = checkpoint['config']

        self.vocab = Vocab.load(checkpoint['vocab_path'])
        self.model = TextCNN(
            vocab_size   = len(self.vocab),
            embed_dim    = cfg['embed_dim'],
            num_filters  = cfg['num_filters'],
            kernel_sizes = cfg['kernel_sizes'],
            num_classes  = NUM_CLASSES,
            dropout      = 0.0,               # 推理时关闭 dropout
        ).to(self.device)
        self.model.load_state_dict(checkpoint['model_state'])
        self.model.eval()
        print(f'[TextCNNPredictor] 模型加载完毕（device={device_name}）')

    def predict(self, question: str) -> dict:
        """
        返回格式：
          {'intent': 'disease_drug', 'confidence': 0.92, 'from': 'textcnn'}
          当最高置信度 < threshold 时返回 {}
        """
        ids    = self.vocab.encode(question, CONFIG['max_len'])
        tensor = torch.tensor([ids], dtype=torch.long).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)             # (1, num_classes)
            probs  = F.softmax(logits, dim=1)[0]    # (num_classes,)

        best_id   = probs.argmax().item()
        best_prob = probs[best_id].item()

        if best_prob < self.threshold:
            return {}

        return {
            'intent':     ID2LABEL[best_id],
            'confidence': round(best_prob, 4),
            'from':       'textcnn',
        }


# ================================================================
# 三层混合架构总入口（规则 → 语义 → TextCNN）
# ================================================================
def triple_hybrid_classify(rule_cls, semantic_cls, textcnn_pred, question: str) -> dict:
    """
    三层问答流水线：
      Layer 1 规则层  → 高精度，词典覆盖范围内
      Layer 2 语义层  → 语义相似度兜底实体识别
      Layer 3 TextCNN → 端到端意图分类兜底

    设计理念：
      - 优先保证精度（规则层优先）
      - 语义层解决"实体识别"的兜底
      - TextCNN 解决"意图分类"的兜底
      - 三层均无结果时返回空，拒绝回答
    """
    # ── Layer 1：规则层 ──
    rule_result = rule_cls.classify(question)
    if rule_result and rule_result.get('question_types'):
        rule_result['from'] = 'rule'
        return rule_result

    # ── Layer 2：语义层（实体识别兜底）──
    from semantic_classifier import hybrid_classify
    sem_result = hybrid_classify(rule_cls, semantic_cls, question)
    if sem_result and sem_result.get('question_types'):
        return sem_result

    # ── Layer 3：TextCNN（意图分类兜底）──
    print(f'[TripleHybrid] 前两层未得到完整结果，启用 TextCNN: "{question}"')
    cnn_result = textcnn_pred.predict(question)

    if cnn_result:
        # TextCNN 只输出意图，实体信息来自语义层（如果有的话）
        args = sem_result.get('args', {}) if sem_result else {}
        return {
            'args':           args,
            'question_types': [cnn_result['intent']],
            'confidence':     cnn_result['confidence'],
            'from':           'textcnn',
        }

    return {}


# ================================================================
# 主入口
# ================================================================
if __name__ == '__main__':
    import sys

    mode = sys.argv[1] if len(sys.argv) > 1 else 'train'

    if mode == 'train':
        # 确认训练数据已存在
        data_dir   = CONFIG['data_dir']
        train_path = os.path.join(data_dir, 'train.json')
        if not os.path.exists(train_path):
            print(f'未找到训练数据，请先运行 generate_train_data.py')
            sys.exit(1)

        history = train(CONFIG)

        # 打印训练历史概览
        print('\n训练曲线（每5轮）:')
        for h in history[::5]:
            print(f"  Epoch {h['epoch']:>2}: train={h['train_acc']:.4f}  val={h['val_acc']:.4f}")

    elif mode == 'test':
        # 加载模型测试
        predictor = TextCNNPredictor(CONFIG['model_path'])
        test_cases = [
            '糖尿病有什么症状',
            '我头很痛是什么病',
            '血糖高了该怎么办',
            '阿司匹林是治什么的',
            '高血压不能吃什么食物',
            '感冒多久能好',
            '今天天气不错',       # 非医疗，应低置信度
        ]
        print('\n=== TextCNN 推理测试 ===')
        print('-' * 55)
        for q in test_cases:
            result = predictor.predict(q)
            if result:
                print(f'  {q}')
                print(f'  → {result["intent"]}  置信度={result["confidence"]:.4f}')
            else:
                print(f'  {q}')
                print(f'  → [拒绝回答，置信度不足]')
            print()