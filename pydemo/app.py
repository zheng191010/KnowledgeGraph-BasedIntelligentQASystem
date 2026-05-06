#!/usr/bin/env python3
# coding: utf-8
# File: app.py

import streamlit as st
import time
import os
import sys

st.set_page_config(
    page_title="智能医疗问答系统",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.stApp { background-color: #f5f7fa; }

.user-bubble {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    padding: 12px 18px;
    border-radius: 20px 20px 4px 20px;
    margin: 6px 0 6px 25%;
    box-shadow: 0 2px 8px rgba(102,126,234,0.3);
    font-size: 15px;
    line-height: 1.6;
    text-align: right;
}

.bot-bubble {
    background: white;
    color: #2d3748;
    padding: 14px 18px;
    border-radius: 20px 20px 20px 4px;
    margin: 6px 25% 6px 0;
    box-shadow: 0 2px 8px rgba(0,0,0,0.07);
    font-size: 15px;
    line-height: 1.8;
    border-left: 4px solid #667eea;
}

.tag-rule {
    background: #ebf8ff; color: #2b6cb0;
    padding: 3px 10px; border-radius: 12px;
    font-size: 12px; font-weight: 600;
    border: 1px solid #bee3f8;
    display: inline-block; margin-bottom: 8px;
}
.tag-semantic {
    background: #f0fff4; color: #276749;
    padding: 3px 10px; border-radius: 12px;
    font-size: 12px; font-weight: 600;
    border: 1px solid #c6f6d5;
    display: inline-block; margin-bottom: 8px;
}
.tag-textcnn {
    background: #fffaf0; color: #c05621;
    padding: 3px 10px; border-radius: 12px;
    font-size: 12px; font-weight: 600;
    border: 1px solid #feebc8;
    display: inline-block; margin-bottom: 8px;
}
.tag-default {
    background: #f7fafc; color: #718096;
    padding: 3px 10px; border-radius: 12px;
    font-size: 12px; font-weight: 600;
    border: 1px solid #e2e8f0;
    display: inline-block; margin-bottom: 8px;
}

.meta-info { font-size: 11px; color: #a0aec0; margin-top: 6px; }
.timestamp { color: #cbd5e0; font-size: 11px; text-align: center; margin: 8px 0 2px 0; }

.stTextInput > div > div > input,
.stTextInput > div > div > input:focus,
.stTextInput > div > div > input:active,
.stTextInput > div > div > input:hover,
.stTextInput > div > div > input:-webkit-autofill,
.stTextInput > div > div > input:-webkit-autofill:focus {
    border-radius: 4px !important;
    border: 1.5px solid #2d3748 !important;
    background-color: #ffffff !important;
    color: #2d3748 !important;
    box-shadow: 0 0 0px 1000px #ffffff inset !important;
    -webkit-box-shadow: 0 0 0px 1000px #ffffff inset !important;
    -webkit-text-fill-color: #2d3748 !important;
    caret-color: #2d3748 !important;
    outline: none !important;
    font-size: 15px !important;
    padding: 10px 14px !important;
}
.stTextInput > div > div > input::placeholder {
    color: #9ca3af !important;
    opacity: 1 !important;
}

.stButton > button {
    border-radius: 4px !important;
    background-color: #2d3748 !important;
    color: white !important;
    border: none !important;
    font-size: 15px !important;
    font-weight: 600 !important;
    transition: none !important;
    box-shadow: none !important;
}
.stButton > button:hover,
.stButton > button:focus,
.stButton > button:active {
    background-color: #2d3748 !important;
    color: white !important;
    box-shadow: none !important;
    transform: none !important;
    filter: none !important;
}

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def load_system():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from hybrid_qa_system import HybridQASystem
    return HybridQASystem(sem_threshold=0.70, cnn_threshold=0.60)


def get_tag_html(source: str) -> str:
    tags = {
        'rule':             '<span class="tag-rule">📘 规则层</span>',
        'rule+intent_fix':  '<span class="tag-rule">📘 规则层(修复)</span>',
        'semantic':         '<span class="tag-semantic">🔍 语义层</span>',
        'semantic+textcnn': '<span class="tag-textcnn">🤖 语义+TextCNN层</span>',
        'textcnn':          '<span class="tag-textcnn">🤖 TextCNN层</span>',
    }
    return tags.get(source, '<span class="tag-default">💬 智能助手</span>')


def get_source_simple(source: str) -> str:
    mapping = {
        'rule': '规则层', 'rule+intent_fix': '规则层',
        'semantic': '语义层', 'semantic+textcnn': 'TextCNN',
        'textcnn': 'TextCNN',
    }
    return mapping.get(source, '未知')


if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'stats' not in st.session_state:
    st.session_state.stats = {'total': 0, '规则层': 0, '语义层': 0, 'TextCNN': 0, '未知': 0}
if 'input_key' not in st.session_state:
    st.session_state.input_key = 0


with st.sidebar:
    st.markdown("## 🏥 智能医疗问答")
    st.caption("基于知识图谱的三层混合架构")
    st.divider()

    st.markdown("### ⚙️ 参数配置")
    sem_threshold = st.slider("语义层相似度阈值", 0.45, 0.90, 0.70, 0.05,
                               help="降低可识别更多口语化表达")
    cnn_threshold = st.slider("TextCNN 置信度阈值", 0.40, 0.90, 0.60, 0.05,
                               help="降低让 TextCNN 更积极参与")
    st.divider()

    st.markdown("### 🔌 系统状态")
    system_ready = False
    try:
        with st.spinner("加载中..."):
            system = load_system()
        system.semantic_cls.threshold = sem_threshold
        system.textcnn_pred.threshold = cnn_threshold
        st.success("✅ 系统运行中")
        system_ready = True
    except Exception as e:
        st.error(f"❌ 加载失败：{e}")

    st.divider()

    st.markdown("### 📊 会话统计")
    stats = st.session_state.stats
    total = stats['total']
    c1, c2 = st.columns(2)
    c1.metric("总问题", total)
    c2.metric("规则层占比", f"{int(stats['规则层']/total*100) if total else 0}%")
    if total > 0:
        for layer in ['规则层', '语义层', 'TextCNN']:
            cnt = stats[layer]
            st.progress(cnt / total, text=f"{layer}：{cnt} 条")

    st.divider()

    if st.button("🗑️ 清空对话", use_container_width=True):
        st.session_state.messages = []
        st.session_state.stats = {'total': 0, '规则层': 0, '语义层': 0, 'TextCNN': 0, '未知': 0}
        st.session_state.input_key += 1
        st.rerun()

    st.divider()

    st.markdown("### 💡 示例问题")
    for ex in ["糖尿病有哪些症状？", "高血压不能吃什么？", "我头很痛是什么病",
               "感冒多久能好？", "心跳很快是什么病", "失眠该吃什么药？"]:
        if st.button(ex, use_container_width=True, key=f"ex_{ex}"):
            st.session_state['pending_question'] = ex
            st.rerun()


st.markdown("""
<div style="text-align:center; padding:20px 0 12px 0;">
    <h1 style="color:#2d3748; font-size:1.9rem; margin:0; font-weight:700;">
        🏥 智能医疗问答助手
    </h1>
    <p style="color:#718096; margin:8px 0 0 0; font-size:14px;">
        基于知识图谱 · 三层混合架构 · 规则层 + 语义层 + TextCNN
    </p>
</div>
""", unsafe_allow_html=True)

st.divider()

with st.container():
    if not st.session_state.messages:
        st.markdown("""
        <div style="text-align:center; padding:60px 0; color:#a0aec0;">
            <div style="font-size:52px;">💬</div>
            <div style="font-size:16px; margin-top:16px; font-weight:500;">请输入医疗问题开始对话</div>
            <div style="font-size:13px; margin-top:8px;">支持症状查询 · 疾病介绍 · 用药建议 · 饮食指导</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        for msg in st.session_state.messages:
            if msg['role'] == 'user':
                st.markdown(f"""
                <div class="timestamp">{msg.get('time','')}</div>
                <div class="user-bubble">{msg['content']}</div>
                """, unsafe_allow_html=True)
            else:
                tag = get_tag_html(msg.get('source', ''))
                answer_html = msg['content'].replace('\n', '<br>')
                st.markdown(f"""
                <div class="bot-bubble">
                    {tag}
                    <div>{answer_html}</div>
                    <div class="meta-info">
                        实体: {msg.get('entities','—')} &nbsp;|&nbsp;
                        意图: {msg.get('intents','—')} &nbsp;|&nbsp;
                        耗时: {msg.get('latency','—')}s
                    </div>
                </div>
                """, unsafe_allow_html=True)

st.divider()

col_input, col_btn = st.columns([5, 1])
with col_input:
    user_input = st.text_input(
        label="问题输入",
        placeholder="请描述症状或输入医疗问题...",
        label_visibility="collapsed",
        key=f"user_input_{st.session_state.input_key}"
    )
with col_btn:
    send_clicked = st.button("发送 ✈️", use_container_width=True)

if 'pending_question' in st.session_state:
    user_input = st.session_state.pop('pending_question')
    send_clicked = True

if send_clicked and user_input and user_input.strip():
    if not system_ready:
        st.warning("⚠️ 系统尚未就绪，请稍候再试")
    else:
        question = user_input.strip()
        now = time.strftime("%H:%M")

        st.session_state.messages.append({
            'role': 'user', 'content': question, 'time': now
        })

        try:
            with st.spinner("思考中..."):
                result = system.answer(question)

            # 防御性解包：确保 result 是合法元组
            if isinstance(result, tuple) and len(result) == 2:
                answer_text, cls_result = result
            else:
                answer_text = '及时就医，祝您早日康复！'
                cls_result  = {}

            source   = cls_result.get('from', 'none') if cls_result else 'none'
            entities = ', '.join(cls_result.get('args', {}).keys()) if cls_result else '—'
            intents  = ', '.join(cls_result.get('question_types', [])) if cls_result else '—'
            latency  = cls_result.get('latency', '—') if cls_result else '—'

            st.session_state.messages.append({
                'role':     'bot',
                'content':  answer_text,
                'source':   source,
                'entities': entities or '—',
                'intents':  intents  or '—',
                'latency':  latency,
                'time':     now
            })

            st.session_state.stats['total'] += 1
            src_key = get_source_simple(source)
            st.session_state.stats[src_key] = st.session_state.stats.get(src_key, 0) + 1

        except Exception as e:
            st.session_state.messages.append({
                'role': 'bot', 'content': f'系统错误：{str(e)}',
                'source': 'none', 'entities': '—',
                'intents': '—', 'latency': '—', 'time': now
            })

        st.session_state.input_key += 1
        st.rerun()