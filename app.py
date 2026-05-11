import streamlit as st
import pickle
import pandas as pd
from sklearn import preprocessing
import numpy as np
import catboost as catb

# -------------------------- 页面全局配置 + 标题（核心命名） --------------------------
st.set_page_config(
    page_title="HFpEF Readmission Predictor",
    page_icon="❤️",
    layout="wide"
)

# 主标题+副标题（突出模型用途：HfPef高风险亚型患者1年内再入院预测）
st.title("❤️ HFpEF High-Risk Subtype 1-Year Readmission Predictor")
st.subheader("A Machine Learning-Based Predictive Tool for Heart Failure with Preserved Ejection Fraction Patients")
st.divider()  # 分割线，提升视觉层次

# -------------------------- 页面样式优化（保留原样式+微调按钮/输入框） --------------------------
st.markdown("""
    <style>
    /* 取消页面默认填充 */
    .css-18e3th9 {padding: 2rem 3rem !important;}
    .css-1d391kg {padding: 0 !important;}
    /* 预测按钮样式：红色主调+圆角+加粗 */
    .stButton button {
        width: 100%;
        font-size: 20px;
        font-weight: bold;
        margin-top: 25px;
        background-color: #dc3545;
        color: white;
        border-radius: 8px;
        border: none;
    }
    .stButton button:hover {background-color: #c82333;}
    /* 输入框/下拉框样式：圆角+边框 */
    .stSelectbox, .stNumberInput {border-radius: 6px; border: 1px solid #dee2e6; padding: 0.5rem;}
    /* 结果文字居中+加粗放大 */
    .result-text {text-align: center; font-size: 18px !important; margin-top: 2rem;}
    /* 免责声明文字样式 */
    .disclaimer {font-size: 14px; color: #6c757d; line-height: 1.6; margin-top: 3rem;}
    /* 功能说明样式 */
    .instruction {font-size: 15px; color: #212529; line-height: 1.8; margin: 1rem 0 2rem 0;}
    </style>
    """, unsafe_allow_html=True)

# -------------------------- 功能说明（预测工具套话，英文专业表述） --------------------------
st.markdown("""
    <div class="instruction">
    <b>Tool Introduction</b>: This predictive tool is developed based on the CatBoost machine learning algorithm, 
    specifically designed to predict the 1-year all-cause readmission risk probability for <b>high-risk subtype patients with Heart Failure with Preserved Ejection Fraction (HfPef)</b>.
    <br>
    It integrates core clinical features including demographic characteristics, laboratory indicators, and cardiac ultrasound parameters to generate quantitative predictive results.
    </div>
    """, unsafe_allow_html=True)

# -------------------------- 输入表单列布局 --------------------------
col1, col2 = st.columns([1, 1], gap="large")  # 增加列之间的间距，提升视觉

# -------------------------- 预测特征输入表单 --------------------------
with st.form('user_inputs', clear_on_submit=False):
    st.markdown("### 📋 Clinical Feature Inputs (HfPef Patient Characteristics)")
    with col1:
        Gender = st.selectbox('Gender', options=['Female', 'Male'])
        Age = st.number_input('Age, years', min_value=18, max_value=120, value=65)  # 适配中老年HfPef人群，设置默认值65
        Creatinine = st.number_input('Creatinine, mmol/L', min_value=0.0, step=0.1, value=0.8)
        ALB = st.number_input('Albumin, g/L', min_value=10.0, max_value=60.0, step=0.5, value=35.0)
        DBP = st.number_input('DBP (Diastolic Blood Pressure), mmHg', min_value=40, max_value=120, value=80)
        HB = st.number_input('HB (Hemoglobin), g/L', min_value=60.0, max_value=200.0, step=1.0, value=130.0)
        LAD = st.number_input('LAD (Left Atrial Diameter), mm', min_value=20.0, max_value=80.0, step=0.5, value=45.0)

    with col2:
        RATD = st.number_input('RATD (Right Atrial Transverse Diameter), mm', min_value=15.0, max_value=70.0, step=0.5, value=30.0)
        RAD = st.number_input('RAD (Right Atrial Diameter), mm', min_value=15.0, max_value=70.0, step=0.5, value=30.0)
        Hypertension = st.selectbox('Hypertension History', options=['Yes', 'No'])
        Coronary_heart_disease = st.selectbox('Coronary Heart Disease History', options=['Yes', 'No'])
        Auricular_fibrillation = st.selectbox('Auricular Fibrillation History', options=['Yes', 'No'])
        Diabetes = st.selectbox('Diabetes Mellitus History', options=['Yes', 'No'])

    # 提交按钮
    submitted = st.form_submit_button('📊 Predict 1-Year Readmission Probability')

# -------------------------- 核心预测逻辑（保留原逻辑+修正糖尿病转换笔误） --------------------------
if submitted:
    # 分类特征数值化转换（修正原代码糖尿病转换笔误：Yes→1，No→0）
    Gender = 1 if Gender == 'Male' else 0
    Hypertension = 1 if Hypertension == 'Yes' else 0
    Coronary_heart_disease = 1 if Coronary_heart_disease == 'Yes' else 0
    Auricular_fibrillation = 1 if Auricular_fibrillation == 'Yes' else 0
    Diabetes = 1 if Diabetes == 'Yes' else 0  # 原笔误修正：核心错误点

    # 拆分分类特征和数值特征
    category_data = [Gender, Hypertension, Coronary_heart_disease, Auricular_fibrillation, Diabetes]
    numerical_data = [Age, DBP, HB, ALB, Creatinine, LAD, RATD, RAD]

    # 数值特征归一化（转换为二维数组）
    numerical_data = np.array(numerical_data).reshape(1, -1)
    min_max_scaler = preprocessing.MinMaxScaler()
    numerical_data = min_max_scaler.fit_transform(numerical_data)

    # 拼接特征并转换为DataFrame（特征名与训练模型一致）
    format_data = numerical_data.flatten().tolist() + category_data
    format_data = np.array(format_data)
    columns = [
        'Age, year', 'DBP', 'HB,g/L', 'ALB, g/L', 'Creatinine, mmol/L', 'LAD, mm', 'RATD, mm', 'RAD, mm',
        'Gender', 'Hypertension', 'Coronary heart disease', 'Auricular fibrillation', 'Diabetes'
    ]
    format_data = pd.DataFrame([format_data], columns=columns)

    # 指定列顺序（与训练模型时完全一致）
    column_order = [
         'Age, year', 'DBP', 'HB,g/L', 'ALB, g/L', 'Creatinine, mmol/L', 'LAD, mm', 'RATD, mm', 'RAD, mm',
        'Gender', 'Hypertension', 'Coronary heart disease', 'Auricular fibrillation', 'Diabetes'
    ]
    format_data = format_data[column_order]

    # 数据类型精准转换：分类特征int，数值特征float
    cate_cols = ['Gender', 'Hypertension', 'Coronary heart disease', 'Auricular fibrillation', 'Diabetes']
    num_cols = [col for col in column_order if col not in cate_cols]
    format_data[cate_cols] = format_data[cate_cols].astype(int)
    format_data[num_cols] = format_data[num_cols].astype(float)

    # 模型加载+预测+异常捕获
    try:
        with open('catboost.pkl', 'rb') as f0:
            rfc_model0 = pickle.load(f0)

        # 模型预测：提取1年内再入院概率
        pred_proba0 = rfc_model0.predict_proba(format_data)
        probability = pred_proba0[0][1] * 100

        # 输出预测结果（居中+专属样式，突出HfPef场景）
        st.divider()
        st.markdown(
            f"""<p class="result-text" style="color: #dc3545; font-family: 'Times New Roman'; font-weight: bold;">
                Predictive Result for HfPef High-Risk Subtype Patient<br>
                The Probability of 1-Year All-Cause Readmission is {probability:.1f} %
            </p>""",
            unsafe_allow_html=True
        )

    except FileNotFoundError:
        st.error("❌ Model File Error: catboost.pkl not found! Please check the file path.")
    except ValueError as e:
        st.error(f"❌ Input Error: Please fill in all clinical features with valid values! {str(e)}")
    except Exception as e:
        st.error(f"❌ Prediction Error: {str(e)}")

# -------------------------- 关键免责声明（英文专业表述，规避临床诊断风险） --------------------------
st.divider()
st.markdown("""
    <div class="disclaimer">
    <h4>⚠️ Important Disclaimer</h4>
    1. This tool is a <b>research-only predictive model</b> based on machine learning algorithms and clinical retrospective data, 
       it is <b>NOT intended for clinical diagnosis, treatment decision-making or medical advice</b>.
    <br>
    2. The predictive results are quantitative reference indicators only, and the actual clinical outcome of HFpEF patients 
       is affected by multiple factors (e.g., follow-up compliance, comorbidity management, lifestyle).
    <br>
    3. This tool is exclusively designed for <b>high-risk subtype patients with Heart Failure with Preserved Ejection Fraction (HFpEF)</b>, 
       it is not applicable to HFrEF, HFmrEF or other cardiovascular disease patients.
    <br>
    4. All clinical decisions must be made by qualified medical professionals based on comprehensive clinical evaluation, 
       laboratory tests and imaging results.
    </div>
    """, unsafe_allow_html=True)

# 页脚标注（可选，突出机器学习模型）
st.markdown("""
    <p style="text-align: center; margin-top: 2rem; color: #6c757d;">
        Powered by CatBoost Machine Learning Algorithm | For Academic Research Use Only
    </p>
    """, unsafe_allow_html=True)