# import streamlit as st
# import pickle
# import pandas as pd
# from sklearn import preprocessing
# import numpy as np
# import xgboost as xgb
# from pycaret.classification import *
#
# st.markdown("""
#     <style>
#     .css-18e3th9 {
#         padding: 0; /* 取消页面内的默认填充 */
#     }
#     .css-1d391kg {
#         padding: 0; /* 取消列之间的默认填充 */
#     }
#     </style>
#     """, unsafe_allow_html=True)
#
# col_form, col_form1 = st.columns([1, 1])
# predict_result_code_FULL = 0
# predict_result_code0_FULL = 0
# col1, col2 = st.columns([1, 1])
#
# with st.form('user_inputs'):
#     with col1:
#         Pneumonia = st.selectbox('Pneumonia', options=['Yes', 'No'])
#         Gender = st.selectbox('Gender', options=['Female', 'Male'])
#         Age = st.number_input('Age, years')
#         PT = st.number_input('Prothrombin Time, s')
#         Ddimer = st.number_input('D-Dimer, mg/l')
#         TC = st.number_input('Total Cholesterol, mmol/L')
#         Creatinine = st.number_input('Creatinine, mmol/L')
#         Urea = st.number_input('Urea, mmol/L')
#         ALB = st.number_input('Albumin, g/L')
#         GGT = st.number_input('Gamma-Glutamyl Transferase, U/L')
#         ALT = st.number_input('Alanine Aminotransferase, U/L')
#         PLT = st.number_input('Platelet Count, 10^9/L')
#         WBC = st.number_input('White Blood Cell Count, 10^9/L')
#         Lacticacid = st.number_input('Lactic acid, mmol/L')
#         CRP = st.number_input('C-Reactive Protein, mg/L')
#
#     with col2:
#         NTproBNP = st.number_input('NT-proBNP, pg/ml')
#         TT = st.number_input('Thrombin Time, s')
#         APTT = st.number_input('Activated Partial Thromboplastin Time, s')
#         Uricacid = st.number_input('Uric acid, µmol/L')
#         TroponinT = st.number_input('Troponin T, μg/L')
#         Na = st.number_input('Na, mmol/L')
#         K = st.number_input('K, mmol/L')
#         Ca = st.number_input('Ca, mmol/L')
#         TyG = st.number_input('Triglyceride-Glucose Index')
#         SHR = st.number_input('Stress Hyperglycemia Ratio')
#         LAD = st.number_input('Left Atrial Diameter, mm')
#         EF = st.number_input('Ejection Fraction, mm')
#         RAD = st.number_input('Right Atrial Diameter, mm')
#         RVSD = st.number_input('Right Ventricular Systolic Diameter, mm')
#         LVSD = st.number_input('Left Ventricular Systolic Diameter, mm')
#
#     submitted = st.form_submit_button('Predict')
#     st.markdown("""
#         <style>
#         .stButton button {
#             width: 100%;
#             font-size: 20px;
#             margin-top: 25px; /* 调整按钮上方的间距 */
#         }
#         </style>
#         """, unsafe_allow_html=True)
#
# # 初始化数据预处理格式中岛屿相关的变量
# if Gender == 'Male':
#     Gender = 1
# elif Gender == 'Female':
#     Gender = 0
#
# if Pneumonia == 'Yes':
#     Pneumonia = 1
# elif Pneumonia == 'No':
#     Pneumonia = 0
#
# category_data = [Gender, Pneumonia]
#
# numerical_data = [RAD, PT, TC, Creatinine, Urea, ALB, GGT, ALT, PLT, WBC, Lacticacid, CRP, NTproBNP, Age, TT, APTT,
#                   Uricacid, RVSD, TroponinT, Na, LVSD, K, Ca, TyG, SHR, LAD, EF, Ddimer]
#
# numerical_data = np.array(numerical_data).reshape(1, -1)  # 转换为二维数组
#
# min_max_scaler = preprocessing.MinMaxScaler()
# numerical_data = min_max_scaler.fit_transform(numerical_data)
#
# format_data = category_data + numerical_data.flatten().tolist()
# format_data = np.array(format_data)
# columns = [
#     'Gender', 'Pneumonia', 'RAD', 'PT', 'TC', 'Creatinine', 'Urea', 'ALB', 'GGT', 'ALT', 'PLT', 'WBC', 'Lactic acid',
#     'CRP', 'NT-proBNP', 'Age', 'TT', 'APTT', 'Uric acid', 'RVSD', 'Troponin T', 'Na', 'LVSD', 'K', 'Ca', 'TyG', 'SHR',
#     'LAD', 'EF', 'D-dimer'
# ]
# format_data = pd.DataFrame([format_data], columns=columns)
#
# # 指定列的顺序
# column_order = [
#     "Gender", "RAD", "PT", "TC", "Creatinine", "Urea", "ALB", "Pneumonia",
#     "GGT", "ALT", "PLT", "WBC", "Lactic acid", "CRP", "NT-proBNP",
#     "Age", "TT", "APTT", "Uric acid", "RVSD", "Troponin T", "Na", "LVSD",
#     "K", "Ca", "TyG", "SHR", "LAD", "EF", "D-dimer"
# ]
# format_data.iloc[:, :2] = format_data.iloc[:, :2].astype(int)
# format_data.iloc[:, 2:] = format_data.iloc[:, 2:].astype(float)
#
# # 重新排列列顺序
# format_data = format_data[column_order]
#
# with (col_form1):
#
#     with open('catboost.pkl', 'rb') as f0:
#         rfc_model0 = pickle.load(f0)
#     with open('xgboost.pkl', 'rb') as f:
#         rfc_model = pickle.load(f)
#         if submitted:
#             # 使用模型对格式化后的数据format_data进行预测,返回预测的类别代码
#             predict_result_code0 = rfc_model0.predict(format_data)
#             pred_proba0 = rfc_model0.predict_proba(format_data)
#
#             # 根据预测结果输出结果
#             if predict_result_code0 == 1:
#                 predict_result_code0_FULL = 1
#                 st.markdown(
#                     f"""<p style="color: black; font-family: 'Times New Roman'; font-size: 16px; font-weight: bold;">The probability of a patient experiencing In-hospital death/DAMA is {pred_proba0[0][1] * 100:.1f} %</p>""",
#                     unsafe_allow_html=True)
#
#             elif predict_result_code0 == 0:
#                 st.markdown(
#                     f"""<p style="color: black; font-family: 'Times New Roman'; font-size: 16px; font-weight: bold;">The probability of adverse prognosis for the patient belonging to the low-risk group is {pred_proba0[0][1] * 100:.1f} %</p>""",
#                     unsafe_allow_html=True)
import streamlit as st
import pickle
import pandas as pd
from sklearn import preprocessing
import numpy as np
import catboost as catb
from pycaret.classification import *

st.markdown("""
    <style>
    .css-18e3th9 {
        padding: 0; /* 取消页面内的默认填充 */
    }
    .css-1d391kg {
        padding: 0; /* 取消列之间的默认填充 */
    }
    </style>
    """, unsafe_allow_html=True)

# Columns layout for the input form (3 columns)
col1, col2, col3 = st.columns([1, 1, 1])

with st.form('user_inputs'):
    with col1:
        Pneumonia = st.selectbox('Pneumonia', options=['Yes', 'No'])
        Gender = st.selectbox('Gender', options=['Female', 'Male'])
        Age = st.number_input('Age, years')
        PT = st.number_input('Prothrombin Time, s')
        Ddimer = st.number_input('D-Dimer, mg/l')
        TC = st.number_input('Total Cholesterol, mmol/L')
        Creatinine = st.number_input('Creatinine, mmol/L')
        Urea = st.number_input('Urea, mmol/L')
        ALB = st.number_input('Albumin, g/L')
        GGT = st.number_input('Gamma-Glutamyl Transferase, U/L')

    with col2:
        ALT = st.number_input('Alanine Aminotransferase, U/L')
        PLT = st.number_input('Platelet Count, 10^9/L')
        WBC = st.number_input('White Blood Cell Count, 10^9/L')
        Lacticacid = st.number_input('Lactic acid, mmol/L')
        CRP = st.number_input('C-Reactive Protein, mg/L')
        NTproBNP = st.number_input('NT-proBNP, pg/ml')
        TT = st.number_input('Thrombin Time, s')
        APTT = st.number_input('Activated Partial Thromboplastin Time, s')
        Uricacid = st.number_input('Uric acid, µmol/L')
        TroponinT = st.number_input('Troponin T, μg/L')

    with col3:
        Na = st.number_input('Na, mmol/L')
        K = st.number_input('K, mmol/L')
        Ca = st.number_input('Ca, mmol/L')
        TyG = st.number_input('Triglyceride-Glucose Index')
        SHR = st.number_input('Stress Hyperglycemia Ratio')
        LAD = st.number_input('Left Atrial Diameter, mm')
        EF = st.number_input('Ejection Fraction, mm')
        RAD = st.number_input('Right Atrial Diameter, mm')
        RVSD = st.number_input('Right Ventricular Systolic Diameter, mm')
        LVSD = st.number_input('Left Ventricular Systolic Diameter, mm')

    submitted = st.form_submit_button('Predict')
    st.markdown("""
        <style>
        .stButton button {
            width: 100%;
            font-size: 20px;
            margin-top: 25px; /* 调整按钮上方的间距 */
        }
        </style>
        """, unsafe_allow_html=True)

# Initialize data preprocessing and model prediction
if Gender == 'Male':
    Gender = 1
elif Gender == 'Female':
    Gender = 0

if Pneumonia == 'Yes':
    Pneumonia = 1
elif Pneumonia == 'No':
    Pneumonia = 0

category_data = [Gender, Pneumonia]

numerical_data = [RAD, PT, TC, Creatinine, Urea, ALB, GGT, ALT, PLT, WBC, Lacticacid, CRP, NTproBNP, Age, TT, APTT,
                  Uricacid, RVSD, TroponinT, Na, LVSD, K, Ca, TyG, SHR, LAD, EF, Ddimer]

numerical_data = np.array(numerical_data).reshape(1, -1)  # 转换为二维数组

min_max_scaler = preprocessing.MinMaxScaler()
numerical_data = min_max_scaler.fit_transform(numerical_data)

format_data = category_data + numerical_data.flatten().tolist()
format_data = np.array(format_data)
columns = [
    'Gender', 'Pneumonia', 'RAD', 'PT', 'TC', 'Creatinine', 'Urea', 'ALB', 'GGT', 'ALT', 'PLT', 'WBC', 'Lactic acid',
    'CRP', 'NT-proBNP', 'Age', 'TT', 'APTT', 'Uric acid', 'RVSD', 'Troponin T', 'Na', 'LVSD', 'K', 'Ca', 'TyG', 'SHR',
    'LAD', 'EF', 'D-dimer'
]
format_data = pd.DataFrame([format_data], columns=columns)

# Specify column order
column_order = [
    "Gender", "RAD", "PT", "TC", "Creatinine", "Urea", "ALB", "Pneumonia",
    "GGT", "ALT", "PLT", "WBC", "Lactic acid", "CRP", "NT-proBNP",
    "Age", "TT", "APTT", "Uric acid", "RVSD", "Troponin T", "Na", "LVSD",
    "K", "Ca", "TyG", "SHR", "LAD", "EF", "D-dimer"
]
format_data.iloc[:, :2] = format_data.iloc[:, :2].astype(int)
format_data.iloc[:, 2:] = format_data.iloc[:, 2:].astype(float)

# Reorder columns
format_data = format_data[column_order]

# Load models and predict
# Load models and predict
with open('catboost.pkl', 'rb') as f0:
    rfc_model0 = pickle.load(f0)

    if submitted:
        # 使用模型对格式化后的数据进行预测
        predict_result_code0 = rfc_model0.predict(format_data)
        pred_proba0 = rfc_model0.predict_proba(format_data)

        # 输出预测的概率
        probability = pred_proba0[0][1] * 100


        # 根据概率值输出患者的风险等级
        if probability <= 40:
            st.markdown(
                    f"""<p style="color: black; font-family: 'Times New Roman'; font-size: 16px; font-weight: bold;">
                        The probability of a patient experiencing MAE is {probability:.1f} %. 
                        The patient is classified as low-risk for MAE.</p>""", unsafe_allow_html=True)
        elif 40 < probability <= 80:
            st.markdown(
                    f"""<p style="color: black; font-family: 'Times New Roman'; font-size: 16px; font-weight: bold;">
                        The probability of a patient experiencing MAE is {probability:.1f} %. 
                        The patient is classified as medium-risk for MAE.</p>""", unsafe_allow_html=True)
        else:
            st.markdown(
                    f"""<p style="color: black; font-family: 'Times New Roman'; font-size: 16px; font-weight: bold;">
                        The probability of a patient experiencing MAE is {probability:.1f} %. 
                        The patient is classified as high-risk for MAE.</p>""", unsafe_allow_html=True)



