from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

## Load and Prepare Data ##
data_url = "https://docs.google.com/spreadsheets/d/133xJ1rNqd-FC0GFG_vl88yZiCVq4ijAMm4weBqDuG1Y/export?format=csv&gid=232975395"
df = pd.read_csv(data_url)

# เนื่องจากไม่มีคอลัมน์ patient_id โดยตรงเราจะใช้คอลัมน์ 'summary' เป็นตัวระบุผู้ป่วย และใช้คอลัมน์ 'search_term' เป็นอาการ
df.rename(columns={'summary': 'patient_id', 'search_term': 'symptom'}, inplace=True)

# ทำ Mapping อาการของผู้ป่วยที่มีข้อมูลเป็นภาษาอังกฤษให้มีความหมายตรงกับอาการที่เป็นภาษาไทย
symp_map = {
    'animal bite': 'สัตว์กัด', 'bloody urine': 'ปัสสาวะมีเลือด', 'fever': 'ไข้', 'headache': 'ปวดหัว',
    'exertion fatique': 'เหนื่อยง่าย', 'eye pain': 'ปวดตา', 'sneezing': 'จาม',
    'sore throatstuffy nose': 'เจ็บคอ,คัดจมูก', 'runny nose': 'น้ำมูกไหล',
    'coughlightheaded': 'ไอ,วิงเวียนศีรษะ', 'cough': 'ไอ', 'มีเสมหะ': 'มีเสมหะ',
    'sore throat': 'เจ็บคอ', 'headachecough': 'ปวดหัว,ไอ', 'yellowish skin': 'ผิวเหลือง',
    'itch': 'คัน', 'loss of appetite': 'เบื่ออาหาร', 'weight lossstomachache': 'น้ำหนักลด,ปวดท้อง',
    'diarrhea': 'ท้องเสีย', 'stomachache': 'ปวดท้อง', 'ankle pain': 'ปวดข้อเท้า',
    'armpit lump': 'ก้อนที่รักแร้', 'skin lumpacne': 'ก้อนที่ผิวหนัง,สิว', 'back pain': 'ปวดหลัง',
    'blurry vision': 'ตามัว', 'stuffy nose': 'คัดจมูก', 'night coughfever': 'ไอตอนกลางคืน,ไข้',
    'labored breathing': 'หายใจลำบาก', 'phlegm': 'มีเสมหะ', 'wheezing': 'หายใจมีเสียงหวีด',
    'nasal congestion': 'คัดจมูก', 'dry skin': 'ผิวแห้ง', 'ear pain': 'ปวดหู',
    'ear discharge': 'หูมีน้ำไหล', 'hearing loss': 'การได้ยินลดลง',
    'ear dischargeear pain': 'หูมีน้ำไหล,ปวดหู', 'hearing lossear discharge': 'การได้ยินลดลง,หูมีน้ำไหล',
    'eye discharge': 'ขี้ตาเยอะ', 'foot pain': 'ปวดเท้า', 'genitals itching': 'คันอวัยวะเพศ',
    'skin rash': 'ผื่น', 'joint pain': 'ปวดข้อ', 'decreased stool caliber': 'อุจจาระขนาดเล็กลง',
    'neck pain': 'ปวดคอ', 'dry throat': 'คอแห้ง', 'stuffy ears': 'หูอื้อ',
    'hoarseness': 'เสียงแหบ', 'pain on swallowing': 'เจ็บขณะกลืน', 'difficulty speaking': 'พูดลำบาก',
    'difficulty swallowingsore throat': 'กลืนลำบาก,เจ็บคอ', 'straining to urinate': 'เบ่งปัสสาวะ',
    'itchy nosesneezing': 'คันจมูก,จาม', 'breathless on lying': 'หายใจลำบากเวลานอนราบ'
}

def normalize_symptoms(symp_str):
    """
    Normalizes symptoms and splits them by comma, handling potential spaces.
    Returns a list of individual symptoms.
    """
    if not isinstance(symp_str, str):
        return [symp_str]
    
    symp_str = symp_map.get(symp_str.lower().strip(), symp_str.lower().strip())
    symp = [s.strip() for s in symp_str.split(',')]
    return symp

df['symptom'] = df['symptom'].apply(normalize_symptoms)
df = df.explode('symptom').reset_index(drop=True)

# จัดกลุ่มอาการ (symptom) ให้กับผู้ป่วยแต่ละคน (patient_id) โดยนำอาการทั้งหมดที่ผู้ป่วยคนนั้นเคยเลือกมารวมไว้ในรูปแบบของ list โดยจะมีฟังก์ชัน set รับรายการอาการของผู้ป่วยแต่ละคนเข้ามา และแปลงมันให้เป็น set ซึ่งมีคุณสมบัติพิเศษคือจะไม่เก็บค่าที่ซ้ำกันโดยอัตโนมัติ ทำให้ทุกอาการที่ซ้ำกันถูกลบออกไป
symp_bask = df.groupby('patient_id')['symptom'].apply(lambda x: list(set(x))).reset_index()

# ทำหน้าที่กรองข้อมูลเพื่อลบผู้ป่วยที่มีอาการเพียงอย่างเดียวออก เพราะการทำ Association Rule Mining ต้องการข้อมูลที่มีความสัมพันธ์ระหว่างอาการอย่างน้อย 2 อย่างขึ้นไป เพื่อที่จะสร้าง rule ในรูปแบบ A -> B ได้
symp_bask = symp_bask[symp_bask['symptom'].apply(len) > 1]

from mlxtend.preprocessing import TransactionEncoder
te = TransactionEncoder()
te_ary = te.fit(symp_bask['symptom']).transform(symp_bask['symptom'])
df_encoded = pd.DataFrame(te_ary, columns=te.columns_)

## Build Model and Association Rules ##
# ค้นหา Frequent Itemsets ด้วย Apriori โดยให้ชุดอาการนั้นต้องเกิดขึ้นอย่างน้อย 2% ของผู้ป่วยทั้งหมด
frequent_itemsets = apriori(df_encoded, min_support=0.01, use_colnames=True)
rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.2)
rules = rules.sort_values(by='lift', ascending=False).reset_index(drop=True)

## Create API with FastAPI ##
app = FastAPI()

class SymptomRequest(BaseModel):
    selected_symptoms: list[str]

def recommend_symptoms(selected_symptoms, rules_df):
    """
    Function to recommend symptoms from a list of selected symptoms.
    """
    recommended_symptoms = set()
    for _, rule in rules_df.iterrows():
        if set(selected_symptoms).issuperset(rule['antecedents']):
            recommended_symptoms.update(list(rule['consequents']))
    
    recommended_symptoms -= set(selected_symptoms)
    
    return list(recommended_symptoms)

@app.post("/recommend_symptoms")
def get_recommendations(request: SymptomRequest):
    """
    API endpoint to recommend related symptoms based on the patient's selected symptoms.
    """
    recommended_list = recommend_symptoms(request.selected_symptoms, rules)
    return {"คำค้นหายอดนิยม": recommended_list}
