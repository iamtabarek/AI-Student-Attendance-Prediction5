import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# -----------------------------
# 1️⃣ بيانات الطلاب والأيام
students = [
    {"ID": 1, "Name": "Ahmed"},
    {"ID": 2, "Name": "Sara"},
    {"ID": 3, "Name": "Omar"},
    {"ID": 4, "Name": "Laila"}
]

days = [f"Day{i+1}" for i in range(7)]  # أسبوع كامل

# إنشاء DataFrame فارغ
columns = ["ID", "Name"] + days
df = pd.DataFrame(columns=columns)
for s in students:
    df = pd.concat([df, pd.DataFrame([{"ID": s["ID"], "Name": s["Name"]}])], ignore_index=True)

# -----------------------------
# 2️⃣ تسجيل الحضور أسبوعيًا
print("\n📌 Welcome to Attendance Registration!")
print("Enter 'p' = present, 'a' = absent for each student\n")

for day in range(7):
    print(f"\n--- {days[day]} ---")
    for idx, row in df.iterrows():
        while True:
            status = input(f"{row['Name']} (p/a): ").strip().lower()
            if status in ["p", "a"]:
                df.at[idx, days[day]] = status
                break
            else:
                print("❌ Invalid input, only 'p' or 'a' allowed")

    # -----------------------------
    # تنبيه بعد كل يوم عن الطلاب الغائبين يومين متتاليين
    print("\n⚠️ Checking for students with 2 consecutive absences so far...")
    for idx, row in df.iterrows():
        consecutive_abs = 0
        alert_flag = False
        for d in range(day + 1):
            if row[days[d]] == "a":
                consecutive_abs += 1
                if consecutive_abs >= 2:
                    alert_flag = True
            else:
                consecutive_abs = 0
        if alert_flag:
            print(f"⚠️ {row['Name']} has 2+ consecutive absences!")

# -----------------------------
# 3️⃣ حفظ CSV لكل طالب
if not os.path.exists("attendance_csv"):
    os.mkdir("attendance_csv")

for idx, row in df.iterrows():
    student_df = pd.DataFrame({
        "Day": days,
        "Status": [row[d] for d in days]
    })
    student_df.to_csv(f"attendance_csv/{row['Name']}.csv", index=False)

print("\n✅ Attendance saved in 'attendance_csv' folder.")

# -----------------------------
# 4️⃣ حساب الميزات الذكية للتنبؤ بالغياب
def extract_features(row, days):
    statuses = [1 if s == "p" else 0 for s in row[days]]  # 1=present, 0=absent
    attendance_rate = sum(statuses) / len(statuses)

    # حساب أكبر عدد من الغيابات أو الحضور المتتالي
    max_abs = max_pres = count_abs = count_pres = 0
    for s in statuses:
        if s == 0:
            count_abs += 1
            count_pres = 0
        else:
            count_pres += 1
            count_abs = 0
        max_abs = max(max_abs, count_abs)
        max_pres = max(max_pres, count_pres)

    # تعديل معدل الحضور حسب القواعد الذكية
    if max_abs >= 2:
        attendance_rate -= 0.2
    if max_pres >= 3:
        attendance_rate += 0.1
    attendance_rate = min(max(attendance_rate, 0), 1)

    return [attendance_rate, max_abs, max_pres]

# تجهيز البيانات للنموذج
X = np.array([extract_features(row, days) for idx, row in df.iterrows()])

# -----------------------------
# 5️⃣ نموذج Logistic Regression لتوقع الغياب
y_dummy = np.array([0, 1, 0, 1][:len(df)])  # توليد فئات لتجنب خطأ الفئة الواحدة
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = LogisticRegression()
model.fit(X_scaled, y_dummy)

# التنبؤ باحتمال الغياب غدًا
df["Predicted_Absent_Tomorrow"] = model.predict_proba(X_scaled)[:, 1]

# -----------------------------
# 6️⃣ حساب عدد الأيام الحاضرة لكل طالب
df["Days_Present"] = df[days].apply(lambda x: sum(x == "p" for x in x), axis=1)

# عرض النتائج النهائية
print("\n--- Weekly Attendance Summary ---")
print(df[["Name", "Days_Present", "Predicted_Absent_Tomorrow"]])

# -----------------------------
# 7️⃣ رسم بياني لاحتمال الغياب
plt.figure(figsize=(8, 5))
plt.bar(df["Name"], df["Predicted_Absent_Tomorrow"] * 100, color='salmon')
plt.ylabel("Predicted Absence % Tomorrow")
plt.title("Attendance Prediction for Tomorrow")
plt.show()
