# نظام تسجيل حضور الطلبة بكود الكارنيه

## تشغيل سريع
```
pip install -r requirements.txt
jupyter notebook
```
افتح الدفاتر بالترتيب (الموديل `models/ova_W.npz` وداتا الأرقام `data/digits/` جاهزين، فتقدر تروح للدفتر 05 على طول).

| الدفتر | المحتوى |
|---|---|
| 00_eda | EDA شامل للداتا (الملفات، الشيت، التشويهات، الـ splits، التسريب، الأرقام، جودة القراءة) + الخلاصة |
| 01_roi_and_digit_split | ROI بالـ slicing + فصل الأرقام بمجموع الأعمدة (سكشن 1) |
| 02_dataset_and_augmentation | تجهيز الصورة + بناء داتا الأرقام + Augmentation (سكشن 2/3) |
| 03_train_logistic_regression_ova | Logistic Regression One-vs-All بـ Gradient Descent (سكشن 6/7) |
| 04_test_on_test_split | **الاختبار الرسمي على سبليت الـ test المخصص (من غير كاميرا)**، وحد الثقة بيتختار على val |
| 05_live_camera | الكاميرا اللايف للاستخدام الفعلي فقط (`RUN_LIVE=False` افتراضيًا) + محاكاة على كروت الـ test |
| 06_attendance_sheet | الشيت والحمايات وكتابة "حاضر"، مختبرة على كروت الـ test |

## الداتا
- `data/excel/train|val|test.xlsx` + `data/images/train|val|test/` : 840 / 180 / 180 كارنيه (التقسيم على مستوى الكارنيه).
- `data/demo_images/` + `data/excel/demo_cards.xlsx` : 1200 صورة كارنيه لطلبة الشيت `data/students.csv` (مش مستخدمة في التدريب، للتقييم والمحاكاة).
- `data/digits/*.npz` : صور الأرقام 28x28 (16 لكل كارنيه).
- النتيجة بتتكتب في `outputs/attendance.csv`.

## للاختبار بكارنيهك الحقيقي
حط كوده واسمه في `data/students.csv`، وشغّل `05_live_camera`. اظبط `scale` في `guide_rect` لو الأرقام صغيرة/كبيرة جوه المستطيل.

## النسخة المشروحة (English explanations)
كل دفتر له نسخة `*_explained.ipynb`: بعد كل خلية كود خلية شرح بالإنجليزي، ومعاها `07_utils_walkthrough.ipynb` اللي بيشرح `utils.py` دالة دالة. النسخ دي فيها المخرجات والرسومات جاهزة، وبتتشغّل من نفس فولدر المشروع (محتاجة `utils.py` و`data/` و`models/`).

## شيت الاختبار
`data/test_roster.csv` = `students.csv` + أكواد كروت الـ test بأسماء مؤقتة (بيتبني بـ `make_test_roster`)، عشان كروت الـ test أكوادها عشوائية مش موجودة في شيت الطلبة. صور `demo_images` بتتستخدم في الـ EDA بس.
