# מדריך הרצה ואימון ב-Google Colab (לשותף ולסוכן שלו)

קובץ זה מסביר איך להריץ את אימון ה-`SNN` על **GPU בענן של Google Colab** (במקום על ה-CPU של המק) כדי להאיץ את האימון פי 10–30.

---

## 1. באילו משאבים להשתמש ב-Google Colab (עם Gemini Pro / Colab)
בתפריט למעלה ב-Colab: **`Runtime` -> `Change runtime type` -> `Hardware accelerator`**:
- אם יש גישה דרך המנוי לכרטיסי **`L4 GPU`** (`24 GB VRAM`) או **`A100 GPU`** (`40 GB VRAM`) — בחרו באחד מהם, הם המהירים ביותר.
- גם **`T4 GPU`** (`16 GB VRAM`, זמין גם בחינמי) יריץ את האימון המלא בדקות ספורות.
- אם מופיעה אפשרות **`High-RAM`**, כדאי לסמן אותה כי `EventDroneDataset` טוען את קובצי ה-`.csv` לזיכרון כדי שהאימון יהיה מהיר.

---

## 2. הכנת הנתונים ב-Google Drive (פעם אחת)
הקוד כבר נמצא כאן ב-GitHub, אבל הדאטה הכבד לא עולה ל-GitHub (`.gitignore`).
כדי ש-Colab יראה את הדאטה, מעלים ל-Google Drive תיקייה בשם `Drone_SNN_Data/` שמכילה רק שני דברים:
1. `csv/` — כל קובצי ה-`.csv` מתוך `Tagged_data/raw/Metavision_Output/` (בלי `.avi`).
2. `npy_bboxes/` — תיקיית `Tagged_data/npy_bboxes/`.

---

## 3. פקודות להרצה בתוך מחברת Colab (תא אחרי תא)

### תא 1: חיבור Google Drive, משיכת הקוד והתקנת `SpikingJelly`
```python
from google.colab import drive
drive.mount('/content/drive')

!git clone https://github.com/nachsma2026/Mac_os.git /content/project
%cd /content/project
!pip install -q spikingjelly tqdm
```
*(אם הריפו פרטי ב-GitHub, יש לוודא חיבור SSH/Token או להעלות את תיקיית הקוד ישירות ל-Drive).*

### תא 2: הרצת אימון ה-`Conv-SNN` המלא על GPU
הפקודה הבאה מריצה על **כל** הקלטות ה-`Train` (`79`) וה-`Val` (`16`) מתוך `splits.json`, עם `AdaptiveMaxPool2d` ו-`CUDA GPU`:
```python
!python3 train_snn_baseline.py \
  --epochs 15 \
  --batch-size 32 \
  --max-train 0 \
  --max-val 0 \
  --downsample 4
```
*(כאשר `--max-train 0` ו-`--max-val 0` אומרים לקוד לטעון את כל הקבצים, ו-`--downsample 4` מריץ ברזולוציה `180 x 320`).*

### תא 3: הערכה סופית על קבוצת ה-`Test` (`19` ההקלטות הנעולות)
```python
!python3 eval_snn.py --checkpoint best_snn.pt --split test
```

*(אם קובצי ה-`.csv` וה-`.npy` יושבים ב-Drive כקובצי `.zip` בתוך `Drone_SNN_Data/`, מחלצים אותם לדיסק המהיר של Colab בשנייה אחת לפני ההרצה):*
```bash
mkdir -p Tagged_data/raw/Metavision_Output Tagged_data/npy_bboxes
unzip -q -o /content/drive/MyDrive/Drone_SNN_Data/csv.zip -d Tagged_data/raw/Metavision_Output
unzip -q -o /content/drive/MyDrive/Drone_SNN_Data/npy_bboxes.zip -d Tagged_data/npy_bboxes
```
*(אם `unzip` יצר תיקיית משנה `Tagged_data/npy_bboxes/npy_bboxes`, אפשר לאחד עם `mv Tagged_data/npy_bboxes/npy_bboxes/* Tagged_data/npy_bboxes/ 2>/dev/null || true`).*

---

## 4. הנחיה לסוכן של השותף
אם הסוכן של דניאל עובד על התיקייה לאחר `git pull`:
1. קרא את `Partner_Technical_Brief.md` ואת `Colab_Training_Guide.md`.
2. אל תשתמש ב-`convert_raw.sh` המלא על ה-`.avi`; השתמש ב-`convert_batch_csv.sh` אם צריך להמיר `.raw` ל-`.csv`.
3. האימון מוגדר ב-`train_snn_baseline.py` (מזהה אוטומטית `cuda` -> `mps` -> `cpu`).
4. השלב הבא אחרי אימון הבסיס: התאמת `cecilia-zz-jy/MG-SNN` של זאנג ל-`splits.json` והשוואה מול ה-`Conv-SNN` שלנו.
