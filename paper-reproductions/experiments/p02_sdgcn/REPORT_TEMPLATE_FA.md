# کارت یادگیری و بازتولید: P02 SD-GCN

## ۱. مسئله و ورودی

- Task: Aspect Sentiment Classification (ASC) — تشخیص مثبت/منفی/خنثی برای هر جنبه
- ورودی: جمله + جنبه (مثلاً `The food is good but the service is slow.` / `service`)
- خروجی: polarity همان جنبه؛ نه احساس کل جمله

## ۲. معماری و تئوری

`Input sentence + Aspect → BERT → Biaffine dependency scorer → Syntactic graph → GCN → Aspect representation → Softmax`

- BERT: نمایش زمینه‌ای هر توکن را با Self-Attention محاسبه می‌کند
- Biaffine: امتیاز رابطه سر/وابسته بین واژه‌ها را محاسبه می‌کند (برای وابستگی نحوی)
- GCN: اطلاعات گره‌های همسایه روی گراف را به‌روز می‌کند
- Aspect aggregation: تنها نمایش مرتبط با جنبه را برای تصمیم نهایی خلاصه می‌کند
- Loss: cross-entropy برای کلاس احساس

## ۳. دیتاست و منابع اصلی

- Twitter; SemEval 2014 Restaurant; SemEval 2014 Laptop; SemEval 2015 Restaurant
- DOI: https://doi.org/10.1007/s44196-024-00419-6
- کد رسمی اعلام‌شده توسط مقاله: https://github.com/z1898/SD-GCN
- برای اعداد اصلی و تفاوت پیاده‌سازی به `results/p02_sdgcn/PAPER_REPORTED_METRICS.md` مراجعه کن.

## ۴. اجرای خودمان — بعد از Colab پر شود

| مورد | مقدار |
| --- | --- |
| کد و Git commit | هنوز اجرا نشده |
| نوع اجرا | کد رسمی / مستقل / مدل آموزشی |
| منبع دقیق داده‌ها | هنوز مشخص نشده |
| SHA256 مجموعه‌های train/valid/test | خروجی metrics.json |
| GPU و PyTorch | خروجی environment.json |
| Seedها | هنوز اجرا نشده |
| Accuracy / Macro-F1 | هنوز اجرا نشده |
| اختلاف با مقاله | فقط پس از همسان‌سازی پروتکل |

## ۵. مشاهدات پژوهشی و فرصت نوآوری

- خطاهای متن‌های دارای چند جنبه و تضاد احساس
- حساسیت به وابستگی نحوی طولانی و تغییر حوزه
- آزمایش حذف Biaffine / GCN و مقایسه با BERT خالص
- مقایسه با مدل‌های LLM و گراف در بنچمارک یکسان
