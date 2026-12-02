# معرفی فنی ۱۳ مقاله — مبنای شروع مطالعه و اجرا

فهرست مطابق مقالات PDF بارگذاری‌شده است؛ شماره ۰۱ مقاله مروری Mostafavi (2026) است
و در این بسته به عنوان مدل مستقل آموزش داده نمی‌شود.

## P02 — SD-GCN (Zhang et al., 2024)

**مسئله:** پیش‌بینی مثبت/خنثی/منفی برای یک جنبه در متن؛ مانند نظر درباره `food` و `service`.
**معماری:** ورودی `[CLS] sentence [SEP] aspect [SEP]` به BERT می‌رود؛ ویژگی‌ها
با دو MLP آماده شده، Biaffine Attention توزیع روابط بین جفت واژه‌ها را می‌سازد؛
GCN چندکاناله اطلاعات را تجمیع می‌کند؛ Aspect Mask و pooling برای طبقه‌بندی به کار می‌رود.
**داده اصلی:** SemEval 2014 Restaurant/Laptop، SemEval 2015 Restaurant و Twitter.
**آموزش:** Cross-Entropy برای ۳ کلاس، ارزیابی Accuracy/Macro-F1 و Ablation بدون Biaffine/GCN.
**کد:** رسمی `https://github.com/z1898/SD-GCN`؛ نسخه آموزشی مستقل در `src/paperlab/`.
**هشدار:** نسخه آموزشی BERT+biaffine+GCN یکسان با تمام جزئیات مقاله/کد نویسندگان نیست.

## P03 — ATESA-BÆRT (Apostol et al., 2025)

**مسئله:** استخراج عبارت جنبه (ATE) و قطبیت مخصوص همان جنبه (ATSA).
**معماری:** ۱۲ یادگیرنده ناهمگن ساخته شده از BERT/BART و سرهای Linear، BiLSTM، CNN-BiLSTM؛
خروجی‌های برچسب‌گذاری و دسته‌بندی در یک Ensemble ترکیب می‌شوند.
**داده:** SemEval 2016 Restaurant و MAMS. **ارزیابی:** ATE و ATSA با معیارهای مقاله؛
ابهام چند جنبه را جداگانه بررسی کن.
**کد رسمی:** `https://github.com/DS4AI-UPB/ATESA-BAERT`.
**آزمایش پیشنهادی:** ۱۲ مدل کامل در برابر حذف هر خانواده، و تحلیل جملات چند جنبه‌ای.

## P04 — LLaMA QLoRA for ABSA (Fehle et al., 2026)

**مسئله:** ACD، ACSA، E2E و TASD با داده برچسب‌دار محدود.
**معماری:** LLaMA 3 8B و Instruction Fine-Tuning با QLoRA؛ تنظیم قالب Prompt و استخراج
خروجی ساخت‌یافته، مقایسه با Baselineهای کلاسیک و LLM Prompting.
**داده:** Rest-16 (انگلیسی)، GERestaurant (آلمانی). **ارزیابی:** وظیفه‌محور و F1.
**کد رسمی:** `https://github.com/JakobFehle/Fine-Tuning-LLMs-for-ABSA`.
**آزمایش پیشنهادی:** شرایط ۵۰۰ نمونه، ۱۰۰۰ نمونه و Full + مقایسه GPU/Latency.

## P05 — ANDF (Yang et al., 2026)

**مسئله:** MABSA از متن و تصویر در حضور نویز و ناهماهنگی رسانه‌ها.
**معماری:** Aspect Prompt Encoding، جداسازی بصری اطلاعات مرتبط/نویز با Gating و Prototype،
ادغام Transformer با Prototype-Guided Fusion، و طبقه‌بندی/Distillation.
**داده:** Twitter-2015 و Twitter-2017. **ارزیابی:** Accuracy، Macro-F1، اختلال تصویر
و تحلیل خطاهای مرز Neutral/Positive.
**وضعیت کد رسمی:** از PDF قابل تأیید نبود؛ نیاز به ساخت نسخه مستقل مطابق فرمول‌ها.

## P06 — CorMulT (Li et al., 2025)

**مسئله:** تحلیل احساس چندرسانه‌ای وقتی ارتباط صوت/تصویر/متن ضعیف است.
**معماری:** مرحله اول Contrastive Learning برای تخمین ضرایب ارتباط میان رسانه‌ها؛
مرحله دوم استفاده از ضرایب در Transformer ادغام‌کننده و پیش‌بینی احساس.
**داده:** CMU-MOSEI. **ارزیابی:** معیارهای اصلی مقاله روی همان Split و Featureهای رسانه‌ها.
**کد رسمی:** `https://github.com/YAMY1234/CorMulT`.

## P07 — MGT (Mai et al., 2025)

**مسئله:** تزریق اطلاعات صوتی/تصویری به مدل زبانی بدون ورود نویز نامرتبط.
**معماری:** T5 همراه با شاخه موازی Multimodal Flow، Cross-Modal Additive Attention و Gating؛
زیان‌های تطبیق توزیع رسانه‌ها برای آموزش.
**داده:** CMU-MOSI، CMU-MOSEI، MELD. **ارزیابی:** Sentiment Regression/Classification
متناسب با هر دیتاست.
**وضعیت کد رسمی:** در PDF منبع مشخص قابل تأیید نشد.

## P08 — LISA (Zaki et al., 2026)

**مسئله:** طبقه‌بندی احساس چندزبانه با وابستگی کمتر به ترجمه.
**معماری:** تبدیل متن به گراف با گره‌های واژه و روابط بین آن‌ها، نمایش Word2Vec،
دو گزینه GCN و GAT، سپس طبقه‌بندی احساس.
**داده:** انگلیسی، آلمانی، فرانسوی. **ارزیابی:** Accuracy، F1 و انتقال زبان.
**کد رسمی:** `https://github.com/mabdelrahem202/LISA`.

## P09 — Structured Sentiment Graph Parser (Fernández-González, 2026)

**مسئله:** استخراج گراف ساختاری شامل صاحب‌نظر، هدف، عبارت نظر و قطبیت.
**معماری:** Transition-Based Dependency Graph Parsing با Pointer Network برای پیش‌بینی کنش
در ساخت تدریجی گراف؛ متفاوت از طبقه‌بندی دودویی IMDb.
**داده:** مجموعه‌های Structured Sentiment مانند NoReC Fine و MPQA.
**ارزیابی:** معیارهای Structured Sentiment Graph F1 و زمان/حافظه.
**کد رسمی:** `https://github.com/danifg/SSAPointer`.

## P10 — EKMG (Liu et al., 2025)

**مسئله:** هم‌ترازی دقیق جنبه‌های متن و تصویر با دانش بیرونی.
**معماری:** Image Tags و گراف AMR برای تقویت معنا، پاک‌سازی نویز دانش،
GAT و Multi-granularity Alignment، Contrastive Image–Text Learning.
**داده:** Twitter-2015 و Twitter-2017. **ارزیابی:** Accuracy/F1 و حذف مؤلفه‌های دانش بیرونی.
**وضعیت کد رسمی:** لینک معتبر از متن PDF احراز نشد.

## P11 — TMFN (Fu et al., 2025)

**مسئله:** تحلیل چندرسانه‌ای با برتری اطلاعات متنی و ویژگی‌های چندمقیاسی.
**معماری:** Pyramid/Multi-Scale Convolutions و Channel Attention، Text Gating Unit (TGU)،
Text-Based Channel-Wise Attention Transformer (TCAT)، و Unsupervised Contrastive Loss.
**داده:** CMU-MOSI، CMU-MOSEI، CH-SIMS. **ارزیابی:** معیارهای Classification/Regression هر dataset.
**وضعیت کد رسمی:** در PDF مشخص نشد.

## P12 — Multilingual Prompt Fine-Tuning (Ullah et al., 2025)

**مسئله:** تحلیل احساس در هشت زبان و با داده آموزشی اندک.
**معماری:** mBERT و XLM-R، آموزش با قالب‌های Prefix و Cloze، مقایسه با TF-IDF+SVM
و CNN–LSTM.
**داده:** عربی، انگلیسی، فرانسوی، آلمانی، هندی، ایتالیایی، پرتغالی، اسپانیایی.
**ارزیابی:** انتقال بین زبان‌ها در مقابل Fine-Tuning معمولی و Few-Shot.
**وضعیت کد رسمی:** در PDF مشخص نشد.

## P13 — BOPSO (Sharma et al., 2025)

**مسئله:** انتخاب ویژگی برای طبقه‌بندی احساس متن پر‌بُعد.
**معماری:** Binary PSO با عملگرهای بولی Adder/Subtractor/XOR در به‌روزرسانی ماسک ویژگی؛
مقایسه تابع‌های امتیازدهی Chi-Square، Information Gain و غیره؛ طبقه‌بندی با NB/SVM/ANN.
**داده:** ۹ دیتاست گوناگون؛ **ارزیابی:** Accuracy، F1، تعداد ویژگی‌های انتخاب‌شده و زمان.
**وضعیت کد رسمی:** در PDF مشخص نشد. این مقاله مبتنی بر Feature Selection است، نه Transformer.

## P14 — Human vs LLM Agreement (Bojić et al., 2025)

**مسئله:** مقایسه پایایی برچسب‌گذاری انسان و چند LLM در Sentiment، Sarcasm، Intensity و ...
**معماری:** مدل عصبی جدیدی آموزش داده نمی‌شود؛ چند LLM موجود و ۳۳ برچسب‌گذار انسانی
روی ۱۰۰ متن مقایسه شده‌اند.
**ارزیابی:** Krippendorff alpha، توافق برچسب‌گذاران، پایداری در چند زمان.
**وضعیت:** پروژه `EVALUATION_ONLY`؛ برای بازتولید دقیق، آیتم‌ها، دستورالعمل و نسخه مدل‌ها لازم است.
