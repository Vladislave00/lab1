# Musical Instruments Classifier (CPU, ONNX, Gradio)

Классификация изображений на 3 класса: **guitar_acoustic**, **violin**, **keyboard**.  
Transfer learning с `timm` (ResNet18 и MobileNetV3-Small). Обучение и инференс на CPU.

## Структура
- `data/raw/<class>/` — сырые изображения (собранные самостоятельно).
- `data/processed/` — автосплиты `train/val/test`.
- `experiments/` — код обучения, экспорт ONNX, фиксированные сиды, датаклассы.
- `notebooks/01_experiments.ipynb` — подбор гиперпараметров, кривые, сравнение.
- `app/app.py` — Gradio-приложение (ONNXRuntime, CPU).
- `reports/` — графики кривых и confusion matrix, JSON/CSV метрик.
- `models/` — веса и `.onnx`, `classes.json`.

## Установка
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
