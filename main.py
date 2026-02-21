from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
import cv2
import numpy as np
import uvicorn
from io import BytesIO
from PIL import Image
import logging
import os
import sys

# --- Настройка логирования ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- Константы ---
COIN_CLASS_ID = 0  # ID класса монеты в вашей модели
COIN_DIAMETER_MM = 20.5  # Диаметр монеты в мм

# --- Загрузка модели ---
# Ищем модель в разных возможных местах
possible_paths = [
    "best.pt",
    "/opt/render/project/src/best.pt",
    os.path.join(os.path.dirname(__file__), "best.pt")
]

model = None
for path in possible_paths:
    if os.path.exists(path):
        model_path = path
        logger.info(f"Модель найдена по пути: {model_path}")
        model = YOLO(model_path)
        break

if model is None:
    logger.error("Модель best.pt не найдена!")
    # Не останавливаем приложение, но логируем ошибку
else:
    logger.info("Модель YOLO успешно загружена.")

app = FastAPI(title="Seed Detection API")

# --- Настройка CORS ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def calculate_scale_from_detections(coin_detections, img_shape):
    """Вычисляет масштаб по монете"""
    scales = []
    for det in coin_detections:
        x1, y1, x2, y2 = det['bbox']
        # Средний диаметр в пикселях
        diameter_px = ((x2 - x1) + (y2 - y1)) / 2.0
        if diameter_px > 0:
            scale = COIN_DIAMETER_MM / diameter_px
            scales.append(scale)

    if scales:
        return float(np.mean(scales))
    else:
        return None


@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...)):
    """
    Endpoint для анализа изображения.
    Принимает файл изображения, возвращает JSON с результатами.
    """
    request_id = os.urandom(4).hex()  # Уникальный ID для отслеживания запроса
    logger.info(f"[{request_id}] Получен файл: {file.filename}")

    # Проверяем, загружена ли модель
    if model is None:
        logger.error(f"[{request_id}] Модель не загружена")
        return JSONResponse(
            status_code=503,
            content={"error": "Модель не загружена. Проверьте наличие файла best.pt"}
        )

    try:
        # 1. Читаем изображение из запроса
        contents = await file.read()

        # Проверяем размер файла
        if len(contents) == 0:
            return JSONResponse(status_code=400, content={"error": "Пустой файл"})

        if len(contents) > 10 * 1024 * 1024:  # 10 MB
            return JSONResponse(status_code=400, content={"error": "Файл слишком большой (макс. 10 MB)"})

        # Конвертируем байты в массив OpenCV
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            return JSONResponse(status_code=400, content={
                "error": "Не удалось прочитать изображение. Поддерживаются форматы: JPG, PNG, JPEG"})

        # 2. Запускаем инференс модели
        logger.info(f"[{request_id}] Запуск инференса модели...")
        results = model(img, conf=0.4)
        logger.info(f"[{request_id}] Инференс завершен")

        # 3. Собираем детекции
        coin_detections = []
        seed_detections = []
        all_detections_for_json = []

        for r in results:
            boxes = r.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0].item())
                cls = int(box.cls[0].item())
                label = model.names[cls]

                det = {
                    'bbox': (x1, y1, x2, y2),
                    'confidence': conf,
                    'class_id': cls,
                    'class_name': label
                }

                detection_json = {
                    'class_name': label,
                    'confidence': round(conf, 4),
                    'x1': int(x1), 'y1': int(y1), 'x2': int(x2), 'y2': int(y2)
                }
                all_detections_for_json.append(detection_json)

                if cls == COIN_CLASS_ID:
                    coin_detections.append(det)

        # 4. Вычисляем масштаб
        scale = calculate_scale_from_detections(coin_detections, img.shape)

        # 5. Если монета не найдена
        if scale is None:
            logger.warning(f"[{request_id}] Монета не обнаружена на изображении")
            return JSONResponse(status_code=400, content={
                "error": "Монета не обнаружена на изображении. Пожалуйста, включите монету в кадр.",
                "detections": all_detections_for_json
            })

        # 6. Считаем данные по семенам
        seeds_data = []
        for det in all_detections_for_json:
            if det['class_name'].lower() != 'coin':  # Ищем все, что не монета
                width_px = det['x2'] - det['x1']
                height_px = det['y2'] - det['y1']
                width_mm = round(width_px * scale, 3)
                height_mm = round(height_px * scale, 3)
                area_mm2 = round(width_mm * height_mm, 3)

                seeds_data.append({
                    'class_name': det['class_name'],
                    'confidence': det['confidence'],
                    'x1': det['x1'], 'y1': det['y1'],
                    'x2': det['x2'], 'y2': det['y2'],
                    'width_mm': width_mm,
                    'height_mm': height_mm,
                    'area_mm2': area_mm2
                })

        # 7. Считаем статистику
        total_seeds = len(seeds_data)
        avg_width = 0
        avg_height = 0
        avg_area = 0

        if total_seeds > 0:
            avg_width = round(sum(d['width_mm'] for d in seeds_data) / total_seeds, 3)
            avg_height = round(sum(d['height_mm'] for d in seeds_data) / total_seeds, 3)
            avg_area = round(sum(d['area_mm2'] for d in seeds_data) / total_seeds, 3)

        # 8. Формируем итоговый JSON
        response_data = {
            "success": True,
            "scale_mm_per_px": round(scale, 5),
            "total_seeds": total_seeds,
            "average_dimensions": {
                "width_mm": avg_width,
                "height_mm": avg_height,
                "area_mm2": avg_area
            },
            "seeds": seeds_data
        }

        logger.info(f"[{request_id}] Успешно обработано. Найдено семян: {total_seeds}")
        return JSONResponse(content=response_data)

    except Exception as e:
        logger.error(f"[{request_id}] Ошибка при обработке: {str(e)}")
        return JSONResponse(
            status_code=500,
            content={"error": f"Внутренняя ошибка сервера: {str(e)}"}
        )


@app.get("/health")
async def health_check():
    """Эндпоинт для проверки работоспособности сервера"""
    model_status = "loaded" if model is not None else "not_loaded"
    return {
        "status": "ok",
        "message": "Server is running",
        "model": model_status,
        "python_version": sys.version
    }


@app.get("/")
async def root():
    """Корневой эндпоинт с информацией об API"""
    return {
        "name": "Seed Detection API",
        "version": "1.0.0",
        "endpoints": {
            "/": "GET - This info",
            "/health": "GET - Health check",
            "/analyze": "POST - Upload image for analysis"
        }
    }


# Для локального тестирования (не используется на Render)
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)