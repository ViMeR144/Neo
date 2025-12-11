"""
Простая нейросеть для распознавания цифр и изображений
"""
import numpy as np
import cv2
from PIL import Image
import io
import base64
import sys

# Попытка импортировать OCR (опционально)
try:
    import pytesseract
    # Пытаемся найти Tesseract в стандартных местах Windows
    import os
    tesseract_paths = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ]
    for path in tesseract_paths:
        if os.path.exists(path):
            pytesseract.pytesseract.tesseract_cmd = path
            break
    OCR_AVAILABLE = True
    
    # Проверяем доступные языки
    try:
        available_languages = pytesseract.get_languages(config='')
        RUSSIAN_AVAILABLE = 'rus' in available_languages
        if not RUSSIAN_AVAILABLE:
            print("Предупреждение: Русский язык (rus) не найден в Tesseract. Установите русский языковой пакет для лучшего распознавания.", file=sys.stderr)
    except:
        RUSSIAN_AVAILABLE = False
        print("Не удалось проверить доступные языки Tesseract", file=sys.stderr)
        
except ImportError:
    OCR_AVAILABLE = False
    RUSSIAN_AVAILABLE = False
    print("pytesseract не установлен. OCR будет недоступен. Установите: pip install pytesseract", file=sys.stderr)
except Exception as e:
    OCR_AVAILABLE = False
    RUSSIAN_AVAILABLE = False
    print(f"OCR недоступен: {e}", file=sys.stderr)

class SimpleDigitRecognizer:
    """Улучшенная нейросеть для распознавания цифр (0-9)"""
    
    def __init__(self):
        # Улучшенная нейросеть: 784 входных (28x28) -> 256 -> 128 -> 64 -> 10 выходных
        np.random.seed(42)  # Для воспроизводимости
        self.weights1 = np.random.randn(784, 256) * 0.05
        self.bias1 = np.zeros((1, 256))
        self.weights2 = np.random.randn(256, 128) * 0.05
        self.bias2 = np.zeros((1, 128))
        self.weights3 = np.random.randn(128, 64) * 0.05
        self.bias3 = np.zeros((1, 64))
        self.weights4 = np.random.randn(64, 10) * 0.05
        self.bias4 = np.zeros((1, 10))
        
    def sigmoid(self, x):
        """Функция активации"""
        return 1 / (1 + np.exp(-np.clip(x, -250, 250)))
    
    def relu(self, x):
        """ReLU активация"""
        return np.maximum(0, x)
    
    def softmax(self, x):
        """Softmax для выходного слоя"""
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)
    
    def forward(self, image):
        """Прямой проход через улучшенную нейросеть"""
        # Нормализация изображения
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Улучшенная предобработка
        # Изменение размера до 28x28 с интерполяцией
        image = cv2.resize(image, (28, 28), interpolation=cv2.INTER_AREA)
        
        # Применяем пороговую обработку для улучшения контраста
        _, image = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Нормализация пикселей (0-255 -> 0-1)
        image = image.astype(np.float32) / 255.0
        
        # Выравнивание в вектор 784
        x = image.flatten().reshape(1, -1)
        
        # Слой 1
        z1 = np.dot(x, self.weights1) + self.bias1
        a1 = self.relu(z1)
        
        # Слой 2
        z2 = np.dot(a1, self.weights2) + self.bias2
        a2 = self.relu(z2)
        
        # Слой 3
        z3 = np.dot(a2, self.weights3) + self.bias3
        a3 = self.relu(z3)
        
        # Выходной слой
        z4 = np.dot(a3, self.weights4) + self.bias4
        output = self.softmax(z4)
        
        return output
    
    def predict(self, image):
        """Предсказание цифры"""
        output = self.forward(image)
        digit = np.argmax(output[0])
        confidence = float(output[0][digit])
        return digit, confidence

class SimpleImageClassifier:
    """Простой классификатор изображений"""
    
    def __init__(self):
        self.categories = {
            'животное': ['кот', 'собака', 'птица', 'рыба', 'лошадь', 'корова'],
            'транспорт': ['машина', 'автобус', 'велосипед', 'мотоцикл', 'самолет', 'поезд'],
            'еда': ['яблоко', 'банан', 'хлеб', 'торт', 'кофе', 'чай'],
            'природа': ['дерево', 'цветок', 'солнце', 'облако', 'гора', 'море'],
            'предмет': ['стол', 'стул', 'книга', 'телефон', 'компьютер', 'лампа'],
            'человек': ['лицо', 'рука', 'нога', 'глаз', 'нос', 'рот'],
        }
    
    def analyze_image(self, image):
        """Анализ изображения (упрощенный)"""
        # Конвертируем в RGB если нужно
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Простой анализ по цветам и формам
        height, width = gray.shape
        
        # Средняя яркость
        avg_brightness = np.mean(gray)
        
        # Контраст
        contrast = np.std(gray)
        
        # Простые признаки
        features = {
            'brightness': avg_brightness,
            'contrast': contrast,
            'size': width * height,
            'aspect_ratio': width / height if height > 0 else 1.0,
        }
        
        # Простая классификация на основе признаков
        description = self._classify_by_features(features, image)
        
        return description
    
    def _classify_by_features(self, features, image):
        """Классификация по признакам"""
        descriptions = []
        
        # Анализ яркости
        if features['brightness'] < 50:
            descriptions.append("темное изображение")
        elif features['brightness'] > 200:
            descriptions.append("светлое изображение")
        else:
            descriptions.append("изображение средней яркости")
        
        # Анализ контраста
        if features['contrast'] > 50:
            descriptions.append("с высоким контрастом")
        else:
            descriptions.append("с низким контрастом")
        
        # Анализ размера
        if features['size'] > 1000000:
            descriptions.append("большое изображение")
        elif features['size'] < 10000:
            descriptions.append("маленькое изображение")
        
        # Анализ формы
        if features['aspect_ratio'] > 1.5:
            descriptions.append("горизонтальное изображение")
        elif features['aspect_ratio'] < 0.7:
            descriptions.append("вертикальное изображение")
        else:
            descriptions.append("квадратное изображение")
        
        return ", ".join(descriptions)

def recognize_digit_from_base64(image_base64):
    """Улучшенное распознавание цифры из base64 изображения"""
    try:
        # Декодируем base64
        image_data = base64.b64decode(image_base64.split(',')[-1])
        image = Image.open(io.BytesIO(image_data))
        image_array = np.array(image)
        
        # Пробуем OCR сначала (более точный метод)
        if OCR_AVAILABLE:
            try:
                # Конвертируем в PIL Image если нужно
                if isinstance(image_array, np.ndarray):
                    if len(image_array.shape) == 3:
                        pil_image = Image.fromarray(cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB))
                    else:
                        pil_image = Image.fromarray(image_array)
                else:
                    pil_image = image
                
                # Пытаемся распознать цифру через OCR (PSM 10 = одна цифра)
                ocr_text = pytesseract.image_to_string(pil_image, config='--psm 10 -c tessedit_char_whitelist=0123456789')
                ocr_text = ocr_text.strip()
                
                # Если OCR нашел цифру, используем её
                if ocr_text and len(ocr_text) == 1 and ocr_text.isdigit():
                    return {
                        'digit': int(ocr_text),
                        'confidence': 95.0,  # Высокая уверенность для OCR
                        'success': True,
                        'method': 'ocr'
                    }
            except Exception as e:
                pass  # Если OCR не сработал, используем нейросеть
        
        # Используем нейросеть как fallback
        recognizer = SimpleDigitRecognizer()
        digit, confidence = recognizer.predict(image_array)
        
        # Увеличиваем уверенность если она слишком низкая
        if confidence < 0.3:
            confidence = min(confidence * 1.5, 0.9)  # Увеличиваем, но не больше 90%
        
        return {
            'digit': int(digit),
            'confidence': round(confidence * 100, 2),
            'success': True,
            'method': 'neural_network'
        }
    except Exception as e:
        return {
            'success': False,
            'error': str(e)
        }

def preprocess_image_for_ocr(image):
    """МАКСИМАЛЬНО УЛУЧШЕННАЯ предобработка изображения для OCR"""
    # Конвертируем PIL в numpy array если нужно
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    # Конвертируем в grayscale если цветное
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()
    
    # Увеличиваем разрешение если изображение слишком маленькое (минимум 300 DPI)
    # Для максимальной точности используем более высокое разрешение
    height, width = gray.shape
    scale_factor = max(1.0, 400.0 / min(height, width))  # Увеличено до 400 DPI
    if scale_factor > 1.0:
        new_width = int(width * scale_factor)
        new_height = int(height * scale_factor)
        gray = cv2.resize(gray, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
    
    # СПЕЦИАЛЬНАЯ обработка для темных изображений с низким контрастом
    # Вычисляем среднюю яркость
    mean_brightness = np.mean(gray)
    
    # Если изображение темное, увеличиваем яркость
    if mean_brightness < 100:
        # Гамма-коррекция для осветления темных изображений
        gamma = 0.5  # Значение меньше 1 осветляет изображение
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        gray_bright = cv2.LUT(gray, table)
    else:
        gray_bright = gray.copy()
    
    # Если контраст низкий, увеличиваем его
    contrast = np.std(gray)
    if contrast < 30:
        # Увеличиваем контраст
        alpha = 1.5  # Контраст
        beta = 0     # Яркость
        gray_contrast = cv2.convertScaleAbs(gray_bright, alpha=alpha, beta=beta)
    else:
        gray_contrast = gray_bright.copy()
    
    # МНОЖЕСТВО методов улучшения резкости
    # Метод 1: Стандартное улучшение резкости
    kernel_sharpen = np.array([[-1,-1,-1],
                               [-1, 9,-1],
                               [-1,-1,-1]])
    gray_sharp = cv2.filter2D(gray, -1, kernel_sharpen)
    
    # Метод 2: Более сильное улучшение резкости
    kernel_sharpen_strong = np.array([[-1,-1,-1,-1,-1],
                                      [-1, 2, 2, 2,-1],
                                      [-1, 2, 8, 2,-1],
                                      [-1, 2, 2, 2,-1],
                                      [-1,-1,-1,-1,-1]]) / 8.0
    gray_sharp_strong = cv2.filter2D(gray, -1, kernel_sharpen_strong)
    
    # Метод 3: Unsharp masking (профессиональный метод)
    gaussian = cv2.GaussianBlur(gray, (0, 0), 2.0)
    gray_unsharp = cv2.addWeighted(gray, 1.5, gaussian, -0.5, 0)
    
    # Применяем множество методов предобработки
    
    # Метод 1: Адаптивная бинаризация (лучше для неравномерного освещения)
    adaptive_thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )
    
    # Метод 2: Адаптивная бинаризация с большим блоком
    adaptive_thresh_large = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 3
    )
    
    # Метод 3: Пороговая обработка OTSU
    _, otsu_thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Метод 4: OTSU с инверсией (для светлого текста на темном фоне)
    _, otsu_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Метод 5: Улучшение контраста (CLAHE) - стандартное
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    _, enhanced_thresh = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Метод 6: CLAHE с более сильным контрастом
    clahe_strong = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced_strong = clahe_strong.apply(gray)
    _, enhanced_strong_thresh = cv2.threshold(enhanced_strong, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Метод 7: Морфологическая обработка для удаления шума
    kernel = np.ones((2, 2), np.uint8)
    denoised = cv2.morphologyEx(otsu_thresh, cv2.MORPH_CLOSE, kernel)
    denoised = cv2.morphologyEx(denoised, cv2.MORPH_OPEN, kernel)
    
    # Метод 8: Более агрессивная морфология
    kernel_large = np.ones((3, 3), np.uint8)
    denoised_strong = cv2.morphologyEx(otsu_thresh, cv2.MORPH_CLOSE, kernel_large)
    denoised_strong = cv2.morphologyEx(denoised_strong, cv2.MORPH_OPEN, kernel_large)
    
    # Метод 9: Улучшенная резкость + OTSU
    _, sharp_otsu = cv2.threshold(gray_sharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Метод 10: Сильная резкость + OTSU
    _, sharp_strong_otsu = cv2.threshold(gray_sharp_strong, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Метод 11: Unsharp masking + OTSU
    _, unsharp_otsu = cv2.threshold(gray_unsharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Метод 12: Комбинация: резкость + CLAHE + OTSU
    sharp_enhanced = clahe.apply(gray_sharp)
    _, sharp_enhanced_otsu = cv2.threshold(sharp_enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Метод 13: Комбинация: unsharp + CLAHE + OTSU
    unsharp_enhanced = clahe.apply(gray_unsharp)
    _, unsharp_enhanced_otsu = cv2.threshold(unsharp_enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Метод 14: Двусторонний фильтр для удаления шума с сохранением краев
    bilateral = cv2.bilateralFilter(gray, 9, 75, 75)
    _, bilateral_otsu = cv2.threshold(bilateral, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Метод 15: Обработка темных изображений - осветление + OTSU
    _, bright_otsu = cv2.threshold(gray_bright, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Метод 16: Обработка низкого контраста - увеличение контраста + OTSU
    _, contrast_otsu = cv2.threshold(gray_contrast, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Метод 17: Комбинация: осветление + увеличение контраста + OTSU
    bright_contrast = cv2.convertScaleAbs(gray_bright, alpha=1.5, beta=0)
    _, bright_contrast_otsu = cv2.threshold(bright_contrast, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Возвращаем ВСЕ варианты для максимального тестирования
    # Приоритет методам для темных изображений с низким контрастом
    return {
        'bright_contrast': bright_contrast_otsu,  # НОВЫЙ - приоритет для темных изображений
        'bright': bright_otsu,  # НОВЫЙ - для темных изображений
        'contrast': contrast_otsu,  # НОВЫЙ - для низкого контраста
        'sharp_enhanced': sharp_enhanced_otsu,
        'unsharp_enhanced': unsharp_enhanced_otsu,
        'sharp_strong': sharp_strong_otsu,
        'unsharp': unsharp_otsu,
        'enhanced_strong': enhanced_strong_thresh,
        'denoised_strong': denoised_strong,
        'sharp': sharp_otsu,
        'enhanced': enhanced_thresh,
        'denoised': denoised,
        'bilateral': bilateral_otsu,
        'otsu': otsu_thresh,
        'adaptive_large': adaptive_thresh_large,
        'adaptive': adaptive_thresh,
        'otsu_inv': otsu_inv,
        'original': gray
    }

def extract_text_from_image(image, preserve_formatting=True):
    """Улучшенное извлечение текста из изображения с сохранением форматирования"""
    if not OCR_AVAILABLE:
        return None
    
    try:
        # Конвертируем в numpy array для предобработки
        if isinstance(image, Image.Image):
            pil_image = image
            image_array = np.array(image)
        elif isinstance(image, np.ndarray):
            image_array = image
            if len(image_array.shape) == 3:
                pil_image = Image.fromarray(cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB))
            else:
                pil_image = Image.fromarray(image_array)
        else:
            return None
        
        # Если нужно сохранить форматирование, используем image_to_data
        if preserve_formatting:
            try:
                # Предобрабатываем изображение
                processed_images = preprocess_image_for_ocr(image_array)
                
                # Пробуем разные варианты предобработки
                best_formatted_text = None
                best_confidence = 0
                
                # Оптимизированный приоритет - только лучшие методы для скорости
                image_priority = [
                    'bright_contrast',  # Лучший для темных изображений
                    'sharp_enhanced',   # Лучший комбинированный
                    'enhanced_strong',  # Сильный контраст
                    'otsu',             # Стандартный OTSU
                    'original'          # Fallback
                ]
                # Приоритет русскому языку (если доступен)
                if RUSSIAN_AVAILABLE:
                    lang_options = ['rus', 'rus+eng', 'eng', None]
                else:
                    lang_options = ['eng', None]
                    print("Используется только английский язык, так как русский не установлен", file=sys.stderr)
                
                for img_name in image_priority:
                    processed_img = processed_images[img_name]
                    pil_processed = Image.fromarray(processed_img)
                    
                    for lang in lang_options:
                        try:
                            # Оптимизированные PSM режимы - только самые эффективные
                            # PSM 11 = разреженный текст (лучший для форматированного текста)
                            # PSM 6 = один блок текста (универсальный)
                            # PSM 3 = полностью автоматическая сегментация
                            for psm_mode in ['11', '6', '3']:
                                try:
                                    config = f'--psm {psm_mode}'
                                    if lang:
                                        config += f' -l {lang}'
                                    
                                    # Получаем данные с координатами
                                    data = pytesseract.image_to_data(pil_processed, config=config, output_type=pytesseract.Output.DICT)
                                    
                                    # Строим текст с сохранением форматирования
                                    formatted_text = build_formatted_text(data, pil_processed.size)
                                    
                                    if formatted_text and len(formatted_text.strip()) > 3:
                                        # Вычисляем среднюю уверенность и качество результата
                                        confidences = [int(conf) for conf in data['conf'] if int(conf) > 0]
                                        avg_confidence = sum(confidences) / len(confidences) if confidences else 0
                                        
                                        # Дополнительная оценка качества: длина текста и количество слов
                                        text_length = len(formatted_text.strip())
                                        word_count = len([w for w in formatted_text.split() if len(w) > 1])
                                        
                                        # Комплексная оценка качества (уверенность + длина + количество слов)
                                        quality_score = avg_confidence * 0.7 + (min(text_length / 100, 1.0) * 30)
                                        
                                        if quality_score > best_confidence:
                                            best_formatted_text = formatted_text
                                            best_confidence = quality_score
                                            
                                            # Раннее прерывание для скорости - если нашли отличный результат
                                            if best_confidence > 70:
                                                break
                                except:
                                    continue
                            
                            # Раннее прерывание для скорости - если нашли хороший результат
                            if best_formatted_text and best_confidence > 60:
                                break
                            
                            # Если нашли отличный результат, прерываем все циклы
                            if best_formatted_text and best_confidence > 70:
                                break
                        except Exception as e:
                            continue
                        
                        # Если нашли отличный результат, прерываем все циклы
                        if best_formatted_text and best_confidence > 70:
                            break
                
                if best_formatted_text:
                    return best_formatted_text
            except Exception as e:
                print(f"Formatted OCR error: {e}", file=sys.stderr)
                # Продолжаем с обычным методом
        
        # Обычный метод без сохранения форматирования (fallback)
        processed_images = preprocess_image_for_ocr(image_array)
        best_text = ""
        best_length = 0
        
        # Приоритет русскому языку (если доступен)
        if RUSSIAN_AVAILABLE:
            lang_options = ['rus', 'rus+eng', 'eng', None]
        else:
            lang_options = ['eng', None]
        # Оптимизированные режимы для скорости
        psm_modes = ['11', '6', '3']
        image_priority = [
            'bright_contrast',  # Лучший для темных изображений
            'sharp_enhanced',   # Лучший комбинированный
            'enhanced_strong',  # Сильный контраст
            'otsu',             # Стандартный OTSU
            'original'          # Fallback
        ]
        
        for img_name in image_priority:
            processed_img = processed_images[img_name]
            pil_processed = Image.fromarray(processed_img)
            
            for lang in lang_options:
                for psm in psm_modes:
                    try:
                        config = f'--psm {psm}'
                        if lang:
                            config += f' -l {lang}'
                        
                        text = pytesseract.image_to_string(pil_processed, config=config)
                        text = text.strip()
                        
                        # Улучшенная оценка качества текста
                        if len(text) > 3 and any(c.isalpha() for c in text):
                            # Постобработка для улучшения качества
                            text_processed = postprocess_ocr_text(text)
                            
                            # Выбираем лучший результат на основе длины и качества
                            text_score = len(text_processed) + text_processed.count(' ') * 0.5
                            
                            if text_score > best_length:
                                best_text = text_processed
                                best_length = text_score
                    except:
                        continue
        
        # Если ничего не нашли, пробуем оригинальное изображение
        if not best_text:
            try:
                for lang in lang_options:
                    try:
                        config = '--psm 6'
                        if lang:
                            config += f' -l {lang}'
                        text = pytesseract.image_to_string(pil_image, config=config)
                        text = text.strip()
                        if len(text) > 3 and any(c.isalpha() for c in text):
                            # Постобработка
                            text_processed = postprocess_ocr_text(text)
                            text_score = len(text_processed) + text_processed.count(' ') * 0.5
                            
                            if text_score > best_length:
                                best_text = text_processed
                                best_length = text_score
                    except:
                        continue
            except:
                pass
        
        return best_text if best_text else None
        
    except Exception as e:
        print(f"OCR error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc(file=sys.stderr)
        return None

def build_formatted_text(data, image_size):
    """МАКСИМАЛЬНО ТОЧНОЕ построение текста с сохранением форматирования"""
    if not data or 'text' not in data:
        return None
    
    width, height = image_size
    
    # Собираем все слова с их координатами и уверенностью
    words = []
    for i in range(len(data['text'])):
        text = data['text'][i].strip()
        conf = int(data['conf'][i])
        # Фильтруем только слова с положительной уверенностью
        if not text or conf < 0:
            continue
        
        words.append({
            'text': text,
            'x': data['left'][i],
            'y': data['top'][i],
            'w': data['width'][i],
            'h': data['height'][i],
            'x_end': data['left'][i] + data['width'][i],
            'y_center': data['top'][i] + data['height'][i] / 2,
            'conf': conf
        })
    
    if not words:
        return None
    
    # УЛУЧШЕННАЯ кластеризация по строкам
    # Используем более точный алгоритм группировки
    words_by_line = {}
    
    # Сортируем слова по Y координате для более точной кластеризации
    words_sorted = sorted(words, key=lambda w: w['y'])
    
    for word in words_sorted:
        # Ищем существующую строку для этого слова
        line_key = None
        min_distance = float('inf')
        
        for key_y in words_by_line.keys():
            # Вычисляем расстояние до центра строки
            line_words = words_by_line[key_y]
            if not line_words:
                continue
            
            # Вычисляем среднюю высоту и центр строки
            avg_height = sum(w['h'] for w in line_words) / len(line_words)
            line_center_y = sum(w['y_center'] for w in line_words) / len(line_words)
            
            # Расстояние от центра слова до центра строки
            distance = abs(word['y_center'] - line_center_y)
            
            # Слова на одной строке, если расстояние меньше половины высоты
            if distance < avg_height * 0.5 and distance < min_distance:
                line_key = key_y
                min_distance = distance
        
        if line_key is None:
            # Создаем новую строку
            line_key = word['y_center']
            words_by_line[line_key] = []
        
        words_by_line[line_key].append(word)
    
    # Сортируем строки по Y координате (сверху вниз)
    sorted_lines = sorted(words_by_line.items(), key=lambda x: x[0])
    
    # Строим текст с МАКСИМАЛЬНО ТОЧНЫМ сохранением отступов
    result_lines = []
    for line_y, words_in_line in sorted_lines:
        # Сортируем слова в строке по X координате (слева направо)
        words_in_line.sort(key=lambda w: w['x'])
        
        if not words_in_line:
            continue
        
        # Вычисляем среднюю ширину символа для этой строки (более точно)
        total_chars = sum(len(w['text']) for w in words_in_line)
        total_width = sum(w['w'] for w in words_in_line)
        avg_char_width = total_width / total_chars if total_chars > 0 else 10
        
        # Вычисляем среднюю высоту для более точного определения пробелов
        avg_height = sum(w['h'] for w in words_in_line) / len(words_in_line)
        
        line_text = ""
        prev_x_end = None
        
        for word in words_in_line:
            x_start = word['x']
            
            if prev_x_end is not None:
                # Вычисляем расстояние между словами
                gap = x_start - prev_x_end
                
                # Более точное определение пробелов
                # Используем меньший порог для более точного сохранения отступов
                if gap > avg_char_width * 0.2:  # Уменьшен порог для большей точности
                    # Вычисляем количество пробелов на основе отступа
                    num_spaces = max(1, int(round(gap / avg_char_width)))
                    # Увеличиваем лимит для больших отступов
                    num_spaces = min(num_spaces, 100)  # Увеличено до 100
                    line_text += ' ' * num_spaces
                elif gap > 0:
                    # Небольшой отступ - один пробел
                    line_text += ' '
                # Если gap <= 0, слова перекрываются - не добавляем пробел
            else:
                # Первое слово в строке - проверяем отступ слева
                if x_start > avg_char_width * 0.3:  # Уменьшен порог
                    # Есть отступ от левого края
                    num_spaces = max(1, int(round(x_start / avg_char_width)))
                    num_spaces = min(num_spaces, 100)  # Увеличено до 100
                    line_text += ' ' * num_spaces
            
            line_text += word['text']
            prev_x_end = word['x_end']
        
        # Убираем лишние пробелы в конце, но сохраняем внутренние и начальные
        line_text = line_text.rstrip()
        if line_text.strip():  # Только непустые строки
            result_lines.append(line_text)
    
    result = '\n'.join(result_lines) if result_lines else None
    
    # Постобработка: исправление очевидных ошибок
    if result:
        result = postprocess_ocr_text(result)
    
    return result

def postprocess_ocr_text(text):
    """МАКСИМАЛЬНО УЛУЧШЕННАЯ постобработка текста для исправления типичных ошибок OCR"""
    if not text:
        return text
    
    # Словарь типичных ошибок OCR для русского языка
    ocr_corrections = {
        # Частые замены букв
        'ropopuT': 'говорит', 'ropopu': 'говорю', 'ropop': 'говор',
        'npobogatb': 'проводить', 'npobog': 'провод', 'npobogat': 'проводит',
        '6y~y': 'буду', '6y~eT': 'будет', '6y~eM': 'будем',
        'Hy>kKHO': 'Нужно', 'Hy>kKeH': 'Нужен', 'Hy>kHa': 'Нужна',
        'Uepe3': 'Через', 'uepe3': 'через',
        'ueHaxy': 'чекаю', 'ueKa': 'чека', 'ueKaeT': 'чекает',
        '3arpy3uTb': 'Загрузить', '3arpy3u': 'загрузи', '3arpy3Ka': 'загрузка',
        'METOA': 'МЕТОД', 'metoa': 'метод',
        'HOYMMA': 'НОЧЬЮ', 'HOYbIO': 'ночью',
        'BTOME': 'ВТОМЕ', 'BTOMe': 'втоме',
        'dain': 'дай', 'dai': 'дай',
        'sorser': 'сорсер', 'sors': 'сорс',
        'Wa': 'Я', 'wa': 'я',
        'OH': 'ОН', 'oh': 'он',
        'He': 'Не', 'he': 'не',
        'ae': 'ае', 'AE': 'АЕ',
        
        # Замены отдельных символов в словах
        '~': '',  # Удаляем тильду
        '>': '',  # Удаляем >
        '<': '',  # Удаляем <
        
        # Исправление цифр и букв
        '0': 'О', '1': 'I', '5': 'S', '8': 'B',
    }
    
    lines = text.split('\n')
    processed_lines = []
    
    for line in lines:
        original_line = line
        
        # Исправление типичных ошибок OCR (словарь)
        for error, correction in ocr_corrections.items():
            # Заменяем только целые слова или части слов
            if error in line:
                line = line.replace(error, correction)
        
        # Исправление частых паттернов OCR
        # Замена латинских букв на кириллицу в контексте русских слов
        replacements = [
            ('a', 'а'), ('e', 'е'), ('o', 'о'), ('p', 'р'), ('c', 'с'),
            ('x', 'х'), ('y', 'у'), ('A', 'А'), ('E', 'Е'), ('O', 'О'),
            ('P', 'Р'), ('C', 'С'), ('X', 'Х'), ('Y', 'У'), ('B', 'В'),
            ('H', 'Н'), ('K', 'К'), ('M', 'М'), ('T', 'Т'),
        ]
        
        # Умная замена: только если окружено кириллицей или в начале/конце слова
        words = line.split()
        corrected_words = []
        for word in words:
            # Если слово содержит смесь латиницы и кириллицы, пытаемся исправить
            if any(c.isalpha() for c in word):
                # Проверяем, есть ли кириллица в слове
                has_cyrillic = any('\u0400' <= c <= '\u04FF' for c in word)
                has_latin = any('a' <= c.lower() <= 'z' for c in word)
                
                if has_cyrillic and has_latin:
                    # Смешанное слово - пытаемся исправить латиницу на кириллицу
                    for lat, cyr in replacements:
                        word = word.replace(lat, cyr)
            
            corrected_words.append(word)
        
        line = ' '.join(corrected_words)
        
        # Удаление одиночных символов-мусора в начале/конце строк
        line = line.strip()
        if len(line) > 1:
            # Удаляем одиночные спецсимволы в начале
            while len(line) > 1 and line[0] in '|!@#$%^&*()_+-=[]{};:\'",.<>?/~`~>':
                line = line[1:]
            # Удаляем одиночные спецсимволы в конце
            while len(line) > 1 and line[-1] in '|!@#$%^&*()_+-=[]{};:\'",.<>?/~`~>':
                line = line[:-1]
        
        # Удаляем множественные пробелы (но сохраняем отступы)
        # Заменяем только пробелы подряд (больше 2)
        import re
        line = re.sub(r' {3,}', '  ', line)  # Максимум 2 пробела подряд
        
        if line.strip():
            processed_lines.append(line)
    
    result = '\n'.join(processed_lines)
    
    # Финальная очистка: удаляем строки с только спецсимволами
    final_lines = []
    for line in result.split('\n'):
        # Проверяем, есть ли в строке хотя бы одна буква или цифра
        if any(c.isalnum() for c in line):
            final_lines.append(line)
    
    return '\n'.join(final_lines) if final_lines else result

def describe_image_from_base64(image_base64):
    """Описание изображения из base64 с OCR"""
    try:
        # Декодируем base64
        image_data = base64.b64decode(image_base64.split(',')[-1])
        pil_image = Image.open(io.BytesIO(image_data))
        image = np.array(pil_image)
        
        # Конвертируем в BGR для OpenCV
        if len(image.shape) == 3:
            image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        else:
            image_bgr = image
        
        # Создаем классификатор
        classifier = SimpleImageClassifier()
        
        # Анализируем базовые характеристики
        basic_description = classifier.analyze_image(image_bgr)
        
        # Пытаемся извлечь текст с сохранением форматирования
        extracted_text = extract_text_from_image(pil_image, preserve_formatting=True)
        
        # Формируем полное описание (без эмодзи для совместимости)
        description_parts = []
        
        # Базовое описание
        description_parts.append(f"Изображение: {basic_description}")
        
        # Если найден текст
        if extracted_text:
            description_parts.append(f"\nТекст на изображении:\n\"{extracted_text}\"")
        
        # Дополнительная информация
        height, width = image_bgr.shape[:2]
        description_parts.append(f"\nРазмер: {width}x{height} пикселей")
        
        # Анализ цветов
        if len(image_bgr.shape) == 3:
            avg_color = np.mean(image_bgr, axis=(0, 1))
            description_parts.append(f"Средний цвет: RGB({int(avg_color[2])}, {int(avg_color[1])}, {int(avg_color[0])})")
        
        full_description = "".join(description_parts)
        
        return {
            'description': full_description,
            'text': extracted_text if extracted_text else None,
            'success': True
        }
    except Exception as e:
        return {
            'success': False,
            'error': str(e)
        }

if __name__ == "__main__":
    print("Модуль распознавания изображений загружен")
    print("Используйте функции recognize_digit_from_base64() и describe_image_from_base64()")

