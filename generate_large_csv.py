# llm-assistant-project/generate_large_csv.py

import pandas as pd
import random
from faker import Faker
import os

# Инициализация Faker для генерации случайных данных
fake = Faker('ru_RU')  # Используем русскую локаль для более релевантных названий

# Количество строк, которые нужно сгенерировать
num_rows = 200
data = []

# Списки возможных значений для полей
periods = [f"p{i}" for i in range(1, 11)]  # p1, p2, ..., p10
product_types = ["Арматура", "Профиль стальной", "Лист оцинкованный", "Балка двутавровая", "Труба профильная",
                 "Уголок стальной"]
product_sizes = ["10мм", "12мм", "14мм", "16мм", "20мм", "50x50", "100x100", "200x100", "300x150"]
regions = ["ПФО", "ЦФО", "УФО", "ЮФО", "СЗФО", "ДВФО"]
cities = {
    "ПФО": ["Уфа", "Казань", "Самара", "Нижний Новгород", "Пермь"],
    "ЦФО": ["Москва", "Воронеж", "Ярославль", "Тверь", "Белгород"],
    "УФО": ["Екатеринбург", "Челябинск", "Тюмень", "Курган", "Сургут"],
    "ЮФО": ["Краснодар", "Ростов-на-Дону", "Волгоград", "Сочи", "Астрахань"],
    "СЗФО": ["Санкт-Петербург", "Калининград", "Мурманск", "Архангельск", "Череповец"],
    "ДВФО": ["Владивосток", "Хабаровск", "Якутск", "Благовещенск", "Улан-Удэ"]
}

for i in range(1, num_rows + 1):
    period = random.choice(periods)

    # Генерация данных для "Покупатель спроса"
    customer_id = f"c{random.randint(1000, 9999)}"
    region = random.choice(regions)
    city = random.choice(cities[region])
    customer_name = f"{customer_id} Склад ТД [{region}:{city}]"

    # Генерация данных для "Продукт спроса"
    product_id = f"i{random.randint(1000000, 9999999)}"
    product_type = random.choice(product_types)
    product_size = random.choice(product_sizes)
    product_description = f"{product_id} {product_type} {product_size} {fake.word()}"  # Добавляем случайное слово для разнообразия

    # Генерация числовых значений
    min_order = random.randint(5, 50) * 10  # От 50 до 500
    max_order = random.randint(min_order // 10, min_order // 10 + 100) * 100  # От min_order до min_order + 10000

    # Фактически удовлетворённый объём должен быть <= Максимальный заказ
    satisfied_volume = random.randint(int(min_order * 0.8), max_order)

    # Процент удовлетворения спроса
    satisfaction_percent = round((satisfied_volume / max_order) * 100, 0) if max_order > 0 else 0

    price_per_unit = round(random.uniform(100, 1500), 2)  # Цена за единицу
    total_revenue = round(satisfied_volume * price_per_unit, 2)  # Общая выручка

    # Штрафы (чаще 0)
    penalty = random.choice([0, 0, 0, 0, random.randint(100, 10000)])

    data.append({
        "ID": i,  # Явный ID для каждой строки
        "Период планирования": period,
        "Покупатель спроса": customer_name,
        "Продукт спроса": product_description,
        "Минимальный заказ": min_order,
        "Максимальный заказ": max_order,
        "Фактически удовлетворённый объём": satisfied_volume,
        "Процент удовлетворения спроса": satisfaction_percent,
        "Выручка за единицу": price_per_unit,
        "Общая выручка по заказу": total_revenue,
        "Штрафы": penalty
    })

df = pd.DataFrame(data)

# Создаем директорию data, если ее нет
output_dir = "data"
os.makedirs(output_dir, exist_ok=True)

# Сохраняем DataFrame в CSV файл
output_path = os.path.join(output_dir, "uploaded_data.csv")
df.to_csv(output_path, index=False, encoding='utf-8')
print(f"Создан файл {output_path} с {num_rows} строками.")