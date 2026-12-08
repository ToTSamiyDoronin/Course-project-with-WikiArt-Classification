from datasets import load_dataset

print("Загрузка датасета...")
dataset = load_dataset("huggan/wikiart", split="train")

# Берем картинку под номером 0 (можно поменять на любое число)
item = dataset[1]
image = item['image']
style_id = item['style']

# Сохраняем картинку
image.save("test1.jpg")
print("Успех! Картинка сохранена как test.jpg")

# Выводим правильный ответ для проверки
style_name = dataset.features['style'].names[style_id]
print(f"Истинный стиль: {style_name}")