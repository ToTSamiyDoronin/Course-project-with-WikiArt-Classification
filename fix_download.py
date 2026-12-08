from clearml import Model
import shutil

# ВСТАВЬТЕ СЮДА ВАШИ КЛЮЧИ ИЗ CLEARML
ACCESS_KEY = "VHJ0WB3AOJ34OAT1Y7TV3OT8XFN5TR"
SECRET_KEY = "5zeIIeVV5IZ8KKYQWCv9EqjRmw7mbAN45Fse_BGehuBzSQdGqqvyQNL6-58PZ3fnqO4"

# ID модели со скриншота
MODEL_ID = "8529df7d6dcc4cc8bc8802debc64562d" # ВСТАВЬТЕ ПОЛНЫЙ ID СО СТРАНИЦЫ

# Настраиваем доступ
from clearml import Task
Task.set_credentials(
    api_host='https://api.clear.ml', 
    web_host='https://app.clear.ml',
    files_host='https://files.clear.ml',
    key=ACCESS_KEY, 
    secret=SECRET_KEY
)

print("Подключение к ClearML...")
model = Model(model_id=MODEL_ID)
local_path = model.get_weights()
print(f"Успех! Файл скачан во временную папку: {local_path}")

# Копируем в нашу папку
shutil.copy(local_path, "weights/googlenet_best.pth")
print("Файл скопирован в папку weights/googlenet_best.pth")