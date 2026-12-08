import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
import warnings

from model import GoogLeNet

warnings.filterwarnings("ignore")

# ---------------------------------------------------------
# 1. Настройки и пути
# ---------------------------------------------------------
WEIGHTS_PATH = 'weights/googlenet_best.pth'
TEST_CSV = 'data/test.csv'  # Убедитесь, что файл лежит в папке data

# Список классов (должен совпадать с тем, что был при обучении)
SELECTED_CLASSES = [12, 21, 23, 9, 20, 24, 3, 4, 0, 17, 15, 7, 22, 5, 19]
NUM_CLASSES = len(SELECTED_CLASSES)
class_to_idx = {orig_id: new_idx for new_idx, orig_id in enumerate(SELECTED_CLASSES)}

# Разрешение, с которым обучали
RESOLUTION = 112

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Используемое устройство: {device}")

# ---------------------------------------------------------
# 2. Загрузка данных
# ---------------------------------------------------------
print("Загрузка метаданных датасета WikiArt...")
from datasets import load_dataset
# Загружаем только метаданные (быстро, если есть в кэше)
dataset = load_dataset("huggan/wikiart", split="train")

val_transforms = transforms.Compose([
    transforms.Resize(RESOLUTION + 16),
    transforms.CenterCrop(RESOLUTION),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class WikiArtDataset(Dataset):
    def __init__(self, df, hf_dataset, class_to_idx, transform=None):
        self.df = df.reset_index(drop=True)
        self.hf_dataset = hf_dataset
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        orig_idx = row['index']
        orig_style = row['style']
        
        try:
            image = self.hf_dataset[orig_idx]['image']
            if image.mode != 'RGB':
                image = image.convert('RGB')
            if self.transform:
                image = self.transform(image)
        except Exception:
            # Если картинка битая, возвращаем черный квадрат
            image = torch.zeros((3, RESOLUTION, RESOLUTION))
            
        label = self.class_to_idx[orig_style]
        return image, torch.tensor(label, dtype=torch.long)

print("Чтение тестового CSV...")
test_df = pd.read_csv(TEST_CSV)

# Фильтруем тест, чтобы остались только наши классы
test_df_f = test_df[test_df['style'].isin(SELECTED_CLASSES)].copy()

test_dataset = WikiArtDataset(test_df_f, dataset, class_to_idx, transform=val_transforms)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0) # num_workers=0 для Windows

print(f"Размер тестовой выборки: {len(test_dataset)} картинок.")

# ---------------------------------------------------------
# 3. Загрузка модели
# ---------------------------------------------------------
if not os.path.exists(WEIGHTS_PATH):
    raise FileNotFoundError(f"Файл с весами не найден по пути: {WEIGHTS_PATH}. Убедитесь, что он лежит в папке weights/")

# Создаем модель БЕЗ aux_logits (так как для инференса они не нужны)
model = GoogLeNet(num_classes=NUM_CLASSES, aux_logits=False).to(device)

state_dict = torch.load(WEIGHTS_PATH, map_location=device)
# Отфильтровываем веса вспомогательных классификаторов, если они есть в файле
state_dict = {k: v for k, v in state_dict.items() if not k.startswith('aux')}
model.load_state_dict(state_dict, strict=False)
model.eval()
print("Модель успешно загружена.")

# ---------------------------------------------------------
# 4. Оценка на тесте
# ---------------------------------------------------------
all_preds = []
all_labels = []

print("Запуск оценки на тестовой выборке...")
with torch.no_grad():
    for i, (images, labels) in enumerate(test_loader):
        images, labels = images.to(device), labels.to(device)
        
        outputs = model(images)
        preds = torch.argmax(outputs, dim=1)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        if (i+1) % 20 == 0:
            print(f"Обработано батчей: {i+1}/{len(test_loader)}")

# ---------------------------------------------------------
# 5. Расчет метрик
# ---------------------------------------------------------
test_acc = accuracy_score(all_labels, all_preds)
test_f1 = f1_score(all_labels, all_preds, average='macro')

print(f"\n--- ИТОГОВЫЕ МЕТРИКИ НА ТЕСТЕ ---")
print(f"Accuracy: {test_acc:.4f}")
print(f"Macro F1: {test_f1:.4f}")

# Получаем названия классов для отчета
style_feature = dataset.features["style"]
class_names = [style_feature.names[orig_idx] for orig_idx in SELECTED_CLASSES]

print("\n--- ОТЧЕТ ПО КЛАССАМ ---")
print(classification_report(all_labels, all_preds, target_names=class_names))

# ---------------------------------------------------------
# 6. Построение и сохранение матрицы ошибок
# ---------------------------------------------------------
os.makedirs('report', exist_ok=True) # Создаем папку report, если ее нет

cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix (Test Set)')
plt.ylabel('True Class')
plt.xlabel('Predicted Class')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()

# Сохраняем в папку report
plt.savefig('report/confusion_matrix.png')
print("\nМатрица ошибок сохранена в файл 'report/confusion_matrix.png'")
plt.show()