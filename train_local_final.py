import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.metrics import f1_score, accuracy_score
from tqdm import tqdm
import pandas as pd
import os
import warnings
from clearml import Task
from model import GoogLeNet

warnings.filterwarnings("ignore")

# ---------------------------------------------------------
# 1. ClearML
# ---------------------------------------------------------
Task.set_credentials(
    api_host='https://api.clear.ml', 
    web_host='https://app.clear.ml',
    files_host='https://files.clear.ml',
    key='VHJ0WB3AOJ34OAT1Y7TV3OT8XFN5TR',
    secret='5zeIIeVV5IZ8KKYQWCv9EqjRmw7mbAN45Fse_BGehuBzSQdGqqvyQNL6-58PZ3fnqO4'    # <-- Вставьте свой секрет
)
current_task = Task.current_task()
if current_task is not None:
    current_task.close()

task = Task.init(project_name='WikiArt_GoogLeNet', task_name='inception_v1_gtx1650_final')
logger = task.get_logger()

# ---------------------------------------------------------
# 2. Настройки (Оптимальные для GTX 1650)
# ---------------------------------------------------------
BATCH_SIZE = 16          
EPOCHS = 12              
LEARNING_RATE = 3e-4     
TRAIN_SAMPLE_SIZE = 15000 
RESOLUTION = 112         

WEIGHTS_PATH = 'weights/googlenet_gtx1650_final.pth' 
TRAIN_CSV = 'data/train.csv'
VAL_CSV = 'data/val.csv'

SELECTED_CLASSES = [12, 21, 23, 9, 20, 24, 3, 4, 0, 17, 15, 7, 22, 5, 19]
NUM_CLASSES = len(SELECTED_CLASSES)
class_to_idx = {orig_id: new_idx for new_idx, orig_id in enumerate(SELECTED_CLASSES)}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Обучение на: {device}")

# ---------------------------------------------------------
# 3. Загрузка данных
# ---------------------------------------------------------
print("Загрузка датасета...")
from datasets import load_dataset
dataset = load_dataset("huggan/wikiart", split="train")

train_transforms = transforms.Compose([
    transforms.Resize(RESOLUTION + 16),
    transforms.RandomResizedCrop(RESOLUTION),
    transforms.RandomHorizontalFlip(), # Убрали p=0.5, чтобы не было ошибки в Colab
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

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
            image = torch.zeros((3, RESOLUTION, RESOLUTION))
        label = self.class_to_idx[orig_style]
        return image, torch.tensor(label, dtype=torch.long)

train_df = pd.read_csv(TRAIN_CSV)
val_df = pd.read_csv(VAL_CSV)

train_df_f = train_df[train_df['style'].isin(SELECTED_CLASSES)].copy()
if TRAIN_SAMPLE_SIZE > 0:
    print(f"Берем подвыборку {TRAIN_SAMPLE_SIZE} картинок.")
    train_df_f = train_df_f.sample(n=min(TRAIN_SAMPLE_SIZE, len(train_df_f)), random_state=42).reset_index(drop=True)

val_df_f = val_df[val_df['style'].isin(SELECTED_CLASSES)].copy()

train_dataset = WikiArtDataset(train_df_f, dataset, class_to_idx, transform=train_transforms)
val_dataset = WikiArtDataset(val_df_f, dataset, class_to_idx, transform=val_transforms)

# num_workers=0 для стабильности на Windows
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

# ---------------------------------------------------------
# 4. Модель и оптимизатор
# ---------------------------------------------------------
model = GoogLeNet(num_classes=NUM_CLASSES, aux_logits=True).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

AUX_WEIGHT = 0.3
scaler = torch.amp.GradScaler('cuda') if device.type == 'cuda' else None

# ---------------------------------------------------------
# 5. Цикл обучения
# ---------------------------------------------------------
best_val_f1 = 0.0
patience = 4 
epochs_no_improve = 0
os.makedirs('weights', exist_ok=True)

for epoch in range(EPOCHS):
    print(f"\n--- Эпоха {epoch+1}/{EPOCHS} ---")
    
    model.train()
    train_loss = 0.0
    train_bar = tqdm(train_loader, desc="Train", leave=True, mininterval=2.0)
    
    for images, labels in train_bar:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        
        if scaler:
            with torch.amp.autocast('cuda'):
                main_out, aux1_out, aux2_out = model(images)
                loss = criterion(main_out, labels) + AUX_WEIGHT * criterion(aux1_out, labels) + AUX_WEIGHT * criterion(aux2_out, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            main_out, aux1_out, aux2_out = model(images)
            loss = criterion(main_out, labels) + AUX_WEIGHT * criterion(aux1_out, labels) + AUX_WEIGHT * criterion(aux2_out, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
        train_loss += loss.item() * images.size(0)
        train_bar.set_postfix({'loss': f"{loss.item():.4f}"})
        
    train_loss /= len(train_loader.dataset)
    
    model.eval()
    val_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        val_bar = tqdm(val_loader, desc="Val", leave=True, mininterval=2.0)
        for images, labels in val_bar:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item() * images.size(0)
            
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    val_loss /= len(val_loader.dataset)
    val_acc = accuracy_score(all_labels, all_preds)
    val_f1 = f1_score(all_labels, all_preds, average='macro')
    
    scheduler.step()
    current_lr = optimizer.param_groups[0]['lr']
    
    print(f"Итоги: Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val Macro F1: {val_f1:.4f} | LR: {current_lr:.6f}")
    
    logger.report_scalar(title='Loss', series='Train', value=train_loss, iteration=epoch)
    logger.report_scalar(title='Loss', series='Validation', value=val_loss, iteration=epoch)
    logger.report_scalar(title='Metrics', series='Val_Accuracy', value=val_acc, iteration=epoch)
    logger.report_scalar(title='Metrics', series='Val_Macro_F1', value=val_f1, iteration=epoch)
    
    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        epochs_no_improve = 0
        torch.save(model.state_dict(), WEIGHTS_PATH)
        print(f"--> Сохранена лучшая модель (F1: {best_val_f1:.4f})")
    else:
        epochs_no_improve += 1
        print(f"Нет улучшений ({epochs_no_improve}/{patience})")
        
    if epochs_no_improve >= patience:
        print("Early stopping! Обучение остановлено.")
        break

print(f"\nОбучение завершено! Лучший Val Macro F1: {best_val_f1:.4f}")