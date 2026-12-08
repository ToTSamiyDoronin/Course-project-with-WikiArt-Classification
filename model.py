"""
GoogLeNet / Inception v1 — самостоятельная реализация.

Источник архитектуры:
    Szegedy et al., "Going Deeper with Convolutions", CVPR 2015.
    https://arxiv.org/abs/1409.4842

Соответствие блоков статье:
    - Inception module (Fig. 2 в статье)      -> класс InceptionBlock
    - Auxiliary classifiers (раздел 4 статьи) -> класс AuxClassifier
    - Общая структура Table 1 статьи          -> класс GoogLeNet
    - Global Average Pooling + Dropout + FC   -> голова классификатора в GoogLeNet

Отступления от оригинала (обоснованы в отчёте):
    1. Добавлен BatchNorm2d после каждой свёртки — стандарт де-факто,
       ускоряет сходимость и стабилизирует обучение. Архитектурная идея
       (параллельные ветви и конкатенация) не меняется.
    2. AdaptiveAvgPool2d((1,1)) вместо фиксированного AvgPool 7x7 —
       корректно работает при любом входном разрешении.
    3. Инициализация весов — Kaiming (в оригинале детально не описана).
    4. Число классов — параметр num_classes (в статье 1000).
"""

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Inception module (Fig. 2 в статье)
# ---------------------------------------------------------------------------
class InceptionBlock(nn.Module):
    """
    Один Inception-модуль GoogLeNet.

    4 параллельные ветви:
        1) 1x1 conv
        2) 1x1 conv (dim reduction) -> 3x3 conv
        3) 1x1 conv (dim reduction) -> 5x5 conv
        4) 3x3 maxpool -> 1x1 conv (projection)

    Выходы конкатенируются по размерности каналов.
    """

    def __init__(
        self,
        in_channels: int,
        ch1x1: int,
        ch3x3red: int,
        ch3x3: int,
        ch5x5red: int,
        ch5x5: int,
        pool_proj: int,
    ):
        super().__init__()

        # Ветвь 1: 1x1 conv
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, ch1x1, kernel_size=1, bias=False),
            nn.BatchNorm2d(ch1x1),
            nn.ReLU(inplace=True),
        )

        # Ветвь 2: 1x1 -> 3x3
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, ch3x3red, kernel_size=1, bias=False),
            nn.BatchNorm2d(ch3x3red),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch3x3red, ch3x3, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(ch3x3),
            nn.ReLU(inplace=True),
        )

        # Ветвь 3: 1x1 -> 5x5
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, ch5x5red, kernel_size=1, bias=False),
            nn.BatchNorm2d(ch5x5red),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch5x5red, ch5x5, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(ch5x5),
            nn.ReLU(inplace=True),
        )

        # Ветвь 4: 3x3 maxpool (stride=1, padding=1) -> 1x1 conv
        # stride=1 и padding=1 сохраняют пространственный размер,
        # чтобы выход можно было конкатенировать с другими ветвями.
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_channels, pool_proj, kernel_size=1, bias=False),
            nn.BatchNorm2d(pool_proj),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [self.branch1(x), self.branch2(x), self.branch3(x), self.branch4(x)],
            dim=1,
        )


# ---------------------------------------------------------------------------
# Auxiliary classifier (раздел 4 статьи)
# ---------------------------------------------------------------------------
class AuxClassifier(nn.Module):
    """
    Вспомогательный классификатор, подключаемый к выходу Inception 4a и 4d.

    В статье: avgpool 5x5 (stride 3) -> conv 1x1 (128) -> FC (1024) -> FC (1000)
              + dropout 0.7.

    Здесь используется AdaptiveAvgPool2d((4,4)) — небольшое отступление
    для устойчивости к входному разрешению. Смысл блока сохранён.
    """

    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.avgpool = nn.AdaptiveAvgPool2d((4, 4))
        self.conv = nn.Conv2d(in_channels, 128, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(128)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=0.7)
        self.fc1 = nn.Linear(128 * 4 * 4, 1024)
        self.fc2 = nn.Linear(1024, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.avgpool(x)
        x = self.relu(self.bn(self.conv(x)))
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


# ---------------------------------------------------------------------------
# GoogLeNet
# ---------------------------------------------------------------------------
class GoogLeNet(nn.Module):
    """
    GoogLeNet (Inception v1).

    Структура (Table 1 статьи):
        stem:  conv 7x7/2 -> maxpool 3x3/2 -> conv 1x1 -> conv 3x3 -> maxpool 3x3/2
        3a, 3b:      Inception (2 модуля)
        4a, 4b, 4c, 4d, 4e: Inception (5 модулей)
                      aux1 подключается после 4a, aux2 — после 4d
        5a, 5b:      Inception (2 модуля)
        classifier:  GAP -> dropout 0.4 -> FC (num_classes)

    В режиме eval forward возвращает только основной логит-тензор.
    В режиме train с aux_logits=True возвращает кортеж (main, aux1, aux2).
    """

    def __init__(self, num_classes: int = 15, aux_logits: bool = True):
        super().__init__()
        self.aux_logits = aux_logits
        self.num_classes = num_classes

        # --- Stem ---
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),

            nn.Conv2d(64, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 192, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

        # --- Inception 3a, 3b ---
        self.inception3a = InceptionBlock(192, 64, 96, 128, 16, 32, 32)
        self.inception3b = InceptionBlock(256, 128, 128, 192, 32, 96, 64)
        # после 3b: 128+192+96+64 = 480 каналов

        # --- Inception 4a, 4b, 4c, 4d, 4e ---
        self.inception4a = InceptionBlock(480, 192, 96, 208, 16, 48, 64)
        self.inception4b = InceptionBlock(512, 160, 112, 224, 24, 64, 64)
        self.inception4c = InceptionBlock(512, 128, 128, 256, 24, 64, 64)
        self.inception4d = InceptionBlock(512, 112, 144, 288, 32, 64, 64)
        self.inception4e = InceptionBlock(528, 256, 160, 320, 32, 128, 128)

        # --- Inception 5a, 5b ---
        self.inception5a = InceptionBlock(832, 256, 160, 320, 32, 128, 128)
        self.inception5b = InceptionBlock(832, 384, 192, 384, 48, 128, 128)
        # после 5b: 384+384+128+128 = 1024 канала

        # --- Auxiliary classifiers ---
        if self.aux_logits:
            self.aux1 = AuxClassifier(512, num_classes)   # после 4a
            self.aux2 = AuxClassifier(528, num_classes)   # после 4d

        # --- Classifier head ---
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=0.4)
        self.fc = nn.Linear(1024, num_classes)

        self._init_weights()

    def _init_weights(self):
        """Kaiming-инициализация для свёрточных и линейных слоёв."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor):
        x = self.stem(x)

        x = self.inception3a(x)
        x = self.inception3b(x)

        x = self.inception4a(x)
        aux1_out = None
        if self.training and self.aux_logits:
            aux1_out = self.aux1(x)

        x = self.inception4b(x)
        x = self.inception4c(x)
        x = self.inception4d(x)
        aux2_out = None
        if self.training and self.aux_logits:
            aux2_out = self.aux2(x)

        x = self.inception4e(x)
        x = self.inception5a(x)
        x = self.inception5b(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)

        if self.training and self.aux_logits:
            return x, aux1_out, aux2_out
        return x


# ---------------------------------------------------------------------------
# Быстрый smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Проверка в train-режиме: должны получить кортеж (main, aux1, aux2)
    model = GoogLeNet(num_classes=15, aux_logits=True)
    model.train()
    x = torch.randn(2, 3, 224, 224)
    main, aux1, aux2 = model(x)
    assert main.shape == (2, 15), main.shape
    assert aux1.shape == (2, 15), aux1.shape
    assert aux2.shape == (2, 15), aux2.shape
    print("train mode OK:", main.shape, aux1.shape, aux2.shape)

    # Проверка в eval-режиме: только основной логит-тензор
    model.eval()
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 15), out.shape
    print("eval mode OK:", out.shape)

    # Проверка без aux-голов (нужно для инференса)
    model_no_aux = GoogLeNet(num_classes=15, aux_logits=False)
    model_no_aux.eval()
    with torch.no_grad():
        out = model_no_aux(x)
    assert out.shape == (2, 15), out.shape
    print("no-aux OK:", out.shape)

    # Подсчёт параметров
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_params:,}")