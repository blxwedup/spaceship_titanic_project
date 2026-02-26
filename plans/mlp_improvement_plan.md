# План улучшения MLP модели: 0.799 → 0.8+ accuracy

## 📊 Текущая ситуация

**Текущие результаты:**
- Лучшая MLP конфигурация: `(128, 64)` hidden layers, ReLU, dropout 0.3
- Validation accuracy: **0.7994 ± 0.0063**
- Train accuracy: **0.8121** (небольшой overfitting)
- RandomForest (для сравнения): **0.8703** ROC-AUC
- Используется: **13 признаков** (базовые + TotalSpending, HasSpending, encoded категории)

**Проблемы:**
1. Недостаточно информативных признаков (GroupSize отсутствует!)
2. Простая архитектура (только 2 слоя)
3. Нет learning rate scheduling
4. Нет early stopping
5. Малое количество эпох (100) без адаптации

---

## 🎯 Стратегия улучшения

### **Этап 1: Feature Engineering** (ожидаемый прирост: +0.010-0.015)

#### Новые признаки:

1. **GroupId и GroupSize** (из PassengerId = `gggg_pp`)
   ```python
   df['GroupId'] = df['PassengerId'].str.split('_').str[0]
   df['GroupSize'] = df.groupby('GroupId')['GroupId'].transform('count')
   df['IsAlone'] = (df['GroupSize'] == 1).astype(int)
   ```

2. **Age категории**
   ```python
   df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 12, 18, 60, 100], 
                           labels=['Child', 'Teen', 'Adult', 'Senior'])
   df['IsChild'] = (df['Age'] < 18).astype(int)
   ```

3. **Cabin признаки**
   ```python
   cabin_split = df['Cabin'].str.split('/', expand=True)
   df['Cabin_Deck'] = cabin_split[0]
   df['Cabin_Num'] = pd.to_numeric(cabin_split[1], errors='coerce')
   df['Cabin_Side'] = cabin_split[2]
   ```

4. **Траты и взаимодействия**
   ```python
   df['SpendingPerAge'] = df['TotalSpending'] / (df['Age'] + 1)
   df['LogSpending'] = np.log1p(df['TotalSpending'])
   df['VIP_x_Spending'] = df['VIP'] * df['TotalSpending']
   df['CryoSleep_x_HomePlanet'] = df['CryoSleep'].astype(str) + '_' + df['HomePlanet']
   ```

5. **Deck-Side комбинации**
   ```python
   df['Deck_Side'] = df['Cabin_Deck'] + '_' + df['Cabin_Side']
   ```

**Ожидаемый итог:** ~**16-20 признаков** вместо 13

---

### **Этап 2: Оптимизация архитектуры MLP** (ожидаемый прирост: +0.003-0.007)

#### Варианты архитектур для тестирования:

| Вариант | Hidden Layers | Activation | BatchNorm | Dropout | Примечание |
|---------|---------------|------------|-----------|---------|------------|
| A | `(256, 128, 64)` | ReLU | Yes | 0.2, 0.3, 0.4 | Wider network |
| B | `(512, 256, 128)` | GELU | Yes | 0.1, 0.2, 0.3 | Very wide + GELU |
| C | `(256, 128, 64, 32)` | LeakyReLU | Yes | 0.2, 0.3, 0.4, 0.5 | Deeper network |
| D | `(384, 192, 96)` | GELU | LayerNorm | 0.2, 0.3, 0.4 | LayerNorm вместо BN |

**Рекомендация:** Начать с варианта **B** (GELU показывает лучшие результаты на табличных данных)

#### Улучшенная архитектура с Residual connections:

```python
class ImprovedMLP(nn.Module):
    def __init__(self, input_size, hidden_sizes=(512, 256, 128), 
                 activation='gelu', dropout_rates=(0.1, 0.2, 0.3)):
        super().__init__()
        # Добавить skip connections для глубоких сетей
        # Layer normalization для стабильности
        # Разный dropout на разных слоях
```

---

### **Этап 3: Улучшение обучения** (ожидаемый прирост: +0.002-0.005)

#### 1. Learning Rate Scheduling

```python
# Вариант 1: Cosine Annealing
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=epochs, eta_min=1e-6
)

# Вариант 2: ReduceLROnPlateau
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='max', factor=0.5, patience=10, verbose=True
)

# Вариант 3: OneCycleLR (рекомендуется!)
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=0.01, epochs=epochs, steps_per_epoch=len(train_loader)
)
```

#### 2. Early Stopping

```python
class EarlyStopping:
    def __init__(self, patience=20, min_delta=0.0001):
        self.patience = patience
        self.min_delta = min_delta
        self.best_score = None
        self.counter = 0
```

#### 3. Оптимизатор

```python
# AdamW с weight decay (рекомендуется)
optimizer = torch.optim.AdamW(
    model.parameters(), 
    lr=1e-3, 
    weight_decay=0.01,  # Регуляризация
    betas=(0.9, 0.999)
)

# Или SGD с momentum и Nesterov
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01,
    momentum=0.9,
    nesterov=True,
    weight_decay=1e-4
)
```

#### 4. Loss функция с улучшениями

```python
# Label Smoothing
criterion = nn.BCEWithLogitsLoss(label_smoothing=0.1)

# Или Focal Loss для сложных примеров
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        # Фокус на сложных примерах
```

#### 5. Больше эпох с мониторингом

- Увеличить до **150-200 эпох**
- Early stopping с patience=20
- Сохранять лучшую модель по validation accuracy

---

### **Этап 4: Ансамблирование** (ожидаемый прирост: +0.005-0.010)

#### Стратегия 1: Multiple Seeds Ensemble

```python
seeds = [42, 123, 456, 789, 2024]
models = []
for seed in seeds:
    torch.manual_seed(seed)
    model = train_model(seed=seed)
    models.append(model)

# Averaging predictions
predictions = np.mean([model.predict_proba(X_test) for model in models], axis=0)
```

#### Стратегия 2: Different Architectures Ensemble

```python
# Комбинация разных архитектур
arch_configs = [
    {'hidden': (256, 128, 64), 'activation': 'gelu'},
    {'hidden': (512, 256, 128), 'activation': 'relu'},
    {'hidden': (384, 192, 96), 'activation': 'leaky_relu'},
]
```

#### Стратегия 3: Voting с весами

```python
# Взвешенное голосование по validation accuracy
weights = [0.35, 0.30, 0.20, 0.15]  # Лучшие модели - больший вес
final_pred = np.average(predictions, axis=0, weights=weights)
```

---

### **Этап 5: Дополнительные техники** (ожидаемый прирост: +0.001-0.003)

#### 1. Mixup для табличных данных

```python
def mixup_data(x, y, alpha=0.2):
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size)
    mixed_x = lam * x + (1 - lam) * x[index]
    mixed_y = lam * y + (1 - lam) * y[index]
    return mixed_x, mixed_y
```

#### 2. Gradient Clipping

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

#### 3. Test-Time Augmentation (TTA)

```python
# Добавить небольшой шум при инференсе и усреднить
tta_predictions = []
for _ in range(5):
    noise = torch.randn_like(X_test) * 0.01
    preds = model(X_test + noise)
    tta_predictions.append(preds)
final = torch.mean(torch.stack(tta_predictions), dim=0)
```

---

## 📈 Ожидаемые результаты

| Улучшение | Прирост accuracy | Приоритет | Сложность |
|-----------|------------------|-----------|-----------|
| **Feature Engineering** | +0.010-0.015 | 🔴 CRITICAL | ⭐⭐ |
| **Архитектура (wider + GELU)** | +0.003-0.007 | 🟡 HIGH | ⭐⭐⭐ |
| **LR scheduling + Early stop** | +0.002-0.005 | 🟡 HIGH | ⭐⭐ |
| **Ensemble 3-5 моделей** | +0.005-0.010 | 🔴 CRITICAL | ⭐⭐⭐⭐ |
| **Mixup + Label smoothing** | +0.001-0.003 | 🟢 MEDIUM | ⭐⭐ |
| **Оптимизация порога** | +0.001-0.002 | 🟢 LOW | ⭐ |

**Суммарный ожидаемый прирост:** **+0.022-0.042** accuracy

**Финальный результат:** **0.821-0.841** accuracy ✅

---

## 🚀 Пошаговый план реализации

### **Шаг 1: Быстрый эксперимент (30-60 минут)**

1. ✅ Добавить [`GroupSize`](spaceship_titanic_analysis.ipynb:1), [`IsAlone`](spaceship_titanic_analysis.ipynb:1), [`Cabin_Num`](spaceship_titanic_analysis.ipynb:1)
2. ✅ Попробовать архитектуру `(256, 128, 64)` с [`GELU`](spaceship_titanic_analysis.ipynb:1)
3. ✅ Использовать [`AdamW`](spaceship_titanic_analysis.ipynb:1) с [`weight_decay=0.01`](spaceship_titanic_analysis.ipynb:1)
4. ✅ Добавить [`CosineAnnealingLR`](spaceship_titanic_analysis.ipynb:1)
5. ✅ Обучить 150 эпох с мониторингом

**Ожидаемый результат:** 0.805-0.810 accuracy

### **Шаг 2: Средний эксперимент (1-2 часа)**

1. ✅ Полный feature engineering (все признаки выше)
2. ✅ Grid search по 3-4 архитектурам
3. ✅ Early stopping с patience=20
4. ✅ Оптимизация порога по Youden's J
5. ✅ 5-fold cross-validation

**Ожидаемый результат:** 0.810-0.820 accuracy

### **Шаг 3: Полный pipeline (2-3 часа)**

1. ✅ Ансамбль из 5 моделей (разные seeds + архитектуры)
2. ✅ Взвешенное голосование
3. ✅ Label smoothing + Mixup
4. ✅ TTA при инференсе
5. ✅ Финальная оптимизация порога

**Ожидаемый результат:** 0.820-0.840+ accuracy

---

## 💻 Код для быстрого старта

### Улучшенная подготовка данных:

```python
def prepare_X_improved(data, encoders=None, fit=True, group_sizes=None):
    """Расширенная подготовка признаков для 0.8+ accuracy."""
    d = data.copy()
    
    # CryoSleep, VIP
    for col in ['CryoSleep', 'VIP']:
        if col in d.columns:
            d[col] = d[col].map({True: 1, False: 0}).astype(float)
    
    # Cabin: Deck, Num, Side
    cabin_split = d['Cabin'].str.split('/', expand=True)
    d['Cabin_Deck'] = cabin_split[0]
    d['Cabin_Num'] = pd.to_numeric(cabin_split[1], errors='coerce')
    d['Cabin_Side'] = cabin_split[2]
    
    # Траты (CryoSleep → 0 spending)
    spend_cols = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
    for c in spend_cols:
        d[c] = d[c].fillna(0)
        d.loc[d['CryoSleep'] == 1, c] = 0
    
    d['TotalSpending'] = d[spend_cols].sum(axis=1)
    d['LogSpending'] = np.log1p(d['TotalSpending'])
    d['HasSpending'] = (d['TotalSpending'] > 0).astype(int)
    
    # GroupId и GroupSize (ВАЖНО!)
    d['GroupId'] = d['PassengerId'].str.split('_').str[0]
    if group_sizes is None:
        group_sizes = d.groupby('GroupId').size()
    d['GroupSize'] = d['GroupId'].map(group_sizes).fillna(1).astype(int)
    d['IsAlone'] = (d['GroupSize'] == 1).astype(int)
    
    # Age features
    d['IsChild'] = (d['Age'] < 18).fillna(0).astype(int)
    d['SpendingPerAge'] = d['TotalSpending'] / (d['Age'].fillna(25) + 1)
    
    # Interactions
    d['VIP_x_Spending'] = d['VIP'] * d['TotalSpending']
    
    num_cols = ['CryoSleep', 'VIP', 'Age', 'RoomService', 'FoodCourt', 
                'ShoppingMall', 'Spa', 'VRDeck', 'TotalSpending', 'LogSpending',
                'HasSpending', 'Cabin_Num', 'GroupSize', 'IsAlone', 
                'IsChild', 'SpendingPerAge', 'VIP_x_Spending']
    
    cat_cols = ['HomePlanet', 'Destination', 'Cabin_Deck', 'Cabin_Side']
    
    # Encoding
    if encoders is None:
        encoders = {}
    for c in cat_cols:
        if c in d.columns:
            d[c] = d[c].fillna('Missing').astype(str)
            if fit:
                encoders[c] = LabelEncoder()
                encoders[c].fit(list(d[c].unique()) + ['Missing'])
            if c in encoders:
                d[c] = d[c].apply(lambda x: x if x in encoders[c].classes_ else 'Missing')
                d[c + '_enc'] = encoders[c].transform(d[c])
    
    cols = [c for c in num_cols if c in d.columns] + \
           [c + '_enc' for c in cat_cols if c in d.columns and c + '_enc' in d.columns]
    
    return d[cols], encoders
```

### Улучшенная MLP с GELU:

```python
class ImprovedMLP(nn.Module):
    def __init__(self, input_size, hidden_sizes=(256, 128, 64), 
                 activation='gelu', dropout_rates=None, use_layernorm=False):
        super().__init__()
        if dropout_rates is None:
            dropout_rates = [0.1, 0.2, 0.3]
        
        layers = []
        prev = input_size
        for i, h in enumerate(hidden_sizes):
            layers.append(nn.Linear(prev, h))
            if use_layernorm:
                layers.append(nn.LayerNorm(h))
            else:
                layers.append(nn.BatchNorm1d(h))
            layers.append(get_activation(activation))
            layers.append(nn.Dropout(dropout_rates[min(i, len(dropout_rates)-1)]))
            prev = h
        
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(prev, 1)
    
    def forward(self, x):
        return self.head(self.features(x))
```

### Training loop с улучшениями:

```python
def train_improved(model, train_loader, val_loader, epochs=150, lr=1e-3):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.BCEWithLogitsLoss()
    
    best_val_acc = 0
    patience_counter = 0
    
    for epoch in range(epochs):
        # Train
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device).float().unsqueeze(1)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        
        # Validation
        model.eval()
        val_preds = []
        val_true = []
        with torch.no_grad():
            for xb, yb in val_loader:
                out = torch.sigmoid(model(xb.to(device)))
                val_preds.extend(out.cpu().numpy())
                val_true.extend(yb.numpy())
        
        # Optimal threshold
        thresh, acc = find_best_threshold(val_true, val_preds)
        
        if acc > best_val_acc:
            best_val_acc = acc
            patience_counter = 0
            # Save best model
            torch.save(model.state_dict(), 'best_model.pt')
        else:
            patience_counter += 1
        
        if patience_counter >= 20:
            print(f"Early stopping at epoch {epoch}")
            break
        
        scheduler.step()
    
    return best_val_acc
```

---

## 🎯 Итоговая рекомендация

**Оптимальная стратегия для быстрого достижения 0.8+:**

1. **Добавить [`GroupSize`](spaceship_titanic_analysis.ipynb:1)** - самый важный признак! (+0.01)
2. **Архитектура `(256, 128, 64)` + GELU** (+0.003-0.005)
3. **AdamW + CosineAnnealing** (+0.002)
4. **Ensemble 3 моделей с разными seeds** (+0.005-0.008)
5. **Оптимизация порога по Youden's J** (+0.001-0.002)

**Итого: 0.799 + 0.021-0.027 = 0.820-0.826** ✅

---

## 📝 Следующие шаги

Готов начать реализацию? Рекомендую:
1. Начать с **быстрого эксперимента** (Шаг 1)
2. Если результат < 0.8 → перейти к Шагу 2
3. Если результат ≥ 0.8 → оптимизировать и создать submission

Готов переключиться в режим **Code** для реализации улучшений!
