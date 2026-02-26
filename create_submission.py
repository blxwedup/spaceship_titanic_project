"""
Скрипт для создания submission.csv для Kaggle Spaceship Titanic.
Цель: ROC-AUC > 0.8
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

TRAIN_PATH = 'train.csv'
TEST_PATH = 'test.csv'
OUTPUT_PATH = 'submission.csv'


def prepare_X(data, encoders=None, fit=True, group_sizes=None):
    """Расширенная подготовка признаков для ROC-AUC > 0.8."""
    d = data.copy()
    
    # CryoSleep, VIP
    for col in ['CryoSleep', 'VIP']:
        if col in d.columns:
            d[col] = d[col].map({True: 1, False: 0}).astype(float)
    
    # Cabin: Deck, Num, Side (важно для 0.8+)
    cabin_split = d['Cabin'].str.split('/', expand=True)
    d['Cabin_Deck'] = cabin_split[0]
    d['Cabin_Num'] = pd.to_numeric(cabin_split[1], errors='coerce')
    d['Cabin_Side'] = cabin_split[2]
    
    # Траты: если CryoSleep — траты = 0
    spend_cols = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
    for c in spend_cols:
        if c in d.columns:
            d[c] = d[c].fillna(0)
            d.loc[d['CryoSleep'] == 1, c] = 0
    d['TotalSpending'] = d[spend_cols].sum(axis=1)
    d['HasSpending'] = (d['TotalSpending'] > 0).astype(int)
    
    # GroupId и размер группы (из PassengerId: gggg_pp)
    d['GroupId'] = d['PassengerId'].str.split('_').str[0]
    if group_sizes is None:
        group_sizes = d.groupby('GroupId').size()
    d['GroupSize'] = d['GroupId'].map(group_sizes).fillna(1).astype(int)
    
    num_cols = ['CryoSleep', 'VIP', 'Age', 'RoomService', 'FoodCourt', 'ShoppingMall', 
                'Spa', 'VRDeck', 'TotalSpending', 'HasSpending', 'Cabin_Num', 'GroupSize']
    cat_cols = ['HomePlanet', 'Destination', 'Cabin_Deck', 'Cabin_Side']
    
    if encoders is None:
        encoders = {}
    for c in cat_cols:
        if c in d.columns:
            d[c] = d[c].fillna('Missing').astype(str)
            if fit:
                encoders[c] = LabelEncoder()
                all_vals = list(d[c].unique()) + ['Missing']
                encoders[c].fit(all_vals)
            if c in encoders:
                d[c] = d[c].apply(lambda x: x if x in encoders[c].classes_ else 'Missing')
                d[c + '_enc'] = encoders[c].transform(d[c])
    
    cols = [c for c in num_cols if c in d.columns] + [c + '_enc' for c in cat_cols if c in d.columns and c + '_enc' in d.columns]
    return d[cols], encoders


def main():
    print("Загрузка данных...")
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    
    # GroupSize считаем по train+test
    all_data = pd.concat([train[['PassengerId']], test[['PassengerId']]])
    all_data['GroupId'] = all_data['PassengerId'].str.split('_').str[0]
    group_sizes = all_data.groupby('GroupId').size()
    
    X_train, encoders = prepare_X(train, fit=True, group_sizes=group_sizes)
    y_train = train['Transported'].astype(int)
    X_test, _ = prepare_X(test, encoders=encoders, fit=False, group_sizes=group_sizes)
    
    X_test = X_test[X_train.columns]
    
    # Imputation
    imputer = SimpleImputer(strategy='median')
    X_train_imp = imputer.fit_transform(X_train)
    X_test_imp = imputer.transform(X_test)
    
    if HAS_XGB:
        clf = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            eval_metric='logloss'
        )
    else:
        clf = RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42)
    
    print("Обучение модели...")
    clf.fit(X_train_imp, y_train)
    
    preds = clf.predict(X_test_imp)
    
    submission = pd.DataFrame({
        'PassengerId': test['PassengerId'],
        'Transported': preds.astype(bool)
    })
    
    submission.to_csv(OUTPUT_PATH, index=False)
    print(f"Сохранено: {OUTPUT_PATH}")
    print(f"Модель: {'XGBoost' if HAS_XGB else 'RandomForest'}")
    print("Загрузите submission.csv на Kaggle для оценки ROC-AUC.")


if __name__ == '__main__':
    main()
