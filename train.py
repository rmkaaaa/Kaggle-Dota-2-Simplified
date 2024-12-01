from pathlib import Path
import json
import numpy as np
import pandas as pd
out = Path('output')
out.mkdir(exist_ok=True)
scores = {}
def log(name, value):
    scores[name] = float(value)
    print(name,round(value,7))
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, accuracy_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.dummy import DummyClassifier
target, key = 'radiant_win', 'ID'
# %% Load labeled and unseen rows | Размеры таблиц
train = pd.read_csv('data/train_data.csv')
test = pd.read_csv('data/test_data.csv')
print(train.shape,test.shape)
# %% Check identifiers | Проверка ключей
assert train[key].is_unique and test[key].is_unique
print('Shared keys',train[key].isin(test[key]).sum())
# %% Initialize match output | Идентификаторы матчей
submission = test[[key]].copy()
# %% Define the response | Целевая переменная
assert train[target].notna().all()
y = train[target].astype(int)
print(y.dtype)
# %% Fix the sampling scheme | Схема разбиения
def split(rows,seed):
    return train_test_split(rows,test_size=.2,random_state=seed,stratify=y.loc[rows])
# %% Reserve the holdout | Отложенная выборка
dev,hold = split(train.index,91)
fit,val = split(dev,92)
assert not set(dev)&set(hold)
print(len(fit),len(val),len(hold))
# %% Inspect training targets | Распределение цели
print(y.loc[fit].value_counts(normalize=True))
# %% Profile missing values | Пропуски
print(train.loc[fit].isna().mean().nlargest(8))
# %% Remove identifiers and labels | Исключение ключей и цели
raw = pd.concat([train,test],ignore_index=True).drop(columns=[key,target])
future = raw.index[len(train):]
x = raw.copy()
print(x.shape)
# %% Separate team and game statistics | Статистика команд и матча
x = raw[['game_time','game_mode','lobby_type','objectives_len','chat_len']].copy()
def team(side,stat):
    return raw[[f'{side}{i}_{stat}' for i in range(1,6)]].to_numpy(dtype=float)
def gap(stat):
    return team('r',stat).sum(axis=1)-team('d',stat).sum(axis=1)
# %% Compare team gold | Разница команд — золото
x['gold'] = gap('gold')
print(x.loc[fit,'gold'].describe().round(2))
# %% Compare team xp | Разница команд — опыт
x['xp'] = gap('xp')
print(x.loc[fit,'xp'].describe().round(2))
# %% Compare team kills | Разница команд — убийства
x['kills'] = gap('kills')
print(x.loc[fit,'kills'].describe().round(2))
# %% Compare team deaths | Разница команд — смерти
x['deaths'] = gap('deaths')
print(x.loc[fit,'deaths'].describe().round(2))
# %% Compare team assists | Разница команд — помощь
x['assists'] = gap('assists')
print(x.loc[fit,'assists'].describe().round(2))
# %% Compare team denies | Разница команд — добивания своих
x['denies'] = gap('denies')
print(x.loc[fit,'denies'].describe().round(2))
# %% Compare team lh | Разница команд — добивания
x['lh'] = gap('lh')
print(x.loc[fit,'lh'].describe().round(2))
# %% Compare team health | Разница команд — здоровье
x['health'] = gap('health')
print(x.loc[fit,'health'].describe().round(2))
# %% Compare team max_health | Разница команд — запас здоровья
x['max_health'] = gap('max_health')
print(x.loc[fit,'max_health'].describe().round(2))
# %% Compare team max_mana | Разница команд — запас маны
x['max_mana'] = gap('max_mana')
print(x.loc[fit,'max_mana'].describe().round(2))
# %% Compare team level | Разница команд — уровни
x['level'] = gap('level')
print(x.loc[fit,'level'].describe().round(2))
# %% Compare team x | Разница команд — координата X
x['x'] = gap('x')
print(x.loc[fit,'x'].describe().round(2))
# %% Compare team y | Разница команд — координата Y
x['y'] = gap('y')
print(x.loc[fit,'y'].describe().round(2))
# %% Compare team stuns | Разница команд — оглушения
x['stuns'] = gap('stuns')
print(x.loc[fit,'stuns'].describe().round(2))
# %% Compare team creeps_stacked | Разница команд — стаки крипов
x['creeps_stacked'] = gap('creeps_stacked')
print(x.loc[fit,'creeps_stacked'].describe().round(2))
# %% Compare team camps_stacked | Разница команд — стаки лагерей
x['camps_stacked'] = gap('camps_stacked')
print(x.loc[fit,'camps_stacked'].describe().round(2))
# %% Compare team rune_pickups | Разница команд — руны
x['rune_pickups'] = gap('rune_pickups')
print(x.loc[fit,'rune_pickups'].describe().round(2))
# %% Compare team firstblood_claimed | Разница команд — первая кровь
x['firstblood_claimed'] = gap('firstblood_claimed')
print(x.loc[fit,'firstblood_claimed'].describe().round(2))
# %% Compare team teamfight_participation | Разница команд — участие в боях
x['teamfight_participation'] = gap('teamfight_participation')
print(x.loc[fit,'teamfight_participation'].describe().round(2))
# %% Compare team towers_killed | Разница команд — башни
x['towers_killed'] = gap('towers_killed')
print(x.loc[fit,'towers_killed'].describe().round(2))
# %% Compare team roshans_killed | Разница команд — Рошан
x['roshans_killed'] = gap('roshans_killed')
print(x.loc[fit,'roshans_killed'].describe().round(2))
# %% Compare team obs_placed | Разница команд — обзор
x['obs_placed'] = gap('obs_placed')
print(x.loc[fit,'obs_placed'].describe().round(2))
# %% Compare team sen_placed | Разница команд — обнаружение
x['sen_placed'] = gap('sen_placed')
print(x.loc[fit,'sen_placed'].describe().round(2))
# %% Normalize the time scale | Учёт длительности
minutes = x.game_time.clip(lower=60)/60
print(minutes.loc[fit].describe())
# %% Compare gold per minute | Разница за минуту — gold
x['gold_rate'] = x['gold']/minutes
# %% Compare xp per minute | Разница за минуту — xp
x['xp_rate'] = x['xp']/minutes
# %% Compare kills per minute | Разница за минуту — kills
x['kills_rate'] = x['kills']/minutes
# %% Compare lh per minute | Разница за минуту — lh
x['lh_rate'] = x['lh']/minutes
# %% Compare assists per minute | Разница за минуту — assists
x['assists_rate'] = x['assists']/minutes
# %% Compare denies per minute | Разница за минуту — denies
x['denies_rate'] = x['denies']/minutes
# %% Compare resource concentration | Концентрация ресурсов
for stat in ['gold','xp','level']:
    x[stat+'_peak'] = team('r',stat).max(axis=1)-team('d',stat).max(axis=1)
    x[stat+'_spread'] = team('r',stat).std(axis=1)-team('d',stat).std(axis=1)
# %% Measure team health fractions | Оставшаяся доля здоровья
def health(side):
    return team(side,'health').sum(axis=1)/team(side,'max_health').sum(axis=1).clip(min=1)
x['health_fraction'] = health('r')-health('d')
# %% Encode hero lineups | Составы героев
def lineup(side):
    ids = pd.Series(team(side,'hero_id').ravel())
    return pd.get_dummies(ids,dtype=float).groupby(ids.index//5).sum()
heroes = lineup('r').sub(lineup('d'),fill_value=0).add_prefix('hero_')
x = pd.concat([x,heroes],axis=1)
print(heroes.shape)
# %% Identify discrete fields | Категориальные поля
cats = x.select_dtypes(exclude='number').columns
print(list(cats))
# %% Learn categories on fitting rows | Словарь обучающей части
def encode(rows):
    frame = x.copy()
    for c in cats:
        values = frame[c].fillna('missing').astype(str)
        counts = values.loc[rows].value_counts()
        order = counts[counts>=5].index
        frame[c] = values.map(dict(zip(order,range(len(order))))).fillna(-1)
    return frame.astype(float).fillna(-1)
X = encode(fit)
print(X.shape)
# %% Check numeric consistency | Проверка чисел
assert np.isfinite(X.to_numpy()).all()
print('Duplicate features',X.loc[fit].duplicated().sum())
# %% Define validation metric | Метрика сравнения
def metric(rows,p,t=.5):
    return roc_auc_score(y.loc[rows],p)
preds, models = {}, {}
def record(name,p):
    preds[name] = p
    log(name,metric(val,p))
# %% Fit independent candidates | Обучение моделей
def predict(recipe,frame,rows,dest):
    model,columns,mode = recipe
    labels = y.loc[rows]
    model.fit(frame.loc[rows,columns],labels)
    return model.predict_proba(frame.loc[dest,columns])[:,1]

def run(name,model,columns=X.columns,mode='raw'):
    models[name] = model, columns,mode
    record(name,predict(models[name],X,fit,val))
# %% Constant baseline | Постоянный прогноз
run('baseline',DummyClassifier())
# %% Fit the linear baseline | Линейная модель
run('linear',make_pipeline(StandardScaler(),LogisticRegression(max_iter=500)))
# %% Build shallow probes | Проверка отдельных факторов
def probe(c):
    model = DecisionTreeClassifier(max_depth=4,min_samples_leaf=60,random_state=9)
    record('only_'+c,predict((model,[c],'raw'),X,fit,val))
# %% Test gold alone | Отдельный признак gold
probe('gold')
# %% Tree depth 4 | Дерево глубины 4
run('tree4',DecisionTreeClassifier(max_depth=4,min_samples_leaf=25,random_state=9))
# %% Tree depth 8 | Дерево глубины 8
run('tree8',DecisionTreeClassifier(max_depth=8,min_samples_leaf=25,random_state=9))
# %% Tree depth 14 | Дерево глубины 14
run('tree14',DecisionTreeClassifier(max_depth=14,min_samples_leaf=25,random_state=9))
# %% Average randomized trees | Случайные пороги
run('extra',ExtraTreesClassifier(n_estimators=32,min_samples_leaf=5,max_features=.8,random_state=9))
# %% Define boosting parameters | Параметры бустинга
def boost(leaves=15,steps=80,rate=.1,penalty=1):
    return HistGradientBoostingClassifier(max_leaf_nodes=leaves,max_iter=steps,learning_rate=rate,
        l2_regularization=penalty,early_stopping=False,random_state=9)
# %% Boosting small | Бустинг — малые деревья
run('small',boost(7,60))
# %% Boosting medium | Бустинг — увеличение глубины
run('medium',boost(15,90))
# %% Boosting wide | Бустинг — больше листьев
run('wide',boost(31,100))
# %% Boosting slow | Бустинг — снижение шага
run('slow',boost(31,160,.055))
# %% Exclude lineups | Без составов героев
run('no_heroes',boost(),X.columns[~X.columns.str.startswith('hero_')])
# %% Blend two boosters | Смесь бустингов
mix = {'pair':['medium','slow']}
record('pair',np.mean([preds[n] for n in mix['pair']],axis=0))
# %% Diversify with Extra Trees | Добавление Extra Trees
mix['three'] = ['medium','wide','extra']
record('three',np.mean([preds[n] for n in mix['three']],axis=0))
# %% Choose by validation | Выбор модели
best = max([*models,*mix],key=scores.get)
chosen = mix.get(best,[best])
print(best,chosen)
# %% Inspect validation errors | Ошибки валидации
def diagnose(rows,p):
    print(confusion_matrix(y.loc[rows],p>=.5))
diagnose(val,preds[best])
# %% Refit without holdout | Обучение без отложенной части
def refit(rows,dest):
    frame = encode(rows)
    return np.mean([predict(models[n],frame,rows,dest) for n in chosen],axis=0)
p = refit(dev,hold)
# %% Measure holdout performance | Итоговая оценка
log('holdout',metric(hold,p))
diagnose(hold,p)
# %% Use all labeled rows | Обучение на всех метках
test_p = refit(train.index,future)
assert len(test_p)==len(test) and np.isfinite(test_p).all()
print(len(test_p))
# %% Save ordered predictions | Экспорт по порядку
submission[target] = test_p
submission.to_csv(out/'submission.csv',index=False)
# %% Save the experiment log | Сохранение журнала
(out/'trials.json').write_text(json.dumps(scores,indent=2)+'\n')
print(len(scores))
