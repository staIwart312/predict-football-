import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score

matches = pd.read_csv('matches.csv', index_col=0)
matches['date'] = pd.to_datetime(matches['date'])
matches['target'] = (matches['result'] == 'W').astype('int')
matches['venue_code'] = matches['venue'].astype('category').cat.codes
matches['opp_code'] = matches['opponent'].astype('category').cat.codes
matches['hour'] = matches['time'].str.replace(':.+', '', regex=True).astype('int')
matches['day_code'] = matches['date'].dt.dayofweek

rf = RandomForestClassifier(n_estimators=50, min_samples_split=10, random_state=1)
predictors = ['venue_code', 'opp_code', 'hour', 'day_code']


def rolling_averages(group, cols, new_cols):
    group = group.sort_values('date')
    rolling_stats = group[cols].rolling(3, closed='left').mean()
    group[new_cols] = rolling_stats
    group = group.dropna(subset=new_cols)
    return group

cols = ['gf', 'ga', 'sh', 'sot', 'dist', 'fk', 'pk', 'pkatt']
new_cols = [f'{c}_rolling' for c in cols]
frames = []
for team, group in matches.groupby('team'):
    frames.append(rolling_averages(group.copy(), cols, new_cols))
matches_rolling = pd.concat(frames, ignore_index=True)
print('team_in_columns', 'team' in matches_rolling.columns)
print('shape', matches_rolling.shape)
print(matches_rolling.head(1).to_string())

train = matches_rolling[matches_rolling['date'] < '2022-01-01']
test = matches_rolling[matches_rolling['date'] > '2022-01-01']
rf.fit(train[predictors + new_cols], train['target'])
preds = rf.predict(test[predictors + new_cols])
combined = pd.DataFrame(dict(actual=test['target'], predicted=preds), index=test.index)
print('precision', precision_score(test['target'], preds))

merged = combined.merge(matches_rolling[['date', 'team', 'opponent', 'result']], left_index=True, right_index=True)
print('merged_shape', merged.shape)
print(merged.head(2).to_string())

class MissingDict(dict):
    def __missing__(self, key):
        return key

mapping = MissingDict(**{
    'Brighton and Hove Albion': 'Brighton',
    'Manchester United': 'Manchester Utd',
    'Newcastle United': 'Newcastle Utd',
    'Tottenham Hotspur': 'Tottenham',
    'West Ham United': 'West Ham',
    'Wolverhampton Wanderers': 'Wolves'
})
merged['new_team'] = merged['team'].map(mapping)
final = merged.merge(merged, left_on=['date', 'new_team'], right_on=['date', 'opponent'])
print('final_shape', final.shape)
print(final.head(2).to_string())

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, log_loss

probabilities = rf.predict_proba(test[predictors + new_cols])[:, 1]
acc = accuracy_score(test['target'], preds)
prec = precision_score(test['target'], preds)
rec = recall_score(test['target'], preds)
f1 = f1_score(test['target'], preds)
loss = log_loss(test['target'], probabilities)
print(f'Accuracy: {acc:.4f}')
print(f'Precision: {prec:.4f}')
print(f'Recall: {rec:.4f}')
print(f'F1-score: {f1:.4f}')
print(f'Log loss: {loss:.4f}')

# Plot confusion matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

cm = pd.crosstab(index=combined['actual'], columns=combined['predicted'])
cm.plot(kind='bar', stacked=True, figsize=(8, 5), color=['#4c78a8', '#f58518'])
plt.title('Actual vs Predicted')
plt.xlabel('Actual outcome')
plt.ylabel('Number of matches')
plt.xticks([0, 1], ['Lost/Draw', 'Win'], rotation=0)
plt.legend(['Predicted 0', 'Predicted 1'])
plt.tight_layout()
plt.savefig('prediction_chart.png', dpi=200)

plt.figure(figsize=(8, 5))
plt.plot(test['date'], probabilities, marker='o', linewidth=1.5, markersize=3)
plt.axhline(0.5, color='gray', linestyle='--', linewidth=1)
plt.title('Predicted win probability over matches')
plt.xlabel('Date')
plt.ylabel('Win probability')
plt.tight_layout()
plt.savefig('prediction_probability.png', dpi=200)
print('Saved chart to prediction_chart.png and prediction_probability.png')
