import json

# Training
path_base = '/data/bjbraun/Datasets/OriginalData/EgoExo4D'
with open(path_base + '/annotations/proficiency_demonstrator_train.json', 'r') as f:
    train_splits_official = json.load(f)['annotations']

counter_soccer_train = 0
for participant in train_splits_official:
    if participant['scenario_name'] == 'Soccer':
        counter_soccer_train += 1
print('Training: Counter Soccer:', counter_soccer_train)
print('Training: Length:', len(train_splits_official))

# Testing
path_base = '/data/bjbraun/Datasets/OriginalData/EgoExo4D'
with open(path_base + '/annotations/proficiency_demonstrator_val.json', 'r') as f:
    val_splits_official = json.load(f)['annotations']

counter_soccer = 0
for participant in val_splits_official:
    if participant['scenario_name'] == 'Soccer':
        counter_soccer += 1
print('Testing: Counter Soccer:', counter_soccer)
print('Testing: Length:', len(val_splits_official))
