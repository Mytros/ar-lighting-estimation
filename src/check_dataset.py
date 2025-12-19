import json
from collections import Counter

with open('data/generated/labels/dataset.json', 'r') as f:
    data = json.load(f)

categories = [item['category'] for item in data]
category_names = [item['category_name'] for item in data]

print("Dataset distribution:")
print(Counter(categories))
print("\nCategory names:")
print(Counter(category_names))
print(f"\nTotal samples: {len(data)}")