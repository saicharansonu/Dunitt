import pickle
from sklearn.preprocessing import LabelEncoder

# Load your training data
with open('exercise_dataset.pkl', 'rb') as f:
    dataset = pickle.load(f)

# Extract exercise names
exercises = list(set(data['exercise'] for data in dataset))
exercises.sort()  # ['bicep_curls', 'latpulldowns', 'shoulder_press']

# Create encoder
label_encoder = LabelEncoder()
label_encoder.fit(exercises)

# Save encoder
with open('label_encoder.pkl', 'wb') as f:
    pickle.dump(label_encoder, f)

print("Label encoder created!")
print(f"Classes: {list(label_encoder.classes_)}")