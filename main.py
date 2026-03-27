import pandas as pd
import numpy as np
from sklearn.naive_bayes import MultinomialNB
import warnings

# Suppress scikit-learn warnings for cleaner terminal output
warnings.filterwarnings("ignore", category=UserWarning)

# 1. Load the Dataset
print("Loading dataset and cleaning missing values...")
try:
    df = pd.read_csv('Training.csv')
except FileNotFoundError:
    print("Error: 'Training.csv' not found. Please ensure the Kaggle dataset is in this folder.")
    exit()

#  Data Cleaning - Remove columns and rows that contain NaN (Not a Number)
# Kaggle datasets often have an empty 'Unnamed: 133' column at the end.
df.dropna(axis=1, how='all', inplace=True) # delete empty columns 
df.dropna(inplace=True)                    # delete all row and coloumns that left 

# 2. Separate Symptoms (Features) and Diseases (Target)
X = df.drop('prognosis', axis=1) # Features (Symptoms)
y = df['prognosis']              # Target (Disease)

all_symptoms = list(X.columns)

# 3. Build the Probabilistic Inference Engine (Naive Bayes)
print("Building the probabilistic inference engine...")
inference_engine = MultinomialNB()
inference_engine.fit(X, y)

# 4. Prediction Logic with Probability
def predict_disease(user_symptoms):
    # Create an array of zeros representing all possible symptoms
    input_data = np.zeros(len(all_symptoms))
    valid_symptoms_count = 0
    
    # Mark the symptoms provided by the user as 1 (present)
    for symptom in user_symptoms:
        if symptom in all_symptoms:
            index = all_symptoms.index(symptom)
            input_data[index] = 1
            valid_symptoms_count += 1
        else:
            print(f"Warning: The symptom '{symptom}' is not in our database.")
            
    # Stop if no valid symptoms are provided
    if valid_symptoms_count == 0:
        return "Error: No valid symptoms provided.", 0.0
        
    # Convert Numpy array to Pandas DataFrame
    input_df = pd.DataFrame([input_data], columns=all_symptoms)
    
    # Predict the disease
    prediction = inference_engine.predict(input_df)[0]
    
    # Calculate the confidence score (probability percentage)
    probabilities = inference_engine.predict_proba(input_df)[0]
    max_prob = max(probabilities) * 100
    
    return prediction, max_prob

# 5. User Interaction (Command Line Interface)
print("\n--- Medical Diagnosis Expert System (Naive Bayes) ---")
print("Type your symptoms separated by commas (e.g., itching, skin_rash, vomiting).")
print("Note: Replace spaces with underscores (_) (e.g., stomach_pain).")
print("Type 'exit' to stop the program.\n")

while True:
    user_input = input("Enter your symptoms: ").strip().lower()
    
    if user_input == 'exit':
        print("Shutting down the inference engine. Goodbye!")
        break
        
    if not user_input:
        continue
        
    # Convert comma-separated string into a list
    symptoms_list = [s.strip() for s in user_input.split(',')]
    
    # Get prediction and confidence score
    predicted_disease, confidence = predict_disease(symptoms_list)
    
    if confidence == 0.0:
        print(f"\n>>> {predicted_disease}\n")
    else:
        print(f"\n>>> Diagnosis Result: The predicted disease is '{predicted_disease}'")
        print(f">>> Confidence Score: {confidence:.2f}%\n")