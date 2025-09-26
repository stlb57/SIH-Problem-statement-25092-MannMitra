from transformers import pipeline

# Load the saved model using a pipeline
classifier = pipeline("text-classification", model="./final_stress_classifier_model")

# Test with new text
text1 = "I can't stop worrying about my upcoming exam, I haven't slept in days."
text2 = "I'm going to the grocery store to buy some bread."
text3 = "i have my sih presentation in few hours and i am not able to memorize my script what shall i do"


print("\n--- Inference Examples ---")
print(f"Text: '{text1}' \nPrediction: {classifier(text1)}")
print(f"\nText: '{text2}' \nPrediction: {classifier(text2)}")
print(f"\nText: '{text3}' \nPrediction: {classifier(text3)}")