import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from transformers import pipeline
from tqdm import tqdm

def evaluate_zeroshot_distilroberta():
    """Evaluates zero-shot classification using DistilRoBERTa on a subset of test data."""
    df = pd.read_csv('SMSSpamCollection', sep='\t', header=None, names=['label', 'text'])

    X = df['text']
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    SAMPLE_SIZE = 100
    X_test_subset = X_test.head(SAMPLE_SIZE).tolist()
    y_test_subset = y_test.head(SAMPLE_SIZE).tolist()
    
    classifier = pipeline("zero-shot-classification", model="cross-encoder/nli-distilroberta-base")
    candidate_labels = ["spam", "ham"]
    y_pred_subset = []
    
    print(f"evaluating {SAMPLE_SIZE} messages with distilroberta")
    for text in tqdm(X_test_subset, desc="inference"):
        result = classifier(text, candidate_labels)
        y_pred_subset.append(result['labels'][0])

    report = classification_report(y_test_subset, y_pred_subset, labels=["ham", "spam"])
    
    print("\ndistilroberta report:")
    print(report)
    return report
