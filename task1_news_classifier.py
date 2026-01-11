"""
Task 1: News Topic Classifier Using BERT
Fine-tune BERT model to classify news headlines into topic categories
Dataset: AG News Dataset from Hugging Face
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, DataCollatorWithPadding
)
from datasets import load_dataset
import torch
from torch.utils.data import Dataset
import warnings
warnings.filterwarnings('ignore')

# Set style for plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10

# Create results directory
os.makedirs('../results', exist_ok=True)

print("=" * 60)
print("Task 1: News Topic Classifier Using BERT")
print("=" * 60)
print("\n1. Loading AG News Dataset from Hugging Face...")

# Load AG News dataset
dataset = load_dataset("ag_news")
print(f"Dataset loaded successfully!")
print(f"Train samples: {len(dataset['train'])}")
print(f"Test samples: {len(dataset['test'])}")

# Display sample data
print("\nSample data:")
print(dataset['train'][0])
print(f"\nLabel mapping: {dataset['train'].features['label'].names}")

# Prepare data (use subset for faster training)
print("\n2. Preparing data (using subset for demonstration)...")
train_data = dataset['train'].select(range(8000))  # Use subset
test_data = dataset['test'].select(range(1000))  # Use subset

# Initialize tokenizer
model_name = "bert-base-uncased"
print(f"\n3. Loading tokenizer: {model_name}")
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Tokenize function
def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        padding="max_length",
        max_length=128
    )

print("\n4. Tokenizing data...")
tokenized_train = train_data.map(tokenize_function, batched=True)
tokenized_test = test_data.map(tokenize_function, batched=True)

# Load model
print(f"\n5. Loading model: {model_name}")
num_labels = len(dataset['train'].features['label'].names)
model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=num_labels
)

# Training arguments
training_args = TrainingArguments(
    output_dir="../results/bert_model",
    num_train_epochs=2,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    learning_rate=2e-5,
    weight_decay=0.01,
    logging_dir="../results/logs",
    logging_steps=100,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    push_to_hub=False,
)

# Data collator
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# Trainer
print("\n6. Setting up trainer...")
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_test,
    data_collator=data_collator,
    tokenizer=tokenizer,
)

# Train model
print("\n7. Training model (this may take a while)...")
trainer.train()

# Evaluate model
print("\n8. Evaluating model...")
predictions = trainer.predict(tokenized_test)
y_pred = np.argmax(predictions.predictions, axis=-1)
y_true = tokenized_test['label']

# Calculate metrics
accuracy = accuracy_score(y_true, y_pred)
f1_macro = f1_score(y_true, y_pred, average='macro')
f1_weighted = f1_score(y_true, y_pred, average='weighted')

print(f"\n{'='*60}")
print("EVALUATION RESULTS")
print(f"{'='*60}")
print(f"Accuracy: {accuracy:.4f}")
print(f"F1-Score (Macro): {f1_macro:.4f}")
print(f"F1-Score (Weighted): {f1_weighted:.4f}")

# Classification report
label_names = ['World', 'Sports', 'Business', 'Sci/Tech']
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=label_names))

# Confusion Matrix
print("\n9. Generating visualizations...")
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=label_names, yticklabels=label_names)
plt.title('Confusion Matrix - BERT News Classifier', fontsize=14, fontweight='bold')
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.tight_layout()
plt.savefig('../results/confusion_matrix.png', dpi=300, bbox_inches='tight')
print("Saved: confusion_matrix.png")

# Metrics visualization
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Accuracy and F1 scores
metrics = ['Accuracy', 'F1-Macro', 'F1-Weighted']
scores = [accuracy, f1_macro, f1_weighted]
colors = ['#3498db', '#2ecc71', '#9b59b6']

axes[0].bar(metrics, scores, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
axes[0].set_ylim([0, 1])
axes[0].set_ylabel('Score', fontsize=12)
axes[0].set_title('Model Performance Metrics', fontsize=14, fontweight='bold')
axes[0].grid(axis='y', alpha=0.3)
for i, (m, s) in enumerate(zip(metrics, scores)):
    axes[0].text(i, s + 0.02, f'{s:.3f}', ha='center', fontsize=11, fontweight='bold')

# Per-class F1 scores
per_class_f1 = f1_score(y_true, y_pred, average=None)
axes[1].bar(range(len(label_names)), per_class_f1, color='#e74c3c', alpha=0.8, 
            edgecolor='black', linewidth=1.5)
axes[1].set_xticks(range(len(label_names)))
axes[1].set_xticklabels(label_names, rotation=45, ha='right')
axes[1].set_ylabel('F1-Score', fontsize=12)
axes[1].set_title('F1-Score by Category', fontsize=14, fontweight='bold')
axes[1].set_ylim([0, 1])
axes[1].grid(axis='y', alpha=0.3)
for i, score in enumerate(per_class_f1):
    axes[1].text(i, score + 0.02, f'{score:.3f}', ha='center', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig('../results/performance_metrics.png', dpi=300, bbox_inches='tight')
print("Saved: performance_metrics.png")

# Sample predictions
print("\n10. Sample Predictions:")
sample_indices = [0, 10, 20, 30]
for idx in sample_indices:
    text = test_data[idx]['text']
    true_label = label_names[test_data[idx]['label']]
    pred_label = label_names[y_pred[idx]]
    print(f"\nText: {text[:100]}...")
    print(f"True Label: {true_label}")
    print(f"Predicted Label: {pred_label}")
    print(f"Correct: {'✓' if true_label == pred_label else '✗'}")

# Save results to file
results_file = '../results/evaluation_results.txt'
with open(results_file, 'w') as f:
    f.write("BERT News Topic Classifier - Evaluation Results\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"Dataset: AG News\n")
    f.write(f"Model: {model_name}\n")
    f.write(f"Test Samples: {len(test_data)}\n\n")
    f.write(f"Accuracy: {accuracy:.4f}\n")
    f.write(f"F1-Score (Macro): {f1_macro:.4f}\n")
    f.write(f"F1-Score (Weighted): {f1_weighted:.4f}\n\n")
    f.write("Classification Report:\n")
    f.write(classification_report(y_true, y_pred, target_names=label_names))
    f.write("\n" + "=" * 60 + "\n")

print(f"\nResults saved to: {results_file}")
print("\n" + "=" * 60)
print("Training and evaluation complete!")
print("=" * 60)
