# Task 1: News Topic Classifier Using BERT

## Objective
Fine-tune a transformer model (BERT) to classify news headlines into topic categories using the AG News Dataset from Hugging Face Datasets.

## Methodology / Approach

### Dataset
- **Source**: AG News Dataset (Available on Hugging Face Datasets)
- **Model**: bert-base-uncased

### Steps
1. **Data Preprocessing**
   - Load AG News Dataset from Hugging Face
   - Tokenize and preprocess the dataset using BERT tokenizer
   - Split data into training, validation, and test sets

2. **Model Fine-tuning**
   - Fine-tune the `bert-base-uncased` model using Hugging Face Transformers
   - Implement training loop with appropriate hyperparameters
   - Save checkpoints during training

3. **Evaluation**
   - Evaluate the model using accuracy and F1-score metrics
   - Generate classification report
   - Visualize confusion matrix and performance metrics

4. **Deployment**
   - Deploy the model using Streamlit or Gradio for live interaction
   - Create a user-friendly interface for text classification

## Skills Gained
- NLP using Transformers
- Transfer learning & fine-tuning
- Evaluation metrics for text classification
- Lightweight model deployment

## Repository Structure
```
Task1_News_Topic_Classifier/
├── README.md
├── requirements.txt
├── code/
│   └── (Jupyter Notebook / Python Script)
└── results/
    └── (Model outputs, visualizations, evaluation metrics)
```

## Key Results / Observations
*Results will be updated after model training and evaluation*

## Usage
1. Install dependencies: `pip install -r requirements.txt`
2. Run the notebook/script in the `code/` directory
3. Access the deployed application via Streamlit/Gradio
