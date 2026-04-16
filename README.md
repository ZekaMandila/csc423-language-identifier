# CSC423 NLP Term Project
## Language Identification System — Kenya

### Languages Supported
- 🇬🇧 English
- 🇰🇪 Swahili  
- 🌆 Sheng
- 🌿 Luhya

### Project Structure
```
lang_id/
├── data/
│   ├── dataset.csv              # Raw labelled dataset (121 samples)
│   └── processed_dataset.csv   # Preprocessed dataset
├── models/
│   ├── best_model.pkl           # Best trained model (Naive Bayes)
│   ├── Naive_Bayes.pkl
│   ├── Logistic_Regression.pkl
│   ├── SVM_LinearSVC.pkl
│   ├── Decision_Tree.pkl
│   └── metrics.json             # Model performance metrics
├── plots/
│   ├── language_distribution.png
│   ├── model_comparison.png
│   └── cm_*.png                 # Confusion matrices
├── app/
│   └── app.py                   # Streamlit web app
├── report/
│   └── CSC423_NLP_Project_Report.docx
├── train_models.py              # Full ML pipeline
├── requirements.txt
└── README.md
```

### How to Run

**1. Install dependencies:**
```bash
pip install -r requirements.txt
```

**2. Train models (already done — skip if models/ exists):**
```bash
python train_models.py
```

**3. Launch the web app:**
```bash
streamlit run app/app.py
```

### Results Summary
| Model | Accuracy | F1-Score |
|-------|----------|----------|
| Naive Bayes | 92% | 92% |
| Logistic Regression | 92% | 92% |
| SVM (LinearSVC) | 92% | 92% |
| Decision Tree | 64% | 64% |
