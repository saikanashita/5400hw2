# DSAN5400 – Assignment 2 Discussion

## Problem 1

### (B) Prior Probabilities
I computed the priors based on the number of documents in each author’s folder:  
- Kennedy prior = 0.3529 (~35%)  
- Johnson prior = 0.6470 (~65%)  

Since Johnson has more documents, if I only had the priors, I would always guess **Johnson** for an unlabeled paper.

---

### (C) Exploring the Data
After building the DataFrame, I observed the following:  
- Kennedy’s speeches make up about 35% of the dataset, Johnson’s about 65%.  
- Kennedy’s speeches appear somewhat shorter on average.  
- Johnson tends to repeat certain common political terms, while Kennedy uses more distinctive rhetorical flourishes.  
- Kennedy’s works often begin with formal addresses, while Johnson’s sometimes end with calls to action.  

These differences suggest style and vocabulary help distinguish between the two.

---

### (E) Priors, Likelihoods, and Alpha
- Priors: Kennedy = 0.3529, Johnson = 0.6470  
- Likelihood matrix shape = (2 × 22,961), where rows = authors and columns = vocabulary size  
- Varying α (smoothing parameter):  
  - Small α values (<1) make the model sensitive to rare words and can cause zero probabilities.  
  - Larger α values (>1) smooth the distribution, preventing overconfidence in rare words but reducing sensitivity to author-specific vocabulary.  

---

### (F) Predictions on Unlabeled Data
Using my custom Naive Bayes classifier, the unlabeled speeches were predicted as:  
- Document 0 → Kennedy  
- Document 1 → Kennedy  
- Document 2 → Kennedy  
- Document 3 → Johnson  
- Document 4 → Kennedy  
- Document 5 → Kennedy  
- Document 6 → Kennedy  
- Document 7 → Johnson  
- Document 8 → Johnson  
- Document 9 → Kennedy  

---

## Problem 2 – Scikit-learn Naive Bayes

### (A) Comparison
I implemented Naive Bayes with `MultinomialNB` from scikit-learn.  

- Custom NB achieved Accuracy = 1.0, F1 = 1.0  
- Sklearn NB achieved Accuracy = 0.9804, F1 = 0.9783  
- Predictions on unlabeled speeches were very similar across both methods.  

The small differences likely come from sklearn’s default smoothing and tokenization, but overall the results match closely, confirming that my manual NB implementation is correct.

---

## Problem 3 – Model Evaluation

### (A) Accuracy and F1
- Custom NB: Accuracy = 1.0, F1 = 1.0  
- Sklearn NB: Accuracy = 0.9804, F1 = 0.9783  

Both models perform very well, with the custom implementation achieving perfect classification on the training data.

---

### (B) Confusion Matrices
I generated confusion matrices for both classifiers and saved them.  

- **Custom NB confusion matrix**: shows perfect classification (no errors).  
- **Sklearn NB confusion matrix**: nearly perfect, with a few Johnson speeches misclassified as Kennedy, explaining the slight drop in Accuracy/F1.  

Both classifiers effectively separate the two authors, with sklearn slightly less precise.
