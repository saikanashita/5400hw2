import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn import metrics
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer


def build_dataframe(folder):
    path = Path(folder)
    df_train = pd.DataFrame(columns=["author", "text"])
    df_test = pd.DataFrame(columns=["author", "text"])
    author_to_id_map = {"kennedy": 0, "johnson": 1}

    def make_df_from_dir(dir_name, df, labeled=True):
        for f in path.glob(f"./{dir_name}/*.txt"):
            with open(f, encoding="utf-8") as fp:
                text = fp.read()
                if labeled:
                    df = pd.concat(
                        [df, pd.DataFrame({"author": [dir_name], "text": [text]})],
                        ignore_index=True,
                    )
                else:  # unlabeled data
                    df = pd.concat(
                        [df, pd.DataFrame({"author": [-1], "text": [text]})],
                        ignore_index=True,
                    )
        return df

    for p in path.iterdir():
        if p.name in ("kennedy", "johnson"):
            df_train = make_df_from_dir(p.name, df_train, labeled=True)
        elif p.name == "unlabeled":
            df_test = make_df_from_dir(p.name, df_test, labeled=False)

    # Map labels for training set only
    df_train["author"] = df_train["author"].apply(lambda x: author_to_id_map.get(x, x))
    return df_train, df_test


def train_nb(df, alpha=0.1):
    vocabulary = {}
    index = 0
    for text in df["text"]:
        for word in text.lower().split():
            if word not in vocabulary:
                vocabulary[word] = index
                index += 1

    n_docs = df.shape[0]
    n_classes = df["author"].nunique()

    # Priors
    priors = np.zeros(n_classes)
    for c in range(n_classes):
        priors[c] = (df["author"] == c).sum() / n_docs

    # Bag-of-words matrix
    training_matrix = np.zeros((n_docs, len(vocabulary)))
    for i, text in enumerate(df["text"]):
        for word in text.lower().split():
            if word in vocabulary:
                training_matrix[i, vocabulary[word]] += 1

    # Word counts per class
    word_counts_per_class = np.zeros((n_classes, len(vocabulary)))
    for c in range(n_classes):
        class_docs = training_matrix[df["author"] == c]
        word_counts_per_class[c] = class_docs.sum(axis=0)

    # Likelihoods with Lidstone smoothing
    likelihoods = (word_counts_per_class + alpha) / (
        word_counts_per_class.sum(axis=1).reshape(-1, 1) + alpha * len(vocabulary)
    )

    return vocabulary, priors, likelihoods



def test(df, vocabulary, priors, likelihoods):
    """
    Predicts authors for each text in df using trained NB.
    """
    class_predictions = []
    for text in df["text"]:
        test_vector = np.zeros(len(vocabulary))
        for word in text.lower().split():
            if word in vocabulary:
                test_vector[vocabulary[word]] += 1

        log_probs = []
        for c in range(len(priors)):
            log_prob = np.log(priors[c])
            log_prob += (test_vector * np.log(likelihoods[c])).sum()
            log_probs.append(log_prob)

        yhat = np.argmax(log_probs)
        class_predictions.append(yhat)
    return np.array(class_predictions)


def sklearn_nb(training_df, test_df):
    """
    Naive Bayes classification using scikit-learn.
    """
    vectorizer = CountVectorizer()
    vectorizer.fit(training_df["text"])
    training_data = vectorizer.transform(training_df["text"])
    test_data = vectorizer.transform(test_df["text"])

    nb_classifier = MultinomialNB()
    nb_classifier.fit(training_data, training_df["author"])
    pred_nb = nb_classifier.predict(test_data)
    return pred_nb


def get_metrics(true, preds):
    """
    Compute accuracy, F1, and confusion matrix.
    """
    accuracy = metrics.accuracy_score(true, preds)
    f1_score = metrics.f1_score(true, preds, average="macro")
    conf_matrix = metrics.confusion_matrix(true, preds)
    return accuracy, f1_score, conf_matrix


def plot_confusion_matrix(conf_matrix_data, labels):
    """
    Pretty-print a confusion matrix.
    """
    plt.title("Confusion matrix")
    axis = sns.heatmap(conf_matrix_data, annot=True, fmt="d", cmap="Blues",
                       xticklabels=labels, yticklabels=labels)
    axis.set(xlabel="Predicted", ylabel="True")
    plt.show()
    return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Naive Bayes Algorithm")
    parser.add_argument(
        "-f", "--indir",
        default="/Users/nashitasyed/Downloads/5400HW2/assignment2/data",
        help="Data directory"
    )
    args = parser.parse_args()

    # Build data
    training_df, test_df = build_dataframe(args.indir)

    # Train custom NB
    vocabulary, priors, likelihoods = train_nb(training_df)
    print("Priors:", priors)
    print("Vocabulary size:", len(vocabulary))

    # Evaluate custom NB on training data
    train_preds = test(training_df, vocabulary, priors, likelihoods)
    acc, f1, conf = get_metrics(training_df["author"], train_preds)
    print("Custom NB - Accuracy:", acc, "F1:", f1)
    plot_confusion_matrix(conf, [0, 1])
    plt.savefig("conf_custom.jpg")   # saves instead of blocking
    plt.close()


    # Predict authors for unlabeled (custom NB)
    unlabeled_preds = test(test_df, vocabulary, priors, likelihoods)
    print("\nCustom NB predictions for unlabeled speeches:")
    for i, pred in enumerate(unlabeled_preds):
        author = "Kennedy" if pred == 0 else "Johnson"
        print(f"Document {i}: {author}")

    # Sklearn evaluation on training set
    sklearn_preds_train = sklearn_nb(training_df, training_df)
    acc_s, f1_s, conf_s = get_metrics(training_df["author"], sklearn_preds_train)
    print("\nSklearn NB - Accuracy:", acc_s, "F1:", f1_s)
    plot_confusion_matrix(conf_s, [0, 1])
    plt.savefig("conf_sklearn.jpg")
    plt.close()

    # Sklearn predictions for unlabeled
    sklearn_preds = sklearn_nb(training_df, test_df)
    print("\nSklearn NB predictions for unlabeled speeches:")
    for i, pred in enumerate(sklearn_preds):
        author = "Kennedy" if pred == 0 else "Johnson"
        print(f"Document {i}: {author}")
