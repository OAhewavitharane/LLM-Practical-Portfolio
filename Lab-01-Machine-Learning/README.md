# Lab 01: Sentiment analysis using traditional machine learning

## Laboratory session

Lab 01, text preprocessing, Bag of Words, TF-IDF and machine learning.

I cleaned short review sentences, turned them into word counts and TF-IDF weights, and trained two models on each to tell positive reviews from negative ones. All the code and outputs are in [Lab01_Sentiment_Analysis.ipynb](notebook/Lab01_Sentiment_Analysis.ipynb).

## Objective

Practise the basic NLP steps on a real dataset: preprocess the text, explore it, build Bag of Words and TF-IDF representations, train classifiers and measure how well they work.

### Dataset

[Sentiment Labelled Sentences](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences) from the UCI Machine Learning Repository. It has 3,000 one-sentence reviews: 1,000 each from Amazon, IMDb and Yelp, each labelled 1 (positive) or 0 (negative), with 500 of each label per source. The three files are in `data/`.

The dataset is licensed under CC BY 4.0. It comes from: D. Kotzias, M. Denil, N. de Freitas and P. Smyth, "From Group to Individual Labels Using Deep Features", KDD 2015.

## Tasks and implementation

### Setup

I first ran the notebook in VS Code on Python 3.14.6. When I added the TF-IDF cells, VS Code wouldn't open, so I ran the whole notebook again from the start in Jupyter Notebook in the browser, on Python 3.13.9. The Bag of Words results came out exactly the same. The libraries are pandas, NLTK, scikit-learn, Matplotlib and Seaborn, installed with `%pip` in the first cell. The notebook reads the data from `../data/`, so it has to run from the `notebook` folder, which is what VS Code and Jupyter both do by default.

### Task 1: load the dataset

Each file is tab-separated, so I read them with `pd.read_csv(..., sep="\t", names=["review", "sentiment"], quoting=3)` and joined them with `pd.concat()`.

Without `quoting=3`, IMDb loaded only 748 rows (see observation 1).

### Task 2: preprocess the text

All the cleaning goes into a new `clean_text` column, so the original `review` column stays untouched:

- lowercase with `.str.lower()`
- replace everything except letters, digits and spaces with a space, using `re.sub(r"[^a-zA-Z0-9\s]", " ", text)`
- remove extra spaces with `" ".join(text.split())`

The first 10 rows of `review` and `clean_text` are shown side by side to compare them.

### Task 3: explore the text

I showed examples of positive reviews (`sentiment == 1`) and negative reviews (`sentiment == 0`), then counted words with `Counter`, for all reviews and for each label. The top words were the same filler words on both sides, so I removed NLTK's English stopwords and counted again. A Seaborn bar chart shows the top 10 words for each label.

### Task 4: split the dataset

`train_test_split` with `test_size=0.2` and `random_state=42`, so the split is the same every time I run it.

### Task 5: Bag of Words and TF-IDF

`CountVectorizer` turns each review into a count of every word in the vocabulary. I fitted it on the training set only and then used it to transform the test set, so words that appear only in the test set don't end up in the vocabulary.

The lab's topic is TF-IDF, so I also made a TF-IDF version with `TfidfVectorizer`, fitted the same way. TF-IDF multiplies each word's count in a review by its inverse document frequency (idf), which is lower for words that appear in many reviews, and then scales each review's vector to length 1. So "the" (idf 1.82) counts for much less than "terrible" (idf 5.65). I printed the weights of the first training review to see this.

### Task 6: train the models

The lab sheet says "SVM, Logistic Regression etc.", so I trained both: `LogisticRegression(max_iter=1000)` and `LinearSVC()`, first on the Bag of Words counts and then on the TF-IDF weights, which makes four models.

### Task 7: evaluate

Accuracy, precision, recall and F1 from `sklearn.metrics`. For the Bag of Words Logistic Regression I also drew a confusion matrix as a Seaborn heatmap. At the end, a pandas table puts all four models side by side on the same 600 test reviews.

### Task 8: test new sentences

A new sentence goes through the same cleaning steps, then `bow_convertor.transform()`, then `model.predict()`. I tested one sentence of my own, then five more, including two with "not". Then I ran the same six sentences through the TF-IDF Logistic Regression model.

## Results and evidence

### Data

| Source | Reviews | Positive | Negative |
|---|---:|---:|---:|
| Amazon | 1,000 | 500 | 500 |
| IMDb | 1,000 | 500 | 500 |
| Yelp | 1,000 | 500 | 500 |
| **Total** | **3,000** | **1,500** | **1,500** |

The split gave 2,400 training and 600 test reviews, and the vocabulary has 4,512 words, the same for Bag of Words and TF-IDF.

![loading the three files](screenshots/01a-load-dataset.png)

![IMDb check: 1000 reviews, 500 of each label](screenshots/01b-imdb-check.png)

Preprocessing, step by step:

![lowercase and removing punctuation](screenshots/02a-preprocessing-compare.png)

![removing extra spaces and comparing original and clean text](screenshots/02b-preprocessing-compare.png)

### Exploring the text

Positive and negative examples:

![positive and negative examples](screenshots/03a-positive-negative-examples.png)

Most common words with stopwords still in. Both lists are almost the same:

![top words with stopwords](screenshots/03b-top-words-with-stopwords.png)

After removing NLTK's stopwords:

![top words without stopwords](screenshots/04-top-words-stopwords.png)

![top words chart](screenshots/05-top-words-chart.png)

![Bag of Words shapes](screenshots/06-split-and-bow.png)

### Model results

| Features | Model | Accuracy | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| Bag of Words | Logistic Regression | 82.33% | 82.61% | 82.06% | 82.33% |
| Bag of Words | Linear SVM | 82.00% | 81.43% | 83.06% | 82.24% |
| TF-IDF | Logistic Regression | 83.17% | 83.56% | 82.72% | 83.14% |
| TF-IDF | Linear SVM | 83.00% | 82.41% | 84.05% | 83.22% |

![Logistic Regression scores](screenshots/07-logistic-regression-scores.png)

![SVM scores](screenshots/08-svm-scores.png)

The Logistic Regression confusion matrix: 494 of the 600 test reviews are right. 52 negative reviews were called positive, and 54 positive reviews were called negative.

![confusion matrix](screenshots/09-confusion-matrix.png)

### TF-IDF

The weights for the first training review, "obviously they have a terrible customer service so you get what you pay for", with the idf of "the" and "terrible":

![TF-IDF weights of one review](screenshots/11-tfidf-weights.png)

All four models on the same test reviews:

![Bag of Words and TF-IDF comparison](screenshots/12-tfidf-comparison.png)

### New sentences

| Sentence | Bag of Words | TF-IDF | Correct? |
|---|---|---|---|
| I am happy with this product and it is really good | Positive | Positive | Yes |
| The food was cold and the service was terrible | Negative | Negative | Yes |
| The battery died after two days | Negative | Negative | Yes |
| This phone is not good | Negative | Negative | Yes |
| This movie was not bad | Negative | Negative | No |
| Not bad at all, I would buy it again | Negative | Negative | No |

Both use Logistic Regression.

![new sentence tests](screenshots/10-new-sentence-tests.png)

![new sentence tests with TF-IDF](screenshots/13-tfidf-new-sentences.png)

## Observations

1. The IMDb file loaded wrong at first. `read_csv` returned 748 rows, but the file has 1,000 lines. Some reviews contain a `"`, and pandas took it as the start of a quoted field, so it joined many lines into one row. One "review" was 7,944 characters long, with dozens of reviews and their labels inside it. `quoting=3` tells pandas to treat `"` as an ordinary character, and then all 1,000 rows loaded with 500 of each label. Before the fix, with 2,748 rows (some of them broken), accuracy was 82.18%. After the fix, with all 3,000 reviews, it was 82.33%.
2. Counting words without removing stopwords showed nothing useful. The top 10 words for positive and negative reviews were nearly the same list: the, and, i, a, it, is.
3. After removing stopwords, the positive side had clear sentiment words: great (201), good (177), well and best. The negative side had only one, bad (100). The rest, like movie, phone, food and place, appear on both sides, because they describe what is being reviewed, not how the reviewer felt.
4. NLTK's stopword list includes "not" and "no". Negative reviews often use them, so removing stopwords for the word counts hid part of what makes a review negative. The models still saw these words, because `CountVectorizer` keeps all words by default.
5. Logistic Regression and the SVM scored almost the same. The SVM found a few more positive reviews (higher recall) but also called more negative reviews positive (lower precision). With 600 test reviews, the 0.33-point gap in accuracy is 2 reviews, so I wouldn't call either model better.
6. The model can't handle "not bad". It called "This movie was not bad" and "Not bad at all, I would buy it again" negative. Bag of Words counts words and ignores their order, so "not bad" is just "not" plus "bad", and both words mostly appear in negative reviews. "This phone is not good" was right, but for the same reason: "not" pushed it towards negative.
7. "The battery died after two days" was predicted negative although it has no word like "bad" or "terrible". The model learned from the training data that words like "died" lean negative.
8. TF-IDF did a little better than Bag of Words. Logistic Regression went from 82.33% to 83.17%, which is 5 more of the 600 test reviews right (499 instead of 494), and the SVM went from 82.00% to 83.00%, 6 more. Precision and recall both went up. As with observation 5, the gap is only a handful of reviews.
9. In the first review the highest TF-IDF weight went to "you" (0.416), not "terrible" (0.305), because "you" appears twice ("so you get what you pay for"). TF-IDF says how much a word stands out in a review compared with the other reviews, not whether it is positive or negative. The model learns that from the labels.
10. TF-IDF still got both "not bad" sentences wrong. It changes how much each word counts, but like Bag of Words it ignores word order, so "not bad" is still "not" plus "bad".

## Learning outcomes

- I can load tab-separated text files with pandas and check that the row counts and labels are what I expect. The IMDb bug showed me to compare the loaded count with the file before training anything.
- I can clean text with lowercase, a regular expression and whitespace removal, and keep the original next to the cleaned version.
- I can explore text with word counts, and I learned that stopwords have to be removed before the counts say anything about sentiment.
- I understand Bag of Words: each review becomes a vector of word counts, and the vectorizer is fitted on training data only.
- I understand TF-IDF: each count is multiplied by the word's idf, so words found in almost every review count for less. On this data it gave about one point more accuracy than plain counts.
- I can train Logistic Regression and an SVM with scikit-learn and compare them with accuracy, precision, recall, F1 and a confusion matrix.
- Testing my own sentences showed the main limit of Bag of Words and TF-IDF: both ignore word order, so negation like "not bad" goes wrong.
