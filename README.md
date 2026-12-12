# NLP Tasks

Two text classification projects: a recurrent neural network for tweet sentiment, and classical ensemble models for spam detection.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)

## 1. Tweet Sentiment Analysis with an RNN (`NLP_Task_1.ipynb`)

Classifies airline tweets as **positive, neutral or negative** using the [Twitter US Airline Sentiment](https://www.kaggle.com/crowdflower/twitter-airline-sentiment) dataset.

- Tokenization, integer sequences and padding with Keras
- Embedding layer + SimpleRNN model built in TensorFlow/Keras
- Training/validation accuracy and loss curves, and predictions on new tweets
- **Test accuracy: 74.6%**

## 2. Spam Email Classification (`AML_Spam_Email_Classification.ipynb`)

Spam vs. ham classification with NLTK preprocessing, TF-IDF features and ensemble models (Random Forest, Bagged Decision Trees, XGBoost, Stacking). The best model, the stacking classifier, reaches **98.6% accuracy**. The full write-up is in the [AML repository](https://github.com/MZN-57/AML).

## How to run

Open the notebooks in Jupyter or Google Colab, download the datasets linked above and run the cells in order.

## Tech stack

Python · TensorFlow/Keras · scikit-learn · XGBoost · NLTK · Pandas · Matplotlib
