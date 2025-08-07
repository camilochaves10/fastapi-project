import joblib
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

#Load some categories of newsgroup dataset
categories = ["soc.religion.christian",
    "talk.religion.misc",
    "comp.sys.mac.hardware",
    "sci.crypt",]

newsgroups_training = fetch_20newsgroups(subset = 'train', categories = categories, random_state=0)

newsgroups_testing = fetch_20newsgroups(subset = 'test', categories=categories, random_state=0 )

#make the pipeline
model = pipeline(
    TfidfVectorizer(),
    MultinomialNB(),
)

#train model

model.fit(newsgroups_training.data, newsgroups_training.target)

#Serialize model and target names
model_file = 'newsgroup_model.joblib'
model_targets_tuple = (model, newsgroups_training.target_names)
joblib.dump(model_targets_tuple, model_file)


