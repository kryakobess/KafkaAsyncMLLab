import os
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from datetime import datetime
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from src.config import PREPROCESSED_DATA_TOPIC_NAME, BATCH_THRESHOLD, TIME_THRESHOLD_MINUTES, ML_METRICS_TOPIC_NAME
from src.listeners.AbstractListener import AbstractListener
from src.producer.KafkaProducer import KafkaProducer
from src.util.MetricUtils import get_metrics_for_binary_classifier

class MLListener(AbstractListener):

    MODEL_DIRECTORY = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/resources/models"
    LATEST_MODEL_PATH = MODEL_DIRECTORY + "/latest_model.pkl"

    def __init__(self, producer : KafkaProducer):
        super().__init__(
            topic = PREPROCESSED_DATA_TOPIC_NAME,
            group_id="machine-learning"
        )
        os.makedirs(MLListener.MODEL_DIRECTORY, exist_ok=True)
        self.producer = producer
        self.waiting_for_processing = []
        self.X_test = []
        self.y_test = []
        self.batch_threshold = int(BATCH_THRESHOLD)
        self.time_threshold = int(TIME_THRESHOLD_MINUTES)
        self.last_train_time = None

        self.w2v : Word2Vec = None
        self.model : xgb.XGBClassifier = None
        self._init_models()

    def handle(self, payload: dict):
        print(f"Processing message for models fitting: {payload}")

        self.waiting_for_processing.append(payload)

        if self.should_train():
            self.train_and_test()

    def should_train(self) -> bool:
        time_passed = (self.last_train_time is not None
                       and (datetime.now() - self.last_train_time).seconds // 60 > self.time_threshold)
        batch_ready = len(self.waiting_for_processing) > self.batch_threshold

        has_all_classes = False
        if len(self.waiting_for_processing) > 0:
            classes = [item.get('generated') for item in self.waiting_for_processing]
            unique_classes = set(classes)
            has_all_classes = len(unique_classes) > 1

        return (time_passed or batch_ready) and has_all_classes

    def train_and_test(self):
        print(f"Start training models at {datetime.now()}, size of batch: {len(self.waiting_for_processing)}")
        train_data = self.waiting_for_processing.copy()
        self.waiting_for_processing.clear()

        X_train, X_test, y_train, y_test = self._get_train_test_data(train_data)
        try:
            self.model.fit(X_train, y_train, xgb_model=self.model.get_booster())
        except:
            print("First training - fitting new model")
            self.model.fit(X_train, y_train)

        self.last_train_time = datetime.now()

        self._save_model()

        print(f"End of models training at {self.last_train_time}")

        self.X_test.extend(X_test)
        self.y_test.extend(y_test)
        test_metrics = get_metrics_for_binary_classifier(self.y_test, self.model.predict(self.X_test))
        train_metrics = get_metrics_for_binary_classifier(y_train, self.model.predict(X_train))

        self._send_metrics(train_metrics, test_metrics)


    def _get_train_test_data(self, train_data):
        df = pd.DataFrame(train_data)
        y = df['generated']
        X = df.drop('generated', axis=1)

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state=42)

        tokenized_texts = X_train['tokenized_text']
        if len(self.w2v.wv) == 0:
            self.w2v.build_vocab(tokenized_texts)
        else:
            self.w2v.build_vocab(tokenized_texts, update=True)

        self.w2v.train(tokenized_texts, total_examples=self.w2v.corpus_count, epochs=self.w2v.epochs)

        vectorizer = TfidfVectorizer(vocabulary=self.w2v.wv.index_to_key)
        vectorizer.fit(X_train['text'])

        X_train = np.array([self.text_to_vector_tfidf(vectorizer, text) for text in X_train['text']])
        X_test = np.array([self.text_to_vector_tfidf(vectorizer, text) for text in X_test['text']])

        return X_train, X_test, y_train, y_test

    def text_to_vector_tfidf(self, tfidf: TfidfVectorizer, text: str):
        words = text.split()
        tfidf_scores = tfidf.transform([text]).toarray()[0]

        vector = np.zeros(self.w2v.vector_size)
        total_weight = 0

        for word in set(words):
            if word in self.w2v.wv:
                weight = tfidf_scores[tfidf.vocabulary_[word]]
                vector += weight * self.w2v.wv[word]
                total_weight += weight

        if total_weight > 0:
            return vector / total_weight
        return vector

    def _init_models(self):
        if os.path.exists(MLListener.LATEST_MODEL_PATH):
            try:
                print(f"Loading model from {MLListener.LATEST_MODEL_PATH}")

                model_state = joblib.load(MLListener.LATEST_MODEL_PATH)
                self.model = model_state['model']
                self.w2v = model_state['w2v_model']

                print(f"Model successfully downloaded")
            except Exception as e:
                print("Error during model loading:", e)
        else:
            self.model = xgb.XGBClassifier(
                booster='gbtree',
                n_estimators=100,
                max_depth=6,
                #min_child_weight=5,
                #scale_pos_weight=sum(y_train == 0) / max(sum(y_train == 1), 1),
                random_state=42,
                gamma=0.3,
                #reg_alpha=1.0,
                reg_lambda=2.0,
                #learning_rate=0.05,
                verbosity=1,
                n_jobs=-1,
            )
            self.w2v = Word2Vec(
                vector_size=250,
                window=5,
                min_count=2,
                workers=4,
                sg=0  # 1 = skip-gram, 0 = CBOW
            )

    def _save_model(self):
        model_state = {
            'model': self.model,
            'w2v_model': self.w2v,
            'last_training': self.last_train_time,
        }

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        model_path = MLListener.MODEL_DIRECTORY + f"/model_{timestamp}.pkl"

        joblib.dump(model_state, model_path)

        if os.path.exists(MLListener.LATEST_MODEL_PATH):
            os.remove(MLListener.LATEST_MODEL_PATH)
        os.symlink(os.path.basename(model_path), MLListener.LATEST_MODEL_PATH)

    def _send_metrics(self, train_metrics, test_metrics):
        message = {
            "train_metrics": train_metrics,
            "test_metrics": test_metrics,
            "timestamp": self.last_train_time.isoformat()
        }
        print(f"Sending message to {ML_METRICS_TOPIC_NAME} topic: {message}")
        self.producer.send(ML_METRICS_TOPIC_NAME, message)

