import os
import joblib
import pandas as pd
from datetime import datetime

from src.config import PREPROCESSED_DATA_TOPIC_NAME, BATCH_THRESHOLD, TIME_THRESHOLD_MINUTES, ML_METRICS_TOPIC_NAME
from src.listeners.AbstractListener import AbstractListener
from src.producer.KafkaProducer import KafkaProducer
from src.util.MetricUtils import get_metrics_for_regressor
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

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
        self.batch_threshold = int(BATCH_THRESHOLD)
        self.time_threshold = int(TIME_THRESHOLD_MINUTES)
        self.last_train_time = None

        self.model : SGDRegressor = None
        self.scaler : StandardScaler = None
        self._init_model_and_scaler()


    def handle(self, payload: dict):
        print(f"Processing message for models fitting: {payload}")

        self.waiting_for_processing.append(payload)

        if self.should_train():
            self.train_and_test()


    def should_train(self) -> bool:
        time_passed = (self.last_train_time is not None
                       and (datetime.now() - self.last_train_time).seconds > self.time_threshold)
        batch_ready = len(self.waiting_for_processing) > self.batch_threshold

        return (time_passed and len(self.waiting_for_processing) > 2) or batch_ready

    def train_and_test(self):
        print(f"Start training models at {datetime.now()}, size of batch: {len(self.waiting_for_processing)}")
        train_data = self.waiting_for_processing.copy()
        self.waiting_for_processing.clear()

        X_train, X_test, y_train, y_test = self._get_train_test_data(train_data)
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        self.model.partial_fit(X_train_scaled, y_train)
        self.last_train_time = datetime.now()

        test_metrics = get_metrics_for_regressor(y_test, self.model.predict(X_test_scaled))
        train_metrics = get_metrics_for_regressor(y_train, self.model.predict(X_train_scaled))
        features = X_train.columns.tolist()

        self._save_model()
        self._send_metrics(train_metrics, test_metrics, features)

        print(f"End of models training at {self.last_train_time}")

    @staticmethod
    def _get_train_test_data(train_data):
        df = pd.DataFrame(train_data)
        y = df['trip_duration_seconds']
        X = df.drop('trip_duration_seconds', axis=1)

        return train_test_split(X, y, test_size = 0.3, random_state=42)

    def _init_model_and_scaler(self):
        if os.path.exists(MLListener.LATEST_MODEL_PATH):
            try:
                print(f"Loading model from {MLListener.LATEST_MODEL_PATH}")

                model_state = joblib.load(MLListener.LATEST_MODEL_PATH)
                self.model = model_state['model']
                if 'scaler' in model_state:
                    self.scaler = model_state['scaler']
                else:
                    self.scaler = StandardScaler()

                print(f"Model successfully downloaded")
            except Exception as e:
                print("Error during model loading:", e)
        else:
            self.model = SGDRegressor(
                loss='squared_error',
                penalty='l2',
                alpha=0.0001,
                learning_rate='adaptive',
                max_iter=1000,
                warm_start=True,
                random_state=42
            )
            self.scaler = StandardScaler()

    def _save_model(self):
        model_state = {
            'model': self.model,
            'scaler': self.scaler,
            'last_training': self.last_train_time,
        }

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        model_path = MLListener.MODEL_DIRECTORY + f"/model_{timestamp}.pkl"

        joblib.dump(model_state, model_path)

        if os.path.exists(MLListener.LATEST_MODEL_PATH):
            os.remove(MLListener.LATEST_MODEL_PATH)
        os.symlink(os.path.basename(model_path), MLListener.LATEST_MODEL_PATH)

    def _send_metrics(self, train_metrics, test_metrics, features):
        coefs = None
        if hasattr(self.model, 'feature_importances_'):
            coefs = self.model.feature_importances_
        elif hasattr(self.model, 'coef_'):
            coefs = self.model.coef_
        message = {
            "train_metrics": train_metrics,
            "test_metrics": test_metrics,
            "feature_names": features,
            "coef": coefs.tolist(),
            "timestamp": self.last_train_time.isoformat()
        }
        print(f"Sending message to {ML_METRICS_TOPIC_NAME} topic: {message}")
        self.producer.send(ML_METRICS_TOPIC_NAME, message)

