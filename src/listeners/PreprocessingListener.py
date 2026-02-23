from gensim.utils import simple_preprocess
import re

from src.config import RAW_DATA_TOPIC_NAME, PREPROCESSED_DATA_TOPIC_NAME
from src.listeners.AbstractListener import AbstractListener
from src.producer.KafkaProducer import KafkaProducer


class PreProcessingListener(AbstractListener):

    def __init__(self, producer : KafkaProducer):
        super().__init__(
            topic=RAW_DATA_TOPIC_NAME,
            group_id="preprocessing-group"
        )
        self.producer = producer

    def handle(self, payload: dict):
        print(f"Processing message for data preprocessing: {payload}")

        text = self.clean_text(payload['text'])
        generated = payload['generated']

        preprocessed_data = simple_preprocess(text, min_len=2, max_len=15)

        message = {
            'text': text,
            'tokenized_text': preprocessed_data,
            'generated': generated
        }
        if preprocessed_data is not None:
            self.producer.send(PREPROCESSED_DATA_TOPIC_NAME, message)

        print(f"Message {payload} has been preprocessed successfully")

    @staticmethod
    def clean_text(text):
        text = re.sub(r'<[^>]+>', '', text)
        text = re.sub(r'\\[nrts]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'[^\w\s.,!?-]', '', text)

        return text.strip()

