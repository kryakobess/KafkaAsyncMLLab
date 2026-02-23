import random
import time
import pandas as pd
import fastparquet

from src.config import RAW_DATA_TOPIC_NAME
from src.producer.KafkaProducer import KafkaProducer


class DataProducer:

    def __init__(self, producer: KafkaProducer):
        self.producer = producer

    def run(self, data_path: str):
        df = pd.read_parquet(data_path)
        try:
            for _, row in df.iterrows():
                row_dict = row.where(pd.notnull(row), None).to_dict()

                print(f"Sending row: {row_dict} to topic {RAW_DATA_TOPIC_NAME}")
                self.producer.send(
                    topic=RAW_DATA_TOPIC_NAME,
                    payload=row_dict
                )
                time.sleep(random.uniform(0.1, 3))
        except Exception as e:
            print(f"Error during file reading '{data_path}': {e}")