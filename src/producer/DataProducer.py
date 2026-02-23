import csv
import random
import time

from src.config import RAW_DATA_TOPIC_NAME
from src.producer.KafkaProducer import KafkaProducer


class DataProducer:

    def __init__(self, producer: KafkaProducer):
        self.producer = producer

    def run(self, data_path: str):
        print(data_path)
        try:
            with open(data_path, newline="") as file:
                reader = csv.DictReader(file)

                for row in reader:
                    print(f"Sending row: {row} to to topic {RAW_DATA_TOPIC_NAME}")
                    self.producer.send(
                        topic=RAW_DATA_TOPIC_NAME,
                        payload=row
                    )
                    time.sleep(random.uniform(0.1, 3))
        except Exception as e:
            print(f"Error during file reading '{data_path}': {e}")