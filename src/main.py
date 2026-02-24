import threading
import os

from src.listeners.MLListener import MLListener
from src.listeners.PreprocessingListener import PreProcessingListener
from src.producer.DataProducer import DataProducer
from src.producer.KafkaProducer import KafkaProducer

if __name__ == "__main__":

    kafka_producer = KafkaProducer()

    listeners = [
        PreProcessingListener(kafka_producer),
        PreProcessingListener(kafka_producer),
        MLListener(kafka_producer)
    ]
    data_producer = DataProducer(kafka_producer)

    current_working_dir = os.getcwd()
    print(f"Current working dir: {current_working_dir}")

    file_path = os.path.join(current_working_dir, "train_essays.parquet")

    threading.Thread(
        target=data_producer.run,
        args=(file_path,),
        daemon=True
    ).start()

    for listener in listeners:
        threading.Thread(
            target=listener.listen,
            daemon=True
        ).start()

    while True:
        pass