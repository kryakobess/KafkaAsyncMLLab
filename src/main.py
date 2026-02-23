import threading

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

    threading.Thread(
        target=data_producer.run,
        args=("../train_essays.parquet",),
        daemon=True
    ).start()

    for listener in listeners:
        threading.Thread(
            target=listener.listen,
            daemon=True
        ).start()

    while True:
        pass