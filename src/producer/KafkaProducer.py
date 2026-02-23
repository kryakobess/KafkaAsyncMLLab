import json

from confluent_kafka import Producer
from src.config import KAFKA_BOOTSTRAP_SERVERS

class KafkaProducer:
    def __init__(self):
        self.producer = Producer({
            "bootstrap.servers": KAFKA_BOOTSTRAP_SERVERS
        })

    def send(self, topic: str, payload: dict):
        self.producer.produce(
            topic = topic,
            value= json.dumps(payload).encode(),
            on_delivery=self.delivery_logging_interceptor
        )
        self.producer.poll(0)

    @staticmethod
    def delivery_logging_interceptor(err, msg):
        if err:
            print("Error on delivery:", {err})
        else:
            print(f"Message has been delivered to {msg.topic()}")