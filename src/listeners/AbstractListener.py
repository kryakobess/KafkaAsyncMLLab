import traceback

from src.config import LISTENER_TIMEOUT_SECONDS, KAFKA_BOOTSTRAP_SERVERS
from confluent_kafka import Consumer
import json
from abc import abstractmethod, ABC


class AbstractListener(ABC):

    def __init__(self, topic: str, group_id: str):
        self.consumer = Consumer({
            "bootstrap.servers": KAFKA_BOOTSTRAP_SERVERS,
            "group.id": group_id,
            "auto.offset.reset": "earliest"
        })
        self.topic = topic
        self.consumer.subscribe([topic])

    def listen(self):
        print(f"{self.__class__.__name__}: started listening for {self.topic}")

        try:
            while True:
                try:
                    message = self.consumer.poll(float(LISTENER_TIMEOUT_SECONDS))
                    if message is None:
                        continue
                    if message.error():
                        print(f"{self.__class__.__name__}: Error while listening: {message.error()}")
                        continue

                    self.handle(json.loads(message.value().decode()))

                except Exception as ex:
                    print(f"{self.__class__.__name__}: Exception while listening:", ex)
                    traceback.print_exc()
        finally:
            self.consumer.close()

    @abstractmethod
    def handle(self, payload: dict):
        pass