from datetime import datetime
from typing import List, Dict, Any

from src.listeners.AbstractListener import AbstractListener
from src.config import ML_METRICS_TOPIC_NAME


class MLMetricsListener(AbstractListener):

    def __init__(self):
        super().__init__(
            topic=ML_METRICS_TOPIC_NAME,
            group_id="ml-metrics-dashboard"
        )
        self.metrics_history = []

    def handle(self, payload: dict):
        print(f"Received metrics: {payload}")

        if 'received_at' not in payload:
            payload['received_at'] = datetime.now().isoformat()

        self.metrics_history.append(payload)

    def get_latest_metrics(self) -> Dict[str, Any]:
        """
        Получить последние метрики
        """
        if self.metrics_history:
            return self.metrics_history[-1]
        return {}

    def get_metrics_history(self) -> List[Dict[str, Any]]:
        """
        Получить всю историю метрик
        """
        return self.metrics_history.copy()

    def clear_history(self):
        """
        Очистить историю метрик
        """
        self.metrics_history.clear()