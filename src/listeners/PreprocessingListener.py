import math
from datetime import datetime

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

        preprocessed_data = self.preprocess_trip_data(payload)
        if preprocessed_data is not None:
            self.producer.send(PREPROCESSED_DATA_TOPIC_NAME, preprocessed_data)

        print(f"Message {payload} has been preprocessed successfully")

    @staticmethod
    def preprocess_trip_data(payload: dict) -> dict | None:
        required_fields = [
            'tpep_pickup_datetime',
            'tpep_dropoff_datetime',
            'trip_distance',
            'pickup_longitude',
            'pickup_latitude',
            'dropoff_longitude',
            'dropoff_latitude'
        ]

        for field in required_fields:
            if field not in payload:
                print(f"Field {field} is not present, skipping message processing")
                return None

        pickup_time = datetime.strptime(
            payload['tpep_pickup_datetime'],
            '%Y-%m-%d %H:%M:%S'
        )
        dropoff_time = datetime.strptime(
            payload['tpep_dropoff_datetime'],
            '%Y-%m-%d %H:%M:%S'
        )

        trip_duration = (dropoff_time - pickup_time).total_seconds()

        if trip_duration <= 0:
            print(f"Inappropriate trip duration: {trip_duration} sec, skipping preprocessing")
            return None

        pickup_lon = float(payload['pickup_longitude'])
        pickup_lat = float(payload['pickup_latitude'])
        dropoff_lon = float(payload['dropoff_longitude'])
        dropoff_lat = float(payload['dropoff_latitude'])

        if not (-180 <= pickup_lon <= 180 and -90 <= pickup_lat <= 90):
            print(f"Invalid pickup coordinates: {pickup_lon}, {pickup_lat}")
            return None
        if not (-180 <= dropoff_lon <= 180 and -90 <= dropoff_lat <= 90):
            print(f"Invalid dropoff coordinates: {dropoff_lon}, {dropoff_lat}")
            return None

        lat_diff = dropoff_lat - pickup_lat
        lon_diff = dropoff_lon - pickup_lon
        straight_distance = math.sqrt(lat_diff ** 2 + lon_diff ** 2)

        trip_distance = float(payload['trip_distance'])
        if trip_distance < 0:
            print(f"Negative value of trip distance: {trip_distance}")
            return None

        hour_of_day = pickup_time.hour
        day_of_week = pickup_time.weekday()  # 0 = понедельник, 6 = воскресенье
        year = pickup_time.year
        month = pickup_time.month
        is_weekend = 1 if day_of_week >= 5 else 0

        preprocessed_data = {
            'trip_duration_seconds': trip_duration,
            'hour_of_day': hour_of_day,
            'day_of_week': day_of_week,
            'month': month,
            'year': year,
            'is_weekend': is_weekend,

            'trip_distance': trip_distance,
            'straight_line_distance': round(straight_distance, 6),
            'distance_ratio': round(trip_distance / max(straight_distance, 0.0001), 4),

            'pickup_longitude': round(pickup_lon, 6),
            'pickup_latitude': round(pickup_lat, 6),
            'dropoff_longitude': round(dropoff_lon, 6),
            'dropoff_latitude': round(dropoff_lat, 6)
        }

        return preprocessed_data
