#!/bin/bash
echo "Waiting for Kafka to be ready..."
sleep 15

echo "Creating topics..."
kafka-topics --bootstrap-server kafka1:29092 --create --if-not-exists --topic raw.data --partitions 1 --replication-factor 2
kafka-topics --bootstrap-server kafka1:29092 --create --if-not-exists --topic preprocessed.data --partitions 2 --replication-factor 2
kafka-topics --bootstrap-server kafka1:29092 --create --if-not-exists --topic ml.metrics --partitions 1 --replication-factor 2

echo "Topics created successfully!"
