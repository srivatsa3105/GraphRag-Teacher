#!/usr/bin/env python3
"""Configuration settings for the RL-GNN AI Tutor system."""

# Neo4j connection
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "password123"

# Model parameters
EMBEDDING_DIM = 128
GNN_HIDDEN_DIM = 256
GNN_NUM_LAYERS = 2
LEARNING_RATE = 0.001

# RL parameters
REPLAY_BUFFER_SIZE = 10000
BATCH_SIZE = 32
GAMMA = 0.95  # Discount factor
EPSILON_START = 1.0
EPSILON_END = 0.01
EPSILON_DECAY = 0.995
TARGET_UPDATE_FREQ = 100

# Feedback parameters
FEEDBACK_WINDOW = 5  # Number of recent interactions to consider
COMPREHENSION_THRESHOLD = 0.7  # Minimum comprehension score

# Training
NUM_EPISODES = 50
MAX_STEPS_PER_EPISODE = 20