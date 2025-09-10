#!/usr/bin/env python3
"""Deep Q-Learning agent for learning path optimization."""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque
import random
import torch.nn.functional as F
from config import *


class DQN(nn.Module):
    """Deep Q-Network for action-value estimation."""
    
    def __init__(self, state_dim, action_dim):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(state_dim, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, action_dim)
        
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class ReplayBuffer:
    """Experience replay buffer for DQN."""
    
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*batch)
        return (torch.FloatTensor(state),
                torch.LongTensor(action),
                torch.FloatTensor(reward),
                torch.FloatTensor(next_state),
                torch.FloatTensor(done))
    
    def __len__(self):
        return len(self.buffer)


class RLAgent:
    """RL agent for concept selection and path optimization."""
    
    def __init__(self, state_dim, num_concepts):
        self.state_dim = state_dim
        self.num_concepts = num_concepts
        
        # Q-networks
        self.q_net = DQN(state_dim, num_concepts)
        self.target_net = DQN(state_dim, num_concepts)
        self.target_net.load_state_dict(self.q_net.state_dict())
        
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=LEARNING_RATE)
        self.replay_buffer = ReplayBuffer(REPLAY_BUFFER_SIZE)
        
        self.epsilon = EPSILON_START
        self.steps = 0
        
    def get_state(self, student_embedding, concept_embedding, progress):
        """Combine student state, current concept, and progress into state vector."""
        # Simple concatenation - can be improved
        state = torch.cat([
            student_embedding.flatten(),
            concept_embedding.flatten(),
            torch.tensor([progress])
        ])
        return state
    
    def select_action(self, state):
        """Epsilon-greedy action selection."""
        if random.random() < self.epsilon:
            return random.randint(0, self.num_concepts - 1)
        
        with torch.no_grad():
            q_values = self.q_net(state)
            return q_values.argmax().item()
    
    def update(self):
        """Update Q-network using experience replay."""
        if len(self.replay_buffer) < BATCH_SIZE:
            return
        
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(BATCH_SIZE)
        
        current_q = self.q_net(states).gather(1, actions.unsqueeze(1))
        
        with torch.no_grad():
            next_q = self.target_net(next_states).max(1)[0].unsqueeze(1)
            target_q = rewards.unsqueeze(1) + GAMMA * next_q * (1 - dones.unsqueeze(1))
        
        loss = nn.MSELoss()(current_q, target_q)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Decay epsilon
        self.epsilon = max(EPSILON_END, self.epsilon * EPSILON_DECAY)
        
        # Update target network
        self.steps += 1
        if self.steps % TARGET_UPDATE_FREQ == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())
    
    def store_experience(self, state, action, reward, next_state, done):
        """Store experience in replay buffer."""
        self.replay_buffer.push(
            state.numpy(),
            action,
            reward,
            next_state.numpy(),
            done
        )