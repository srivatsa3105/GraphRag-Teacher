#!/usr/bin/env python3
"""Human feedback collection and processing system."""

import numpy as np
from collections import deque
from config import FEEDBACK_WINDOW, COMPREHENSION_THRESHOLD


class FeedbackCollector:
    """Collects and processes student feedback."""
    
    def __init__(self):
        self.feedback_history = deque(maxlen=FEEDBACK_WINDOW)
        self.concept_scores = {}
        
    def collect_feedback(self, concept_id, response_time, correctness, confidence):
        """Collect feedback after concept explanation.
        
        Args:
            concept_id: ID of the explained concept
            response_time: Time taken to respond (seconds)
            correctness: Whether student answered correctly (0-1)
            confidence: Student's self-reported confidence (0-1)
        """
        feedback = {
            'concept_id': concept_id,
            'response_time': response_time,
            'correctness': correctness,
            'confidence': confidence,
            'comprehension': self._calculate_comprehension(response_time, correctness, confidence)
        }
        
        self.feedback_history.append(feedback)
        
        # Update concept scores
        if concept_id not in self.concept_scores:
            self.concept_scores[concept_id] = []
        self.concept_scores[concept_id].append(feedback['comprehension'])
        
        return feedback
    
    def _calculate_comprehension(self, response_time, correctness, confidence):
        """Calculate comprehension score from feedback metrics."""
        # Simple weighted average - can be improved with ML
        time_score = np.exp(-response_time / 30)  # Decay for longer times
        comprehension = 0.5 * correctness + 0.3 * confidence + 0.2 * time_score
        return min(1.0, comprehension)
    
    def get_reward(self, feedback):
        """Convert feedback to RL reward signal."""
        comprehension = feedback['comprehension']
        
        # Reward shaping
        if comprehension >= COMPREHENSION_THRESHOLD:
            reward = 1.0 + (comprehension - COMPREHENSION_THRESHOLD)
        else:
            reward = -1.0 * (COMPREHENSION_THRESHOLD - comprehension)
        
        # Bonus for improving over time
        if len(self.feedback_history) > 1:
            improvement = comprehension - self.feedback_history[-2]['comprehension']
            reward += 0.5 * improvement
        
        return reward
    
    def get_student_state(self):
        """Get current student learning state."""
        if not self.feedback_history:
            return np.zeros(4)  # Default state
        
        recent_feedback = list(self.feedback_history)
        
        avg_comprehension = np.mean([f['comprehension'] for f in recent_feedback])
        avg_confidence = np.mean([f['confidence'] for f in recent_feedback])
        avg_correctness = np.mean([f['correctness'] for f in recent_feedback])
        trend = self._calculate_trend()
        
        return np.array([avg_comprehension, avg_confidence, avg_correctness, trend])
    
    def _calculate_trend(self):
        """Calculate learning trend from recent feedback."""
        if len(self.feedback_history) < 2:
            return 0.0
        
        comprehensions = [f['comprehension'] for f in self.feedback_history]
        # Simple linear trend
        x = np.arange(len(comprehensions))
        trend = np.polyfit(x, comprehensions, 1)[0]
        return np.clip(trend, -1, 1)
    
    def get_concept_difficulty(self, concept_id):
        """Estimate concept difficulty from historical performance."""
        if concept_id not in self.concept_scores:
            return 0.5  # Default medium difficulty
        
        scores = self.concept_scores[concept_id]
        if len(scores) < 3:
            return 0.5
        
        # Lower average score = higher difficulty
        avg_score = np.mean(scores[-10:])  # Last 10 attempts
        difficulty = 1.0 - avg_score
        return difficulty


class SimulatedStudent:
    """Simulated student for testing (replace with real interaction)."""
    
    def __init__(self, skill_level=0.7):
        self.skill_level = skill_level
        self.learned_concepts = set()
        
    def attempt_concept(self, concept_id, difficulty=0.5):
        """Simulate student attempting a concept."""
        # Simulate based on skill level and difficulty
        success_prob = self.skill_level * (1 - difficulty) + 0.2
        
        if concept_id in self.learned_concepts:
            success_prob += 0.2  # Bonus for previously learned
        
        correctness = 1.0 if np.random.random() < success_prob else 0.0
        
        # Simulate response time (faster for easier/known concepts)
        base_time = 10 + difficulty * 20
        if concept_id in self.learned_concepts:
            base_time *= 0.7
        response_time = base_time + np.random.normal(0, 5)
        response_time = max(1, response_time)
        
        # Simulate confidence (correlated with correctness)
        confidence = min(1.0, correctness * 0.8 + np.random.random() * 0.3)
        
        if correctness > 0.5:
            self.learned_concepts.add(concept_id)
        
        return response_time, correctness, confidence