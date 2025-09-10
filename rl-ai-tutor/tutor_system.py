#!/usr/bin/env python3
"""Main AI Tutor system combining GNN and RL components."""

import torch
import numpy as np
from langchain_neo4j import Neo4jGraph
from config import *
from gnn_model import ConceptGNN, GraphBuilder
from rl_agent import RLAgent
from feedback_collector import FeedbackCollector, SimulatedStudent


class AITutor:
    """Main AI Tutor system orchestrating all components."""
    
    def __init__(self, neo4j_graph):
        self.neo4j_graph = neo4j_graph
        
        # Initialize components
        self.graph_builder = GraphBuilder(neo4j_graph)
        self.graph_data = self.graph_builder.build_graph_data()
        
        # GNN for concept embeddings
        self.gnn = ConceptGNN(
            input_dim=128,
            hidden_dim=GNN_HIDDEN_DIM,
            output_dim=EMBEDDING_DIM
        )
        
        # Get number of concepts
        self.num_concepts = len(self.graph_builder.node_to_idx)
        
        # RL agent for path selection
        state_dim = EMBEDDING_DIM * 2 + 1  # concept + student + progress
        self.rl_agent = RLAgent(state_dim, self.num_concepts)
        
        # Feedback collector
        self.feedback_collector = FeedbackCollector()
        
        # Student model (simulated for now)
        self.student = SimulatedStudent()
        
        # Learning session state
        self.current_concept = 0
        self.visited_concepts = set()
        self.session_progress = 0.0
        
    def get_concept_embedding(self, concept_idx):
        """Get GNN embedding for a concept."""
        with torch.no_grad():
            embeddings = self.gnn(self.graph_data.x, self.graph_data.edge_index)
            return embeddings[concept_idx]
    
    def get_student_embedding(self):
        """Get current student state embedding."""
        student_state = self.feedback_collector.get_student_state()
        # Extend to match embedding dimension
        student_embedding = np.zeros(EMBEDDING_DIM)
        student_embedding[:len(student_state)] = student_state
        return torch.FloatTensor(student_embedding)
    
    def select_next_concept(self):
        """Select next concept to teach using RL agent."""
        concept_embedding = self.get_concept_embedding(self.current_concept)
        student_embedding = self.get_student_embedding()
        
        state = self.rl_agent.get_state(
            student_embedding,
            concept_embedding,
            self.session_progress
        )
        
        # Get available concepts (not visited)
        available_concepts = [
            i for i in range(self.num_concepts) 
            if i not in self.visited_concepts
        ]
        
        if not available_concepts:
            return None
        
        # Select action
        action = self.rl_agent.select_action(state)
        
        # Ensure we pick an available concept
        if action not in available_concepts:
            action = np.random.choice(available_concepts)
        
        return action
    
    def teach_concept(self, concept_idx):
        """Teach a concept and collect feedback."""
        concept_name = self.graph_builder.idx_to_node.get(concept_idx, f"Concept_{concept_idx}")
        
        print(f"\n📚 Teaching: {concept_name}")
        
        # Get concept difficulty from feedback history
        difficulty = self.feedback_collector.get_concept_difficulty(concept_idx)
        
        # Simulate student attempt (replace with real interaction)
        response_time, correctness, confidence = self.student.attempt_concept(
            concept_idx, difficulty
        )
        
        # Collect feedback
        feedback = self.feedback_collector.collect_feedback(
            concept_idx,
            response_time,
            correctness,
            confidence
        )
        
        print(f"   ⏱️  Response time: {response_time:.1f}s")
        print(f"   ✓  Correctness: {correctness:.1%}")
        print(f"   💭 Confidence: {confidence:.1%}")
        print(f"   📊 Comprehension: {feedback['comprehension']:.1%}")
        
        return feedback
    
    def run_learning_session(self, max_concepts=10):
        """Run a complete learning session."""
        print("\n🎓 Starting Learning Session")
        print("=" * 50)
        
        concepts_taught = 0
        total_reward = 0
        
        while concepts_taught < max_concepts:
            # Select next concept
            next_concept = self.select_next_concept()
            
            if next_concept is None:
                print("\n✅ All available concepts covered!")
                break
            
            # Get current state for RL
            concept_embedding = self.get_concept_embedding(self.current_concept)
            student_embedding = self.get_student_embedding()
            current_state = self.rl_agent.get_state(
                student_embedding,
                concept_embedding,
                self.session_progress
            )
            
            # Teach concept
            feedback = self.teach_concept(next_concept)
            
            # Calculate reward
            reward = self.feedback_collector.get_reward(feedback)
            total_reward += reward
            
            # Update state
            self.current_concept = next_concept
            self.visited_concepts.add(next_concept)
            self.session_progress = len(self.visited_concepts) / self.num_concepts
            concepts_taught += 1
            
            # Get next state
            next_concept_embedding = self.get_concept_embedding(next_concept)
            next_student_embedding = self.get_student_embedding()
            next_state = self.rl_agent.get_state(
                next_student_embedding,
                next_concept_embedding,
                self.session_progress
            )
            
            # Store experience
            done = concepts_taught >= max_concepts
            self.rl_agent.store_experience(
                current_state,
                next_concept,
                reward,
                next_state,
                done
            )
            
            # Update RL agent
            self.rl_agent.update()
            
            print(f"   🎯 Reward: {reward:.2f}")
        
        print("\n" + "=" * 50)
        print(f"📈 Session Summary:")
        print(f"   • Concepts taught: {concepts_taught}")
        print(f"   • Total reward: {total_reward:.2f}")
        print(f"   • Average reward: {total_reward/max(1, concepts_taught):.2f}")
        
        return total_reward
    
    def reset_session(self):
        """Reset for new learning session."""
        self.current_concept = 0
        self.visited_concepts = set()
        self.session_progress = 0.0
        # Keep feedback history for learning