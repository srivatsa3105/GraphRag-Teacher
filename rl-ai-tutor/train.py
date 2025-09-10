#!/usr/bin/env python3
"""Training script for the RL-GNN AI Tutor system."""

import torch
import numpy as np
from langchain_neo4j import Neo4jGraph
from config import *
from tutor_system import AITutor
import matplotlib.pyplot as plt


def train_tutor():
    """Train the AI tutor system."""
    
    print("🚀 Initializing RL-GNN AI Tutor System")
    print("=" * 50)
    
    # Connect to Neo4j
    try:
        neo4j_graph = Neo4jGraph(
            url=NEO4J_URI,
            username=NEO4J_USER,
            password=NEO4J_PASSWORD
        )
        print("✅ Connected to Neo4j")
    except Exception as e:
        print(f"❌ Failed to connect to Neo4j: {e}")
        return
    
    # Initialize tutor
    tutor = AITutor(neo4j_graph)
    print(f"✅ Initialized tutor with {tutor.num_concepts} concepts")
    
    # Training metrics
    episode_rewards = []
    avg_rewards = []
    
    print(f"\n🏋️ Starting training for {NUM_EPISODES} episodes")
    print("=" * 50)
    
    for episode in range(NUM_EPISODES):
        # Reset for new episode
        tutor.reset_session()
        
        # Run learning session
        total_reward = tutor.run_learning_session(max_concepts=MAX_STEPS_PER_EPISODE)
        
        episode_rewards.append(total_reward)
        
        # Calculate moving average
        window = min(100, len(episode_rewards))
        avg_reward = np.mean(episode_rewards[-window:])
        avg_rewards.append(avg_reward)
        
        # Log progress
        if (episode + 1) % 10 == 0:
            print(f"\n📊 Episode {episode + 1}/{NUM_EPISODES}")
            print(f"   • Episode reward: {total_reward:.2f}")
            print(f"   • Average reward (last {window}): {avg_reward:.2f}")
            print(f"   • Epsilon: {tutor.rl_agent.epsilon:.3f}")
    
    print("\n" + "=" * 50)
    print("✅ Training completed!")
    
    # Plot results
    plot_training_results(episode_rewards, avg_rewards)
    
    # Save model
    save_model(tutor)
    
    return tutor


def plot_training_results(episode_rewards, avg_rewards):
    """Plot training progress."""
    plt.figure(figsize=(12, 5))
    
    # Episode rewards
    plt.subplot(1, 2, 1)
    plt.plot(episode_rewards, alpha=0.6, label='Episode Reward')
    plt.plot(avg_rewards, label='Moving Average', linewidth=2)
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.title('Training Progress')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Reward distribution
    plt.subplot(1, 2, 2)
    plt.hist(episode_rewards, bins=30, alpha=0.7, edgecolor='black')
    plt.xlabel('Total Reward')
    plt.ylabel('Frequency')
    plt.title('Reward Distribution')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_results.png')
    print("\n📊 Training results saved to 'training_results.png'")


def save_model(tutor):
    """Save trained models."""
    # Save GNN
    torch.save(tutor.gnn.state_dict(), 'gnn_model.pth')
    
    # Save RL agent
    torch.save({
        'q_net': tutor.rl_agent.q_net.state_dict(),
        'target_net': tutor.rl_agent.target_net.state_dict(),
        'optimizer': tutor.rl_agent.optimizer.state_dict(),
        'epsilon': tutor.rl_agent.epsilon
    }, 'rl_agent.pth')
    
    print("💾 Models saved successfully!")


def test_tutor(tutor):
    """Test the trained tutor with a new student."""
    print("\n🧪 Testing trained tutor with new student")
    print("=" * 50)
    
    # Create new student with different skill level
    from feedback_collector import SimulatedStudent
    tutor.student = SimulatedStudent(skill_level=0.5)
    
    # Reset session
    tutor.reset_session()
    
    # Set epsilon to 0 for pure exploitation
    original_epsilon = tutor.rl_agent.epsilon
    tutor.rl_agent.epsilon = 0.0
    
    # Run test session
    test_reward = tutor.run_learning_session(max_concepts=10)
    
    # Restore epsilon
    tutor.rl_agent.epsilon = original_epsilon
    
    print(f"\n🎯 Test session total reward: {test_reward:.2f}")


if __name__ == "__main__":
    # Train the tutor
    tutor = train_tutor()
    
    if tutor:
        # Test with new student
        test_tutor(tutor)
        
        print("\n✨ RL-GNN AI Tutor training complete!")
        print("The system has learned to:")
        print("  • Navigate the knowledge graph dynamically")
        print("  • Adapt to student feedback in real-time")
        print("  • Optimize learning paths through reinforcement")
        print("\n📚 Ready for deployment!")