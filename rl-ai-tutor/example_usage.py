#!/usr/bin/env python3
"""
Example usage of the Enhanced GraphRAG system.
Demonstrates various features and capabilities.
"""

import sys
sys.path.append('/home/civo')

from integrate import EnhancedGraphRAG
import time


def demo_basic_usage():
    """Demonstrate basic usage of the enhanced system."""
    print("🔥 DEMO 1: Basic Enhanced GraphRAG Usage")
    print("=" * 50)
    
    # Initialize the system
    enhanced_rag = EnhancedGraphRAG(
        data_dir="/home/civo/ai-tutor/data",
        use_rl_enhancement=True
    )
    
    # Example questions
    questions = [
        "What is Newton's second law of motion?",
        "Explain the relationship between force and acceleration",
        "How does mass affect motion?"
    ]
    
    for i, question in enumerate(questions, 1):
        print(f"\n📝 Question {i}: {question}")
        
        # Get enhanced response
        response = enhanced_rag.query_with_learning(
            question, 
            use_learning_path=True,
            student_level=0.5
        )
        
        print(f"🤖 Answer: {response.get('answer', 'No answer')[:200]}...")
        print(f"🔧 Enhancement used: {response.get('enhancement_used', False)}")
        
        if 'learning_path' in response:
            print(f"📚 Learning path: {' → '.join(response['learning_path'][:3])}")
        
        time.sleep(1)  # Brief pause between questions


def demo_concept_chain():
    """Demonstrate concept chain breakdown."""
    print("\n\n🔗 DEMO 2: Concept Chain Breakdown")
    print("=" * 50)
    
    enhanced_rag = EnhancedGraphRAG(
        data_dir="/home/civo/ai-tutor/data",
        use_rl_enhancement=True
    )
    
    complex_question = "How do electromagnetic waves propagate through different media and what factors affect their speed?"
    
    print(f"📝 Complex Question: {complex_question}")
    
    # Break down into learning chain
    chain_response = enhanced_rag.explain_concept_chain(complex_question, max_concepts=5)
    
    if 'explanations' in chain_response:
        print(f"\n📚 Learning Chain ({len(chain_response['explanations'])} steps):")
        for explanation in chain_response['explanations']:
            print(f"\n  Step {explanation['step']}: {explanation['concept']}")
            if 'confidence' in explanation:
                print(f"    Confidence: {explanation['confidence']:.2f}")
            print(f"    Context: {explanation.get('context', 'No context')[:100]}...")
    
    print(f"\n🎯 Summary: {chain_response.get('summary', 'No summary')[:200]}...")


def demo_adaptive_teaching():
    """Demonstrate adaptive teaching for different student levels."""
    print("\n\n🎓 DEMO 3: Adaptive Teaching")
    print("=" * 50)
    
    enhanced_rag = EnhancedGraphRAG(
        data_dir="/home/civo/ai-tutor/data",
        use_rl_enhancement=True
    )
    
    topic = "quantum mechanics"
    levels = [0.2, 0.5, 0.8]  # Beginner, Intermediate, Advanced
    level_names = ["Beginner", "Intermediate", "Advanced"]
    
    for level, name in zip(levels, level_names):
        print(f"\n📖 Teaching '{topic}' at {name} level (level: {level})")
        
        response = enhanced_rag.adaptive_teaching(topic, student_level=level)
        
        print(f"🎯 Approach: {response.get('teaching_approach', 'unknown')}")
        print(f"📊 Detail level: {response.get('detail_level', 'unknown')}")
        print(f"🤖 Answer preview: {response.get('answer', 'No answer')[:150]}...")
        
        time.sleep(1)


def demo_feedback_collection():
    """Demonstrate feedback collection and analytics."""
    print("\n\n📊 DEMO 4: Feedback Collection & Analytics")
    print("=" * 50)
    
    enhanced_rag = EnhancedGraphRAG(
        data_dir="/home/civo/ai-tutor/data",
        use_rl_enhancement=True
    )
    
    # Simulate some interactions with feedback
    interactions = [
        ("What is energy?", 4, "Good explanation"),
        ("Explain thermodynamics", 5, "Excellent detail"),
        ("How do batteries work?", 3, "Could be clearer"),
        ("What is entropy?", 4, "Helpful examples"),
    ]
    
    print("🔄 Simulating user interactions with feedback...")
    
    for question, rating, comment in interactions:
        print(f"\n📝 Q: {question}")
        
        response = enhanced_rag.query_with_learning(question, use_learning_path=True)
        print(f"🤖 A: {response.get('answer', 'No answer')[:100]}...")
        
        # Collect feedback
        enhanced_rag.collect_feedback(question, response, rating, comment)
        print(f"⭐ User rating: {rating}/5 - '{comment}'")
    
    # Show analytics
    print("\n📈 Learning Analytics:")
    analytics = enhanced_rag.get_learning_analytics()
    for key, value in analytics.items():
        if key != 'top_concepts':  # Skip detailed concept list for demo
            print(f"  • {key}: {value}")


def demo_comparison():
    """Compare standard GraphRAG vs RL-enhanced responses."""
    print("\n\n⚖️  DEMO 5: Standard vs Enhanced Comparison")
    print("=" * 50)
    
    enhanced_rag = EnhancedGraphRAG(
        data_dir="/home/civo/ai-tutor/data",
        use_rl_enhancement=True
    )
    
    question = "What causes gravity and how does it work?"
    
    print(f"📝 Question: {question}")
    
    # Standard GraphRAG response
    print("\n📊 Standard GraphRAG Response:")
    standard_response = enhanced_rag.query_with_learning(
        question, 
        use_learning_path=False
    )
    print(f"Answer: {standard_response.get('answer', 'No answer')[:200]}...")
    print(f"Type: {standard_response.get('reasoning_type', 'unknown')}")
    
    # Enhanced RL response
    print("\n🧠 RL-Enhanced Response:")
    enhanced_response = enhanced_rag.query_with_learning(
        question, 
        use_learning_path=True,
        student_level=0.6
    )
    print(f"Answer: {enhanced_response.get('answer', 'No answer')[:200]}...")
    print(f"Type: {enhanced_response.get('reasoning_type', 'unknown')}")
    
    if 'learning_path' in enhanced_response:
        print(f"Learning Path: {' → '.join(enhanced_response['learning_path'][:4])}")


def main():
    """Run all demonstrations."""
    print("🚀 Enhanced GraphRAG Demonstration Suite")
    print("=" * 60)
    print("This demo showcases the hybrid GraphRAG + RL-GNN system")
    print("=" * 60)
    
    try:
        # Run all demos
        demo_basic_usage()
        demo_concept_chain()
        demo_adaptive_teaching()
        demo_feedback_collection()
        demo_comparison()
        
        print("\n\n✅ All demonstrations completed successfully!")
        print("🎓 The Enhanced GraphRAG system combines:")
        print("  • Traditional Graph RAG for knowledge retrieval")
        print("  • RL-GNN for optimized learning paths")
        print("  • Adaptive teaching based on student level")
        print("  • Continuous learning from human feedback")
        print("  • Fallback mechanisms for robustness")
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        print("\n💡 Make sure:")
        print("  1. Neo4j is running")
        print("  2. PDF documents are in ai-tutor/data/")
        print("  3. All dependencies are installed")


if __name__ == "__main__":
    main()
