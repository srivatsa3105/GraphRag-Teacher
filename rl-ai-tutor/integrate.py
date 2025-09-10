#!/usr/bin/env python3
"""
Integration module to enhance your existing Graph RAG with RL-GNN.
This creates a hybrid policy combining dynamic graph traversal with reinforcement learning from human feedback.
"""

import torch
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Optional
import logging

# Import from ai-tutor directory
import sys
sys.path.append('/home/civo/ai-tutor')
from graph import GraphRAG

# Import from rl-ai-tutor directory (current directory)
from inference import TutorInference
from config import *
from gnn_model import ConceptGNN, GraphBuilder
from rl_agent import RLAgent
from feedback_collector import FeedbackCollector


class EnhancedGraphRAG:
    """
    Enhanced GraphRAG that combines traditional Graph RAG with RL-GNN capabilities.
    Implements a hybrid policy for dynamic graph traversal and reinforcement learning from human feedback.
    """
    
    def __init__(self, 
                 data_dir: str = "/home/civo/ai-tutor/data",
                 neo4j_uri: str = "bolt://localhost:7687",
                 neo4j_username: str = "neo4j", 
                 neo4j_password: str = "password123",
                 use_rl_enhancement: bool = True):
        """
        Initialize the enhanced GraphRAG system.
        
        Args:
            data_dir: Directory containing PDF documents
            neo4j_uri: Neo4j database URI
            neo4j_username: Neo4j username
            neo4j_password: Neo4j password
            use_rl_enhancement: Whether to use RL-enhanced learning paths
        """
        
        self.logger = logging.getLogger(__name__)
        logging.basicConfig(level=logging.INFO)
        
        # Initialize original GraphRAG
        self.logger.info("🚀 Initializing Enhanced GraphRAG System...")
        self.graph_rag = GraphRAG(
            data_dir=data_dir,
            neo4j_uri=neo4j_uri,
            neo4j_username=neo4j_username,
            neo4j_password=neo4j_password,
            ollama_model="qwen3:8b"
        )
        
        # Create or update the index
        if not self.graph_rag.create_or_update_index():
            raise RuntimeError("Failed to initialize GraphRAG index")
        
        # Initialize graph reasoning
        if not self.graph_rag.initialize_graph_reasoning():
            raise RuntimeError("Failed to initialize graph reasoning")
        
        self.use_rl_enhancement = use_rl_enhancement
        
        if use_rl_enhancement:
            try:
                # Initialize RL-enhanced tutor
                self.tutor = TutorInference(
                    neo4j_graph=self.graph_rag.graph,
                    graph_rag_instance=self.graph_rag
                )
                self.logger.info("✅ Enhanced GraphRAG with RL-GNN capabilities")
            except Exception as e:
                self.logger.warning(f"⚠️ RL enhancement failed: {e}")
                self.logger.info("🔄 Falling back to GraphRAG-only mode")
                self.tutor = None
                self.use_rl_enhancement = False
        else:
            self.tutor = None
            self.logger.info("✅ GraphRAG initialized without RL enhancement")
        
        # Feedback collection for continuous learning
        self.feedback_collector = FeedbackCollector()
        self.session_history = []
        
    def query_with_learning(self, question: str, 
                           use_learning_path: bool = True,
                           student_level: float = 0.5,
                           max_concepts: int = 7) -> Dict[str, Any]:
        """
        Enhanced query that combines Graph RAG with learning path optimization.
        
        Args:
            question: User's question
            use_learning_path: Whether to use RL-optimized path
            student_level: Current understanding level (0-1)
            max_concepts: Maximum concepts in learning path
            
        Returns:
            Dictionary containing answer and metadata
        """
        
        if use_learning_path and self.tutor:
            # Use RL-enhanced answering
            self.logger.info("🧠 Using RL-enhanced learning path...")
            
            try:
                # Get RL-optimized response
                rl_response = self.tutor.answer_question(question)
                
                # Enhance with adaptive teaching based on student level
                enhanced_response = self._adapt_to_student_level(
                    rl_response, student_level
                )
                
                # Add hybrid reasoning
                enhanced_response['reasoning_type'] = 'rl_enhanced_graph_rag'
                enhanced_response['enhancement_used'] = True
                
                return enhanced_response
                
            except Exception as e:
                self.logger.warning(f"RL enhancement failed: {e}, falling back to GraphRAG")
                return self._fallback_to_graph_rag(question)
        else:
            # Fallback to original Graph RAG
            self.logger.info("📊 Using standard Graph RAG...")
            return self._fallback_to_graph_rag(question)
    
    def _adapt_to_student_level(self, response: Dict[str, Any], 
                               student_level: float) -> Dict[str, Any]:
        """
        Adapt the response complexity based on student level.
        
        Args:
            response: Original response from RL system
            student_level: Student understanding level (0-1)
            
        Returns:
            Adapted response
        """
        
        if student_level < 0.3:
            # Basic level - simplify explanation
            prompt_style = "Explain this very simply with basic examples for a beginner"
            complexity_level = "basic"
        elif student_level < 0.7:
            # Intermediate level
            prompt_style = "Explain with moderate detail and practical examples"
            complexity_level = "intermediate"
        else:
            # Advanced level
            prompt_style = "Provide detailed explanation with advanced concepts and connections"
            complexity_level = "advanced"
        
        # Enhance the answer with appropriate complexity
        if 'answer' in response:
            enhanced_answer = f"[{complexity_level.upper()} LEVEL]\n\n{response['answer']}"
            
            # Add learning tips based on level
            if student_level < 0.5:
                enhanced_answer += "\n\n💡 **Learning Tip**: Take your time with each concept before moving to the next one."
            else:
                enhanced_answer += "\n\n🚀 **Challenge**: Try to connect this concept with what you learned previously."
            
            response['answer'] = enhanced_answer
            response['adaptation_level'] = complexity_level
            response['student_level'] = student_level
        
        return response
    
    def _fallback_to_graph_rag(self, question: str) -> Dict[str, Any]:
        """Fallback to standard GraphRAG when RL enhancement fails."""
        try:
            response = self.graph_rag.query(question)
            response['enhancement_used'] = False
            response['fallback_reason'] = 'rl_unavailable'
            return response
        except Exception as e:
            return {
                "error": f"Both RL and GraphRAG failed: {str(e)}",
                "question": question,
                "enhancement_used": False
            }
    
    def explain_concept_chain(self, question: str, max_concepts: int = 7) -> Dict[str, Any]:
        """
        Break down complex questions into learning steps using RL-optimized paths.
        
        Args:
            question: Complex question to break down
            max_concepts: Maximum number of concepts in the chain
            
        Returns:
            Dictionary with learning path and explanations
        """
        
        if not self.tutor:
            # Fallback to basic concept extraction
            return self._basic_concept_chain(question)
        
        try:
            # Generate RL-optimized learning path
            learning_path = self.tutor.generate_learning_path(question, max_concepts)
            
            if not learning_path:
                return self._basic_concept_chain(question)
            
            explanations = []
            detailed_path = []
            
            self.logger.info(f"📚 Breaking down into {len(learning_path)} concepts:")
            
            for i, concept in enumerate(learning_path, 1):
                self.logger.info(f"Step {i}: {concept['name']} (Q-value: {concept.get('q_value', 0):.2f})")
                
                # Get context for each concept
                context = self.tutor.get_concept_context(concept['name'])
                
                # Generate detailed explanation using GraphRAG
                concept_query = f"Explain {concept['name']} in detail"
                concept_response = self.graph_rag.query(concept_query)
                
                explanation = {
                    "step": i,
                    "concept": concept['name'],
                    "q_value": concept.get('q_value', 0),
                    "context": context[:300] + "..." if len(context) > 300 else context,
                    "detailed_explanation": concept_response.get('answer', f"Basic explanation of {concept['name']}"),
                    "confidence": concept.get('q_value', 0) / max([c.get('q_value', 1) for c in learning_path])
                }
                
                explanations.append(explanation)
                detailed_path.append(concept['name'])
            
            # Generate summary connecting all concepts
            summary_prompt = f"How do these concepts connect to answer '{question}': {' → '.join(detailed_path)}"
            summary_response = self.graph_rag.query(summary_prompt)
            
            return {
                "question": question,
                "learning_path": detailed_path,  # This is already a list of concept names
                "learning_path_detailed": learning_path,  # Keep original detailed path for reference
                "explanations": explanations,
                "summary": summary_response.get('answer', 'Concepts are interconnected in the learning process.'),
                "total_concepts": len(learning_path),
                "reasoning_type": "rl_optimized_concept_chain",
                "enhancement_used": True
            }
            
        except Exception as e:
            self.logger.error(f"Concept chain generation failed: {e}")
            return self._basic_concept_chain(question)
    
    def _basic_concept_chain(self, question: str) -> Dict[str, Any]:
        """Basic concept chain without RL optimization."""
        try:
            # Use GraphRAG's entity extraction
            entities_info = self.graph_rag._extract_relevant_entities(question)
            concepts = []
            
            for line in entities_info.split('\n'):
                if line.startswith('Entity:'):
                    entity_name = line.split('Entity:')[1].split('(Type:')[0].strip()
                    if entity_name:
                        concepts.append(entity_name)
            
            explanations = []
            for i, concept in enumerate(concepts[:5], 1):
                concept_response = self.graph_rag.query(f"Explain {concept}")
                explanations.append({
                    "step": i,
                    "concept": concept,
                    "explanation": concept_response.get('answer', f"Basic explanation of {concept}")
                })
            
            return {
                "question": question,
                "learning_path": concepts[:5],
                "explanations": explanations,
                "summary": "Basic concept breakdown using GraphRAG",
                "reasoning_type": "basic_concept_chain",
                "enhancement_used": False
            }
            
        except Exception as e:
            return {"error": f"Basic concept chain failed: {str(e)}"}
    
    def adaptive_teaching(self, topic: str, student_level: float = 0.5) -> Dict[str, Any]:
        """
        Adapt teaching based on student level and learning history.
        
        Args:
            topic: Topic to teach
            student_level: Current understanding (0-1)
            
        Returns:
            Adaptive teaching response
        """
        
        # Determine teaching approach
        if student_level < 0.3:
            approach = "foundational"
            detail_level = "basic"
            examples = "simple, concrete examples"
        elif student_level < 0.7:
            approach = "building"
            detail_level = "moderate"
            examples = "practical examples with some complexity"
        else:
            approach = "advanced"
            detail_level = "comprehensive"
            examples = "complex examples and edge cases"
        
        self.logger.info(f"📘 {approach.title()} level explanation for: {topic}")
        
        # Generate adaptive query
        adaptive_query = f"Explain {topic} using {detail_level} detail with {examples}"
        
        # Get response using enhanced system
        response = self.query_with_learning(
            adaptive_query, 
            use_learning_path=True,
            student_level=student_level
        )
        
        # Add teaching metadata
        response.update({
            "topic": topic,
            "teaching_approach": approach,
            "student_level": student_level,
            "detail_level": detail_level,
            "adaptive_teaching": True
        })
        
        return response
    
    def collect_feedback(self, question: str, response: Dict[str, Any], 
                        user_rating: int, user_comment: str = "") -> None:
        """
        Collect user feedback for continuous improvement.
        
        Args:
            question: Original question
            response: System response
            user_rating: User rating (1-5)
            user_comment: Optional user comment
        """
        
        feedback = {
            "question": question,
            "response_type": response.get('reasoning_type', 'unknown'),
            "enhancement_used": response.get('enhancement_used', False),
            "user_rating": user_rating,
            "user_comment": user_comment,
            "concepts_used": [
                concept.get('name', str(concept)) if isinstance(concept, dict) else str(concept) 
                for concept in response.get('learning_path', [])
            ],
            "timestamp": torch.tensor([len(self.session_history)], dtype=torch.float32)
        }
        
        self.session_history.append(feedback)
        
        # Convert rating to feedback metrics for RL system
        if self.tutor and user_rating >= 1:
            # Simulate feedback metrics from rating
            correctness = min(1.0, user_rating / 5.0)
            confidence = correctness * 0.8 + 0.2
            response_time = 30.0 - (user_rating - 1) * 5.0  # Better rating = faster perceived response
            
            # Collect feedback for each concept in the learning path
            learning_path = response.get('learning_path', [])
            for i, concept in enumerate(learning_path):
                # Extract concept name from dict or use as-is if it's already a string
                if isinstance(concept, dict):
                    concept_name = concept.get('name', '')
                else:
                    concept_name = str(concept)
                
                if concept_name and concept_name in self.tutor.graph_builder.node_to_idx:
                    concept_id = self.tutor.graph_builder.node_to_idx[concept_name]
                    self.feedback_collector.collect_feedback(
                        concept_id, response_time, correctness, confidence
                    )
        
        self.logger.info(f"📊 Collected feedback: Rating {user_rating}/5 for {response.get('reasoning_type', 'unknown')} response")
    
    def get_learning_analytics(self) -> Dict[str, Any]:
        """Get analytics about learning sessions and performance."""
        
        if not self.session_history:
            return {"message": "No learning sessions recorded yet"}
        
        # Basic analytics
        total_sessions = len(self.session_history)
        avg_rating = np.mean([s['user_rating'] for s in self.session_history])
        enhancement_usage = np.mean([s['enhancement_used'] for s in self.session_history])
        
        # Response type distribution
        response_types = {}
        for session in self.session_history:
            rtype = session['response_type']
            response_types[rtype] = response_types.get(rtype, 0) + 1
        
        # Most used concepts
        concept_usage = {}
        for session in self.session_history:
            for concept in session.get('concepts_used', []):
                concept_usage[concept] = concept_usage.get(concept, 0) + 1
        
        top_concepts = sorted(concept_usage.items(), key=lambda x: x[1], reverse=True)[:10]
        
        analytics = {
            "total_sessions": total_sessions,
            "average_rating": round(avg_rating, 2),
            "enhancement_usage_rate": round(enhancement_usage * 100, 1),
            "response_type_distribution": response_types,
            "top_concepts": dict(top_concepts),
            "learning_trend": self._calculate_learning_trend()
        }
        
        # Add RL-specific analytics if available
        if self.tutor and hasattr(self.feedback_collector, 'get_student_state'):
            student_state = self.feedback_collector.get_student_state()
            analytics.update({
                "student_comprehension": round(student_state[0], 2),
                "student_confidence": round(student_state[1], 2),
                "learning_trend_rl": round(student_state[3], 2)
            })
        
        return analytics
    
    def _calculate_learning_trend(self) -> str:
        """Calculate learning trend from session history."""
        if len(self.session_history) < 3:
            return "insufficient_data"
        
        recent_ratings = [s['user_rating'] for s in self.session_history[-5:]]
        older_ratings = [s['user_rating'] for s in self.session_history[-10:-5]] if len(self.session_history) >= 10 else []
        
        if not older_ratings:
            return "improving" if np.mean(recent_ratings) > 3 else "stable"
        
        recent_avg = np.mean(recent_ratings)
        older_avg = np.mean(older_ratings)
        
        if recent_avg > older_avg + 0.5:
            return "improving"
        elif recent_avg < older_avg - 0.5:
            return "declining"
        else:
            return "stable"
    
    def interactive_learning_session(self):
        """
        Interactive learning session with enhanced capabilities.
        """
        print("\n🎓 Enhanced AI Tutor Ready!")
        print("=" * 60)
        print("Features:")
        print("  • 'basic <question>' - Use standard GraphRAG")
        print("  • 'enhanced <question>' - Use RL-enhanced learning paths")
        print("  • 'chain <question>' - Break down into learning steps")
        print("  • 'teach <topic> <level>' - Adaptive teaching (level: 0.1-1.0)")
        print("  • 'analytics' - View learning analytics")
        print("  • 'quit' - Exit")
        print("=" * 60)
        
        while True:
            try:
                user_input = input("\n❓ Your input: ").strip()
                
                if user_input.lower() in ['quit', 'exit']:
                    print("👋 Goodbye! Keep learning!")
                    break
                
                if not user_input:
                    continue
                
                # Parse command
                parts = user_input.split(' ', 2)
                command = parts[0].lower()
                
                if command == 'analytics':
                    analytics = self.get_learning_analytics()
                    print("\n📊 Learning Analytics:")
                    print("-" * 40)
                    for key, value in analytics.items():
                        print(f"  {key}: {value}")
                    continue
                
                elif command == 'basic' and len(parts) > 1:
                    question = ' '.join(parts[1:])
                    print("\n📊 Using standard GraphRAG...")
                    response = self.query_with_learning(question, use_learning_path=False)
                
                elif command == 'enhanced' and len(parts) > 1:
                    question = ' '.join(parts[1:])
                    print("\n🧠 Using RL-enhanced learning path...")
                    response = self.query_with_learning(question, use_learning_path=True)
                
                elif command == 'chain' and len(parts) > 1:
                    question = ' '.join(parts[1:])
                    print("\n🔗 Breaking down into learning chain...")
                    response = self.explain_concept_chain(question)
                
                elif command == 'teach' and len(parts) >= 2:
                    topic = parts[1]
                    level = float(parts[2]) if len(parts) > 2 and parts[2].replace('.', '').isdigit() else 0.5
                    level = max(0.1, min(1.0, level))  # Clamp between 0.1 and 1.0
                    print(f"\n📚 Adaptive teaching: {topic} (level: {level})")
                    response = self.adaptive_teaching(topic, level)
                
                else:
                    # Default to enhanced query
                    question = user_input
                    print("\n🤔 Processing with enhanced system...")
                    response = self.query_with_learning(question, use_learning_path=True)
                
                # Display response
                if "error" in response:
                    print(f"❌ Error: {response['error']}")
                else:
                    print(f"\n🤖 Answer:")
                    print("-" * 50)
                    print(response.get('answer', 'No answer generated'))
                    
                    # Show metadata
                    if response.get('enhancement_used'):
                        print(f"\n✨ Enhancement: {response.get('reasoning_type', 'unknown')}")
                    
                    if 'learning_path' in response and response['learning_path']:
                        # Extract concept names from learning path dictionaries
                        path_names = []
                        for concept in response['learning_path'][:5]:
                            if isinstance(concept, dict):
                                path_names.append(concept.get('name', str(concept)))
                            else:
                                path_names.append(str(concept))
                        print(f"\n📚 Learning Path: {' → '.join(path_names)}")
                    
                    if 'total_concepts' in response:
                        print(f"📊 Concepts explored: {response['total_concepts']}")
                
                # Collect feedback
                try:
                    rating = input("\n⭐ Rate this response (1-5, or press Enter to skip): ").strip()
                    if rating and rating.isdigit() and 1 <= int(rating) <= 5:
                        comment = input("💬 Any comments? (optional): ").strip()
                        self.collect_feedback(user_input, response, int(rating), comment)
                        print("✅ Thank you for your feedback!")
                except:
                    pass  # Skip feedback collection on error
                
            except KeyboardInterrupt:
                print("\n👋 Goodbye! Keep learning!")
                break
            except Exception as e:
                print(f"❌ An error occurred: {e}")
                self.logger.error(f"Session error: {e}")


def main():
    """Main function to run the enhanced GraphRAG system."""
    
    print("🚀 Initializing Enhanced GraphRAG with RL-GNN...")
    print("=" * 60)
    
    try:
        # Initialize the enhanced system
        enhanced_rag = EnhancedGraphRAG(
            data_dir="/home/civo/ai-tutor/data",
            neo4j_uri="bolt://localhost:7687",
            neo4j_username="neo4j",
            neo4j_password="password123",
            use_rl_enhancement=True
        )
        
        print("✅ System initialized successfully!")
        
        # Show system stats
        stats = enhanced_rag.graph_rag.get_stats()
        print(f"\n📊 System Statistics:")
        print(f"  • Processed files: {stats.get('processed_files', 0)}")
        print(f"  • Chunks in DB: {stats.get('chunks_in_db', 0)}")
        print(f"  • Entities in DB: {stats.get('entities_in_db', 0)}")
        print(f"  • Relationships: {stats.get('relationships_in_db', 0)}")
        print(f"  • RL Enhancement: {'✅ Enabled' if enhanced_rag.use_rl_enhancement else '❌ Disabled'}")
        
        # Start interactive session
        enhanced_rag.interactive_learning_session()
        
    except Exception as e:
        print(f"❌ Failed to initialize system: {e}")
        print("\n💡 Troubleshooting:")
        print("  1. Ensure Neo4j is running on bolt://localhost:7687")
        print("  2. Check Neo4j credentials (neo4j/password123)")
        print("  3. Verify PDF files are in /home/civo/ai-tutor/data/")
        print("  4. Install required dependencies (torch, torch-geometric, etc.)")


if __name__ == "__main__":
    main()

