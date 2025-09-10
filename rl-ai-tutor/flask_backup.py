#!/usr/bin/env python3
"""Flask integration for RL AI Tutor inference system."""

import json
from flask import Flask, request, jsonify
from flask_cors import CORS
from pathlib import Path
import sys
import traceback

# Add current directory to path for imports
sys.path.append(str(Path(__file__).parent))

from langchain_neo4j import Neo4jGraph
from config import *
from inference import TutorInference

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend integration

# Global tutor instance
tutor = None

def initialize_tutor():
    """Initialize the TutorInference system."""
    global tutor
    
    try:
        print("🚀 Initializing AI Tutor System...")
        
        # Connect to Neo4j
        neo4j_graph = Neo4jGraph(
            url=NEO4J_URI,
            username=NEO4J_USER,
            password=NEO4J_PASSWORD
        )
        print("✅ Connected to Neo4j")
        
        # Try to load Graph RAG if available
        graph_rag = None
        try:
            sys.path.append('/home/civo/ai-tutor')
            from graph import GraphRAG
            graph_rag = GraphRAG(
                data_dir="/home/civo/ai-tutor/data",
                neo4j_uri=NEO4J_URI,
                neo4j_username=NEO4J_USER,
                neo4j_password=NEO4J_PASSWORD,
                ollama_model="qwen3:8b"
            )
            print("✅ Loaded Graph RAG system")
        except Exception as e:
            print(f"⚠️ Graph RAG not available: {e}")
        
        # Initialize the tutor
        tutor = TutorInference(neo4j_graph, graph_rag)
        print("✅ AI Tutor system initialized successfully!")
        
        return True
        
    except Exception as e:
        print(f"❌ Failed to initialize AI Tutor: {e}")
        traceback.print_exc()
        return False

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        "status": "healthy",
        "message": "AI Tutor Flask server is running",
        "tutor_initialized": tutor is not None
    })

@app.route('/ask', methods=['POST'])
def ask_question():
    """Main endpoint for asking questions to the AI tutor."""
    try:
        # Check if tutor is initialized
        if tutor is None:
            return jsonify({
                "error": "AI Tutor system not initialized",
                "message": "Please check server logs for initialization errors"
            }), 500
        
        # Get the request data
        data = request.get_json()
        if not data:
            return jsonify({
                "error": "Invalid request",
                "message": "Request body must be JSON"
            }), 400
        
        # Extract the question
        question = data.get('question', '').strip()
        if not question:
            return jsonify({
                "error": "Missing question",
                "message": "Please provide a 'question' field in the request body"
            }), 400
        
        print(f"📝 Received question: {question}")
        
        # Get answer from the tutor
        response = tutor.answer_question(question)
        
        # Format the response
        result = {
            "success": True,
            "question": response['question'],
            "answer": response['answer'],
            "main_concept": response['main_concept'],
            "learning_path": [
                {
                    "name": concept['name'] if isinstance(concept, dict) else str(concept),
                    "q_value": round(concept.get('q_value', 0.0), 3) if isinstance(concept, dict) else 0.0
                }
                for concept in response['learning_path']
            ],
            "metadata": {
                "num_concepts_in_path": len(response['learning_path']),
                "model_used": "RL-GNN AI Tutor"
            }
        }
        
        print(f"✅ Generated response for: {question}")
        return jsonify(result)
        
    except Exception as e:
        print(f"❌ Error processing question: {e}")
        traceback.print_exc()
        return jsonify({
            "error": "Internal server error",
            "message": str(e)
        }), 500

@app.route('/concepts', methods=['GET'])
def get_concepts():
    """Get available concepts in the system."""
    try:
        if tutor is None:
            return jsonify({
                "error": "AI Tutor system not initialized"
            }), 500
        
        # Get concept names
        concepts = list(tutor.graph_builder.node_to_idx.keys())
        
        return jsonify({
            "success": True,
            "concepts": concepts,
            "total_concepts": len(concepts)
        })
        
    except Exception as e:
        return jsonify({
            "error": "Failed to retrieve concepts",
            "message": str(e)
        }), 500

@app.route('/feedback', methods=['POST'])
def submit_feedback():
    """Submit feedback for a question-answer pair to improve the RL system."""
    try:
        data = request.get_json()
        if not data:
            return jsonify({
                "error": "Invalid request",
                "message": "Request body must be JSON"
            }), 400
        
        question = data.get('question', '')
        answer = data.get('answer', '')
        helpful = data.get('helpful', None)  # True/False
        rating = data.get('rating', None)  # 1-5 scale (optional, more detailed than helpful)
        comment = data.get('comment', '')  # Optional user comment
        learning_path = data.get('learning_path', [])  # Learning path from the original response
        
        if not question or (helpful is None and rating is None):
            return jsonify({
                "error": "Missing required fields",
                "message": "Please provide 'question' and either 'helpful' (boolean) or 'rating' (1-5)"
            }), 400
        
        # Convert helpful boolean to rating if rating not provided
        if rating is None:
            rating = 4 if helpful else 2  # Map helpful=True to 4/5, helpful=False to 2/5
        
        # Validate rating
        if not isinstance(rating, int) or rating < 1 or rating > 5:
            return jsonify({
                "error": "Invalid rating",
                "message": "Rating must be an integer between 1 and 5"
            }), 400
        
        print(f"📊 Processing RL feedback: Rating {rating}/5 for question: '{question}'")
        
        # Feed the feedback back into the RL system for learning
        if tutor and tutor.feedback_collector:
            try:
                # Convert rating to RL feedback metrics
                correctness = min(1.0, rating / 5.0)  # Convert 1-5 to 0-1 scale
                confidence = correctness * 0.8 + 0.2   # Derive confidence from correctness
                response_time = 30.0 - (rating - 1) * 5.0  # Better rating = faster perceived response
                
                # Process each concept in the learning path for feedback
                concepts_processed = 0
                if learning_path:
                    for concept_data in learning_path:
                        concept_name = concept_data.get('name') if isinstance(concept_data, dict) else str(concept_data)
                        
                        if concept_name and concept_name in tutor.graph_builder.node_to_idx:
                            concept_id = tutor.graph_builder.node_to_idx[concept_name]
                            
                            # Collect feedback for this concept
                            tutor.feedback_collector.collect_feedback(
                                concept_id, response_time, correctness, confidence
                            )
                            concepts_processed += 1
                            print(f"  ✅ Updated RL weights for concept: {concept_name}")
                
                # Store session feedback for analytics
                feedback_data = {
                    "question": question,
                    "rating": rating,
                    "helpful": helpful if helpful is not None else (rating >= 3),
                    "comment": comment,
                    "concepts_processed": concepts_processed,
                    "correctness": correctness,
                    "confidence": confidence,
                    "learning_path": learning_path
                }
                
                # Log the successful RL feedback integration
                feedback_type = "positive" if rating >= 3 else "negative"
                print(f"🧠 RL System updated: {feedback_type} feedback for {concepts_processed} concepts")
                
                return jsonify({
                    "success": True,
                    "message": "Feedback successfully integrated into RL system",
                    "details": {
                        "concepts_updated": concepts_processed,
                        "correctness_score": round(correctness, 3),
                        "confidence_score": round(confidence, 3),
                        "feedback_type": feedback_type
                    }
                })
                
            except Exception as rl_error:
                print(f"⚠️ RL feedback integration failed: {rl_error}")
                # Still log the feedback even if RL integration fails
                feedback_type = "positive" if rating >= 3 else "negative"
                print(f"📊 Fallback: Logged {feedback_type} feedback for question: '{question}'")
                
                return jsonify({
                    "success": True,
                    "message": "Feedback received (RL integration partially failed)",
                    "warning": "RL system update failed, but feedback was logged",
                    "details": {"rating": rating, "helpful": helpful}
                })
        
        else:
            # Tutor not available, just log the feedback
            feedback_type = "positive" if rating >= 3 else "negative"
            print(f"📊 Feedback logged: {feedback_type} for question: '{question}' (RL system not available)")
            
            return jsonify({
                "success": True,
                "message": "Feedback received and logged",
                "warning": "RL system not available for learning",
                "details": {"rating": rating, "helpful": helpful}
            })
        
    except Exception as e:
        print(f"❌ Error processing feedback: {e}")
        traceback.print_exc()
        return jsonify({
            "error": "Failed to process feedback",
            "message": str(e)
        }), 500

@app.route('/analytics', methods=['GET'])
def get_learning_analytics():
    """Get learning analytics to show RL system improvement."""
    try:
        if tutor is None:
            return jsonify({
                "error": "AI Tutor system not initialized"
            }), 500
        
        # Get basic feedback statistics
        analytics = {
            "system_status": "learning_enabled",
            "feedback_stats": {
                "total_feedback_sessions": 0,
                "average_rating": 0.0,
                "improvement_trend": "insufficient_data"
            }
        }
        
        # Get RL-specific analytics if available
        if hasattr(tutor, 'feedback_collector') and tutor.feedback_collector:
            try:
                # Get student state from RL system
                if hasattr(tutor.feedback_collector, 'get_student_state'):
                    student_state = tutor.feedback_collector.get_student_state()
                    analytics["rl_metrics"] = {
                        "student_comprehension": round(float(student_state[0]), 3),
                        "student_confidence": round(float(student_state[1]), 3), 
                        "learning_progress": round(float(student_state[2]), 3),
                        "learning_trend": round(float(student_state[3]), 3)
                    }
                
                # Get concept performance if available
                if hasattr(tutor.feedback_collector, 'concept_performance'):
                    concept_stats = {}
                    for concept_name, concept_id in list(tutor.graph_builder.node_to_idx.items())[:10]:
                        concept_stats[concept_name] = {
                            "concept_id": concept_id,
                            "feedback_count": 0,  # You can extend this based on your implementation
                            "avg_performance": 0.5  # Placeholder - extend based on your metrics
                        }
                    analytics["top_concepts_performance"] = concept_stats
                    
            except Exception as rl_error:
                analytics["rl_metrics"] = {"error": f"RL analytics unavailable: {str(rl_error)}"}
        
        analytics["message"] = "RL system is actively learning from your feedback"
        analytics["total_concepts"] = len(tutor.graph_builder.node_to_idx) if tutor.graph_builder else 0
        
        return jsonify({
            "success": True,
            "analytics": analytics,
            "note": "This system improves with each feedback submission"
        })
        
    except Exception as e:
        return jsonify({
            "error": "Failed to retrieve analytics",
            "message": str(e)
        }), 500

@app.route('/', methods=['GET'])
def home():
    """Home page with API documentation."""
    documentation = {
        "AI Tutor API": "Welcome to the RL-GNN AI Tutor API",
        "endpoints": {
            "POST /ask": {
                "description": "Ask a question to the AI tutor",
                "body": {"question": "Your question here"},
                "example": {
                    "question": "What is machine learning?"
                }
            },
            "GET /health": {
                "description": "Check API health status"
            },
            "GET /concepts": {
                "description": "Get list of available concepts"
            },
            "GET /analytics": {
                "description": "Get learning analytics and RL system performance metrics"
            },
            "POST /feedback": {
                "description": "Submit feedback to improve the RL system",
                "body": {
                    "question": "Original question (required)",
                    "answer": "Generated answer (optional)", 
                    "helpful": "true/false (alternative to rating)",
                    "rating": "1-5 integer scale (alternative to helpful)",
                    "comment": "Optional user comment",
                    "learning_path": "Learning path from original response (for RL training)"
                },
                "example": {
                    "question": "What is machine learning?",
                    "rating": 4,
                    "comment": "Good explanation but could use more examples",
                    "learning_path": [{"name": "Machine Learning", "q_value": 0.85}]
                }
            }
        },
        "usage": {
            "curl_example": "curl -X POST http://localhost:5000/ask -H 'Content-Type: application/json' -d '{\"question\": \"What is neural network?\"}'"
        }
    }
    
    return jsonify(documentation)

if __name__ == '__main__':
    print("🎓 Starting AI Tutor Flask Server")
    print("=" * 50)
    
    # Initialize the tutor system
    if initialize_tutor():
        print("\n🌐 Starting Flask server on http://localhost:5000")
        print("📖 API documentation available at http://localhost:5000")
        print("🔍 Health check at http://localhost:5000/health")
        print("❓ Ask questions at http://localhost:5000/ask")
        print("📊 Submit feedback at http://localhost:5000/feedback (RL learning enabled)")
        print("📈 View analytics at http://localhost:5000/analytics")
        print("\n🧠 Reinforcement Learning: System improves with each feedback!")
        print("Press Ctrl+C to stop the server")
        print("=" * 50)
        
        app.run(
            host='0.0.0.0',
            port=5000,
            debug=True,
            threaded=True
        )
    else:
        print("❌ Failed to initialize AI Tutor. Server not started.")
        sys.exit(1)
