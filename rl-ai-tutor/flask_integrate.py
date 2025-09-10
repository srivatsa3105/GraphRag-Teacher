#!/usr/bin/env python3
"""Flask integration for Enhanced GraphRAG with RL-GNN system."""

import json
from flask import Flask, request, jsonify
from flask_cors import CORS, cross_origin
from pathlib import Path
import sys
import traceback

# Add current directory to path for imports
sys.path.append(str(Path(__file__).parent))
sys.path.append('/home/civo/ai-tutor')

from integrate import EnhancedGraphRAG

app = Flask(__name__)
# Enable CORS for specific frontend with proper configuration
CORS(app, resources={r"/*": {
    "origins": ["https://jolly-cheesecake-980a34.netlify.app", "http://localhost:3000", "http://127.0.0.1:3000","http://185.136.234.250:5173/"],
    "methods": ["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    "allow_headers": [
        "Content-Type", 
        "Authorization", 
        "Accept", 
        "Origin", 
        "X-Requested-With",
        "Access-Control-Allow-Origin",
        "Access-Control-Allow-Methods",
        "Access-Control-Allow-Headers",
        "Cache-Control"
    ],
    "supports_credentials": True,
    "max_age": 86400  # Cache preflight for 24 hours
}})
# Global enhanced RAG instance
enhanced_rag = None

def initialize_system():
    """Initialize the Enhanced GraphRAG system."""
    global enhanced_rag
    
    try:
        print("🚀 Initializing Enhanced GraphRAG with RL-GNN...")
        
        enhanced_rag = EnhancedGraphRAG(
            data_dir="/home/civo/ai-tutor/data",
            neo4j_uri="bolt://localhost:7687",
            neo4j_username="neo4j",
            neo4j_password="password123",
            use_rl_enhancement=True
        )
        print("✅ Enhanced GraphRAG system initialized successfully!")
        
        return True
        
    except Exception as e:
        print(f"❌ Failed to initialize Enhanced GraphRAG: {e}")
        traceback.print_exc()
        return False

@app.route('/health', methods=['GET', 'OPTIONS'])
@cross_origin()
def health_check():
    """Health check endpoint."""
    return jsonify({
        "status": "healthy" if enhanced_rag else "not_initialized",
        "message": "Enhanced GraphRAG Flask server is running",
        "rl_enabled": enhanced_rag.use_rl_enhancement if enhanced_rag else False,
        "system_initialized": enhanced_rag is not None
    })

@app.route('/ask', methods=['POST', 'OPTIONS'])
@cross_origin()
def ask_question():
    """Main endpoint for asking questions using Enhanced GraphRAG."""
    # Handle preflight OPTIONS request
    if request.method == 'OPTIONS':
        print("🔍 Received OPTIONS preflight request for /ask")
        return '', 200
    
    print(f"🔍 Received {request.method} request to /ask")
    print(f"🔍 Headers: {dict(request.headers)}")
    print(f"🔍 Content-Type: {request.content_type}")
    
    try:
        # Check if enhanced RAG is initialized
        if enhanced_rag is None:
            return jsonify({
                "error": "Enhanced GraphRAG system not initialized",
                "message": "Please check server logs for initialization errors"
            }), 500
        
        # Get the request data with robust JSON parsing
        try:
            data = request.get_json(force=True)
        except Exception as json_error:
            print(f"❌ JSON parsing failed: {json_error}")
            return jsonify({
                "error": "Invalid JSON format",
                "message": f"Could not parse JSON: {str(json_error)}"
            }), 400
        
        if not data:
            return jsonify({
                "error": "Empty request body",
                "message": "Request body must contain JSON data"
            }), 400
        
        # Extract the question and optional parameters
        question = data.get('question', '').strip()
        if not question:
            return jsonify({
                "error": "Missing question",
                "message": "Please provide a 'question' field in the request body"
            }), 400
        
        mode = data.get('mode', 'enhanced')  # enhanced, basic, chain
        student_level = float(data.get('student_level', 0.5))
        max_concepts = int(data.get('max_concepts', 7))
        
        # Validate parameters
        student_level = max(0.1, min(1.0, student_level))
        max_concepts = max(1, min(20, max_concepts))
        
        print(f"📝 Processing question: {question} (mode: {mode})")
        
        # Get answer using Enhanced GraphRAG
        if mode == 'basic':
            response = enhanced_rag.query_with_learning(
                question, 
                use_learning_path=False
            )
        elif mode == 'chain':
            response = enhanced_rag.explain_concept_chain(
                question, 
                max_concepts=max_concepts
            )
        else:  # enhanced mode (default)
            response = enhanced_rag.query_with_learning(
                question,
                use_learning_path=True,
                student_level=student_level,
                max_concepts=max_concepts
            )
        
        # Format learning path for response
        if 'learning_path' in response and response['learning_path']:
            formatted_path = []
            for item in response['learning_path']:
                if isinstance(item, dict):
                    formatted_path.append({
                        'name': item.get('name', ''),
                        'q_value': round(item.get('q_value', 0.0), 3)
                    })
                else:
                    formatted_path.append({'name': str(item), 'q_value': 0.0})
            response['learning_path'] = formatted_path
        
        # Format the final result
        result = {
            "success": True,
            "response": response,
            "mode_used": mode,
            "student_level": student_level if mode == 'enhanced' else None,
            "metadata": {
                "model_used": "Enhanced GraphRAG with RL-GNN",
                "enhancement_used": response.get('enhancement_used', False)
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

@app.route('/concepts', methods=['GET', 'OPTIONS'])
@cross_origin()
def get_concepts():
    """Get available concepts in the system."""
    try:
        if enhanced_rag is None or enhanced_rag.tutor is None:
            return jsonify({
                "error": "Enhanced GraphRAG system not initialized"
            }), 500
        
        # Get concept names
        concepts = list(enhanced_rag.tutor.graph_builder.node_to_idx.keys())
        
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

@app.route('/feedback', methods=['POST', 'OPTIONS'])
@cross_origin()
def submit_feedback():
    """Submit feedback for a response to improve the RL system."""
    # Handle preflight OPTIONS request
    if request.method == 'OPTIONS':
        print("🔍 Received OPTIONS preflight request for /feedback")
        return '', 200
    
    print(f"🔍 Received {request.method} request to /feedback")
    print(f"🔍 Headers: {dict(request.headers)}")
    print(f"🔍 Content-Type: {request.content_type}")
    
    try:
        if enhanced_rag is None:
            return jsonify({
                "error": "Enhanced GraphRAG system not initialized"
            }), 500
        
        # Debug: Print headers and content type
        print(f"🔍 Headers received: {dict(request.headers)}")
        print(f"🔍 Content-Type: {request.content_type}")
        print(f"🔍 Request data preview: {request.data[:100]}...")
        
        # Try to get JSON with force=True to bypass Content-Type checks
        try:
            data = request.get_json(force=True)
        except Exception as json_error:
            print(f"❌ JSON parsing failed: {json_error}")
            return jsonify({
                "error": "Invalid JSON format",
                "message": f"Could not parse JSON: {str(json_error)}"
            }), 400
        
        if not data:
            return jsonify({
                "error": "Empty request body",
                "message": "Request body must contain JSON data"
            }), 400
        
        # Extract required fields
        question = data.get('question', '')
        response = data.get('response', {})  # The full response object from /ask
        rating = data.get('rating', None)
        comment = data.get('comment', '')
        
        # Validate required fields
        if not question or not rating:
            return jsonify({
                "error": "Missing required fields",
                "message": "Please provide 'question', 'response' object, and 'rating' (1-5)"
            }), 400
        
        # Validate rating
        rating = int(rating)
        if rating < 1 or rating > 5:
            return jsonify({
                "error": "Invalid rating",
                "message": "Rating must be between 1 and 5"
            }), 400
        
        print(f"📊 Processing RL feedback: Rating {rating}/5 for question: '{question[:50]}...'")
        
        try:
            # Use the proper EnhancedGraphRAG collect_feedback method
            enhanced_rag.collect_feedback(question, response, rating, comment)
            
            feedback_type = "positive" if rating >= 3 else "negative"
            print(f"🧠 RL System updated: {feedback_type} feedback processed successfully")
            
            return jsonify({
                "success": True,
                "message": "Feedback successfully integrated into RL system",
                "details": {
                    "rating": rating,
                    "feedback_type": feedback_type,
                    "comment": comment if comment else "No comment provided"
                }
            })
            
        except Exception as rl_error:
            print(f"⚠️ RL feedback integration failed: {rl_error}")
            traceback.print_exc()
            
            return jsonify({
                "success": False,
                "message": "Failed to integrate feedback into RL system",
                "error": str(rl_error),
                "details": {"rating": rating}
            }), 500
        
    except Exception as e:
        print(f"❌ Error processing feedback: {e}")
        traceback.print_exc()
        return jsonify({
            "error": "Failed to process feedback",
            "message": str(e)
        }), 500

@app.route('/analytics', methods=['GET', 'OPTIONS'])
@cross_origin()
def get_learning_analytics():
    """Get learning analytics to show RL system improvement."""
    try:
        if enhanced_rag is None:
            return jsonify({
                "error": "Enhanced GraphRAG system not initialized"
            }), 500
        
        try:
            # Use the proper EnhancedGraphRAG get_learning_analytics method
            analytics = enhanced_rag.get_learning_analytics()
            
            return jsonify({
                "success": True,
                "analytics": analytics,
                "note": "This system improves with each feedback submission"
            })
            
        except Exception as analytics_error:
            print(f"⚠️ Analytics retrieval failed: {analytics_error}")
            
            # Fallback analytics
            fallback_analytics = {
                "system_status": "learning_enabled",
                "message": "RL system is actively learning from your feedback",
                "total_concepts": len(enhanced_rag.tutor.graph_builder.node_to_idx) if enhanced_rag.tutor else 0,
                "feedback_stats": {
                    "total_sessions": len(enhanced_rag.session_history) if hasattr(enhanced_rag, 'session_history') else 0,
                    "rl_enhancement": enhanced_rag.use_rl_enhancement
                }
            }
            
            return jsonify({
                "success": True,
                "analytics": fallback_analytics,
                "warning": "Limited analytics available"
            })
        
    except Exception as e:
        return jsonify({
            "error": "Failed to retrieve analytics",
            "message": str(e)
        }), 500

@app.route('/test-post', methods=['POST', 'OPTIONS'])
@cross_origin()
def test_post():
    """Simple test endpoint to debug POST requests."""
    if request.method == 'OPTIONS':
        print("🔍 OPTIONS request received for /test-post")
        return '', 200
    
    print(f"🔍 POST request received for /test-post")
    print(f"🔍 Headers: {dict(request.headers)}")
    print(f"🔍 Content-Type: {request.content_type}")
    print(f"🔍 Data: {request.data}")
    
    try:
        data = request.get_json(force=True)
        print(f"🔍 Parsed JSON: {data}")
        
        return jsonify({
            "success": True,
            "message": "POST request successful!",
            "received_data": data,
            "headers_received": dict(request.headers)
        })
    except Exception as e:
        print(f"❌ Error in test-post: {e}")
        return jsonify({
            "success": False,
            "error": str(e),
            "raw_data": request.data.decode() if request.data else None
        }), 400

@app.route('/', methods=['GET', 'OPTIONS'])
@cross_origin()
def home():
    """Home page with API documentation."""
    documentation = {
        "Enhanced GraphRAG API": "Welcome to the Enhanced GraphRAG with RL-GNN API",
        "description": "Sequential API for intelligent Q&A with reinforcement learning feedback",
        "workflow": [
            "1. POST /ask - Ask a question (get AI response)",
            "2. POST /feedback - Submit feedback on response (RL system learns)",
            "3. GET /analytics - View system improvements over time"
        ],
        "endpoints": {
            "POST /test-post": {
                "description": "Simple test endpoint to debug POST requests",
                "body": {
                    "message": "Any test data you want to send"
                }
            },
            "POST /ask": {
                "description": "Ask a question with different modes",
                "body": {
                    "question": "Your question (required)",
                    "mode": "enhanced|basic|chain (optional, default: enhanced)",
                    "student_level": "0.1-1.0 (optional, default: 0.5)",
                    "max_concepts": "1-20 (optional, default: 7)"
                },
                "example": {
                    "question": "What is machine learning?",
                    "mode": "enhanced",
                    "student_level": 0.7
                }
            },
            "POST /feedback": {
                "description": "Submit feedback to improve the RL system",
                "body": {
                    "question": "Original question (required)",
                    "response": "Full response object from /ask (required)",
                    "rating": "1-5 integer scale (required)",
                    "comment": "Optional user comment"
                },
                "example": {
                    "question": "What is machine learning?",
                    "response": {"answer": "...", "learning_path": [...]},
                    "rating": 4,
                    "comment": "Good but needs more examples"
                }
            },
            "GET /health": {
                "description": "Check API health and RL system status"
            },
            "GET /concepts": {
                "description": "Get list of available concepts in the knowledge graph"
            },
            "GET /analytics": {
                "description": "Get learning analytics and RL system performance metrics"
            }
        },
        "modes": {
            "enhanced": "Uses RL-optimized learning paths (default)",
            "basic": "Standard GraphRAG without RL enhancement", 
            "chain": "Break complex questions into learning steps"
        },
        "curl_examples": {
            "ask_question": "curl -X POST http://localhost:5000/ask -H 'Content-Type: application/json' -d '{\"question\": \"What is neural network?\", \"mode\": \"enhanced\"}'",
            "submit_feedback": "curl -X POST http://localhost:5000/feedback -H 'Content-Type: application/json' -d '{\"question\": \"What is neural network?\", \"response\": {...}, \"rating\": 4}'"
        }
    }
    
    return jsonify(documentation)

if __name__ == '__main__':
    print("🎓 Starting AI Tutor Flask Server")
    print("=" * 50)
    
    # Initialize the Enhanced GraphRAG system
    if initialize_system():
        print("\n🌐 Starting Enhanced GraphRAG Flask server on http://localhost:5001")
        print("⚠️  IMPORTANT: For Netlify frontend access, you need to expose this server publicly!")
        print("   Option 1: Install ngrok (https://ngrok.com) and run: ngrok http 5001")
        print("   Option 2: Deploy this server to a cloud service (Heroku, DigitalOcean, etc.)")
        print("   Then update your frontend to use the public URL instead of localhost")
        print("")
        print("📖 Local API documentation available at http://localhost:5001")
        print("🔍 Health check at http://localhost:5001/health")
        print("❓ Ask questions at http://localhost:5001/ask")
        print("📊 Submit feedback at http://localhost:5001/feedback (RL learning enabled)")
        print("📈 View analytics at http://localhost:5001/analytics")
        print("🔍 Get concepts at http://localhost:5001/concepts")
        print("\n🧠 Enhanced RL-GNN System: Learns and improves with each feedback!")
        print("📚 Supports modes: enhanced (default), basic, chain")
        print("Press Ctrl+C to stop the server")
        print("=" * 60)
        
        app.run(
            host='0.0.0.0',
            port=5001,
            debug=True,
            threaded=True
        )
    else:
        print("❌ Failed to initialize Enhanced GraphRAG system. Server not started.")
        sys.exit(1)
