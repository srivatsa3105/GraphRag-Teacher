# Enhanced GraphRAG with RL-GNN Integration

This integration combines your existing **Graph RAG** system from the `ai-tutor` directory with the **RL-GNN AI Tutor** from the `rl-ai-tutor` directory, creating a hybrid policy that leverages both dynamic graph traversal and reinforcement learning from human feedback (RLHF).

## 🏗️ Architecture Overview

```
Enhanced GraphRAG System
├── Graph RAG (ai-tutor/)
│   ├── PDF Processing & Chunking
│   ├── Neo4j Knowledge Graph
│   ├── Vector Embeddings
│   └── Multi-hop Reasoning
│
├── RL-GNN System (rl-ai-tutor/)
│   ├── Graph Neural Network (GNN)
│   ├── Reinforcement Learning Agent
│   ├── Feedback Collection
│   └── Learning Path Optimization
│
└── Integration Layer (integrate.py)
    ├── Hybrid Query Processing
    ├── Adaptive Teaching
    ├── Fallback Mechanisms
    └── Continuous Learning
```

## 🚀 Key Features

### 1. **Hybrid Query Processing**
- **Standard Mode**: Uses traditional Graph RAG for knowledge retrieval
- **Enhanced Mode**: Uses RL-optimized learning paths with GNN embeddings
- **Automatic Fallback**: Falls back to Graph RAG if RL enhancement fails

### 2. **Adaptive Teaching**
- Adjusts explanation complexity based on student level (0.1-1.0)
- Provides appropriate examples and detail levels
- Tracks learning progress over time

### 3. **Concept Chain Breakdown**
- Breaks complex questions into optimal learning sequences
- Uses RL agent to determine best concept ordering
- Provides step-by-step explanations with confidence scores

### 4. **Continuous Learning**
- Collects user feedback (ratings and comments)
- Updates RL models based on human feedback
- Provides learning analytics and progress tracking

## 📦 Installation & Setup

### Prerequisites
```bash
# Install PyTorch and PyTorch Geometric
pip install torch==2.7.0+cu128 torchvision==0.18.0+cu128 torchaudio==2.7.0 -f https://download.pytorch.org/whl/torch_stable.html
pip install torch_geometric
pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.7.0+cu128.html

# Install other dependencies
pip install langchain langchain-community langchain-neo4j langchain-ollama
pip install neo4j numpy pandas matplotlib
```

### Directory Structure
```
/home/civo/
├── ai-tutor/                 # Your existing Graph RAG
│   ├── graph.py
│   ├── data/                 # PDF documents
│   └── requirements.txt
├── rl-ai-tutor/             # Your RL-GNN system
│   ├── inference.py
│   ├── gnn_model.py
│   ├── rl_agent.py
│   └── config.py
├── integrate.py             # Main integration module
├── example_usage.py         # Usage examples
└── README_INTEGRATION.md    # This file
```

## 🎯 Usage Examples

### Basic Usage
```python
from integrate import EnhancedGraphRAG

# Initialize the system
enhanced_rag = EnhancedGraphRAG(
    data_dir="/home/civo/ai-tutor/data",
    use_rl_enhancement=True
)

# Ask a question with RL enhancement
response = enhanced_rag.query_with_learning(
    "What is Newton's second law?",
    use_learning_path=True,
    student_level=0.5
)

print(response['answer'])
print(f"Learning path: {response.get('learning_path', [])}")
```

### Concept Chain Breakdown
```python
# Break down complex questions
chain_response = enhanced_rag.explain_concept_chain(
    "How do electromagnetic waves propagate through different media?",
    max_concepts=5
)

for explanation in chain_response['explanations']:
    print(f"Step {explanation['step']}: {explanation['concept']}")
    print(f"Confidence: {explanation['confidence']:.2f}")
```

### Adaptive Teaching
```python
# Teach at different levels
beginner_response = enhanced_rag.adaptive_teaching("quantum mechanics", student_level=0.2)
advanced_response = enhanced_rag.adaptive_teaching("quantum mechanics", student_level=0.8)

print(f"Beginner: {beginner_response['teaching_approach']}")
print(f"Advanced: {advanced_response['teaching_approach']}")
```

### Interactive Session
```python
# Start interactive learning session
enhanced_rag.interactive_learning_session()

# Available commands:
# 'basic <question>' - Use standard GraphRAG
# 'enhanced <question>' - Use RL-enhanced paths
# 'chain <question>' - Break down into learning steps
# 'teach <topic> <level>' - Adaptive teaching
# 'analytics' - View learning analytics
```

## 🔧 Configuration

### Neo4j Setup
```python
# Default configuration
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "password123"
```

### Model Parameters
```python
# GNN Configuration
EMBEDDING_DIM = 128
GNN_HIDDEN_DIM = 256
GNN_NUM_LAYERS = 2

# RL Configuration
LEARNING_RATE = 0.001
BATCH_SIZE = 32
GAMMA = 0.95  # Discount factor
EPSILON_START = 1.0
EPSILON_END = 0.01
```

## 🎮 Interactive Commands

When running the interactive session, you can use these commands:

| Command | Description | Example |
|---------|-------------|---------|
| `basic <question>` | Use standard GraphRAG | `basic What is energy?` |
| `enhanced <question>` | Use RL-enhanced learning | `enhanced Explain thermodynamics` |
| `chain <question>` | Break into learning steps | `chain How do batteries work?` |
| `teach <topic> <level>` | Adaptive teaching | `teach gravity 0.3` |
| `analytics` | View learning analytics | `analytics` |
| `quit` | Exit the session | `quit` |

## 📊 Learning Analytics

The system tracks various metrics:

- **Total Sessions**: Number of learning interactions
- **Average Rating**: User satisfaction (1-5 scale)
- **Enhancement Usage Rate**: Percentage using RL features
- **Response Type Distribution**: Usage of different reasoning modes
- **Top Concepts**: Most frequently accessed concepts
- **Learning Trend**: Improvement over time
- **Student State**: Comprehension, confidence, and progress

## 🔄 Feedback Loop

The system implements a continuous learning loop:

1. **User Query** → System processes with hybrid approach
2. **Response Generation** → Uses optimal combination of GraphRAG and RL-GNN
3. **User Feedback** → Collects ratings and comments
4. **Model Updates** → RL agent learns from feedback
5. **Improved Responses** → Better future performance

## 🛠️ Troubleshooting

### Common Issues

1. **Neo4j Connection Failed**
   ```bash
   # Start Neo4j
   docker run -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/password123 neo4j:latest
   ```

2. **No PDF Documents Found**
   ```bash
   # Ensure PDFs are in the correct directory
   ls /home/civo/ai-tutor/data/*.pdf
   ```

3. **RL Models Not Found**
   ```bash
   # Train the models first
   cd /home/civo/rl-ai-tutor
   python train.py
   ```

4. **CUDA Issues**
   ```bash
   # Check CUDA availability
   python -c "import torch; print(torch.cuda.is_available())"
   ```

### Performance Optimization

- **GPU Usage**: The system automatically uses CUDA if available
- **Batch Processing**: Processes multiple queries efficiently
- **Caching**: Caches embeddings and frequent queries
- **Fallback**: Graceful degradation when components fail

## 🔬 Advanced Features

### Custom Student Models
```python
# Implement custom student behavior
class CustomStudent:
    def __init__(self, learning_style="visual"):
        self.learning_style = learning_style
    
    def get_preference(self):
        return {"examples": True, "diagrams": True}
```

### Custom Reward Functions
```python
# Define custom reward shaping
def custom_reward(feedback):
    base_reward = feedback['comprehension']
    if feedback['response_time'] < 10:
        base_reward += 0.2  # Bonus for quick understanding
    return base_reward
```

### Multi-Modal Integration
```python
# Extend for images, videos, etc.
enhanced_rag.add_modality("image", image_processor)
enhanced_rag.add_modality("video", video_processor)
```

## 📈 Future Enhancements

- **Multi-Agent Learning**: Multiple RL agents for different subjects
- **Personalization**: Individual student models and preferences
- **Multi-Modal**: Support for images, videos, and interactive content
- **Distributed Training**: Scale across multiple GPUs/nodes
- **Real-Time Adaptation**: Dynamic model updates during sessions

## 🤝 Contributing

To extend the system:

1. **Add New Reasoning Modes**: Implement in `integrate.py`
2. **Enhance GNN Architecture**: Modify `gnn_model.py`
3. **Improve RL Algorithms**: Update `rl_agent.py`
4. **Add Feedback Mechanisms**: Extend `feedback_collector.py`

## 📄 License

This integration builds upon your existing GraphRAG and RL-AI-Tutor systems. Please ensure compliance with all relevant licenses and dependencies.

---

**Happy Learning! 🎓✨**

The Enhanced GraphRAG system represents the cutting edge of AI-powered education, combining the best of knowledge graphs, neural networks, and reinforcement learning to create truly adaptive and intelligent tutoring experiences.
