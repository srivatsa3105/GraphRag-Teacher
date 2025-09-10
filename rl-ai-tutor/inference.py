#!/usr/bin/env python3
"""Inference system for the trained RL-GNN AI Tutor."""

import torch
import numpy as np
from pathlib import Path
from langchain_neo4j import Neo4jGraph
from langchain_ollama import ChatOllama
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

from config import *
from gnn_model import ConceptGNN, GraphBuilder
from rl_agent import RLAgent
from feedback_collector import FeedbackCollector


class TutorInference:
    """Inference system for intelligent Q&A using trained models."""
    
    def __init__(self, neo4j_graph, graph_rag_instance=None):
        """Initialize with trained models and Graph RAG."""
        self.neo4j_graph = neo4j_graph
        self.graph_rag = graph_rag_instance  # Your existing GraphRAG instance
        
        # Initialize components FIRST (before loading models)
        self.graph_builder = GraphBuilder(neo4j_graph)
        self.graph_data = self.graph_builder.build_graph_data()
        self.feedback_collector = FeedbackCollector()
        
        # Load trained models AFTER graph builder is ready
        self.load_models()
        
        # LLM for generating explanations
        self.llm = ChatOllama(
            model="qwen3:8b",  # or your preferred model
            temperature=0.3
        )
        
        # Setup prompts
        self.setup_prompts()
        
    def load_models(self):
        """Load trained GNN and RL models."""
        # Load GNN
        self.gnn = ConceptGNN(
            input_dim=128,
            hidden_dim=GNN_HIDDEN_DIM,
            output_dim=EMBEDDING_DIM
        )
        if Path('gnn_model.pth').exists():
            self.gnn.load_state_dict(torch.load('gnn_model.pth'))
            self.gnn.eval()
            print("✅ Loaded trained GNN model")
        else:
            print("⚠️ No trained GNN found, using untrained model")
        
        # Get actual number of concepts from graph
        self.num_concepts = len(self.graph_builder.node_to_idx)
        print(f"📊 Found {self.num_concepts} concepts in the graph")
        
        # Check if we can load the saved model
        state_dim = EMBEDDING_DIM * 2 + 1
        
        if Path('rl_agent.pth').exists():
            # Load checkpoint to check dimensions
            checkpoint = torch.load('rl_agent.pth')
            
            # Get the output dimension from saved model
            saved_output_dim = checkpoint['q_net']['fc3.weight'].shape[0]
            print(f"📦 Saved model has {saved_output_dim} concepts")
            
            if saved_output_dim == self.num_concepts:
                # Dimensions match, load normally
                self.rl_agent = RLAgent(state_dim, self.num_concepts)
                self.rl_agent.q_net.load_state_dict(checkpoint['q_net'])
                self.rl_agent.epsilon = 0.0
                print("✅ Loaded trained RL agent")
            else:
                # Dimension mismatch - use saved dimensions and map concepts
                print(f"⚠️ Dimension mismatch: graph has {self.num_concepts} but model has {saved_output_dim}")
                print("   Using compatibility mode...")
                
                # Create agent with saved dimensions
                self.rl_agent = RLAgent(state_dim, saved_output_dim)
                self.rl_agent.q_net.load_state_dict(checkpoint['q_net'])
                self.rl_agent.epsilon = 0.0
                
                # Store the actual trained concept count for mapping
                self.trained_concepts = saved_output_dim
                print(f"✅ Loaded RL agent in compatibility mode (using first {saved_output_dim} concepts)")
        else:
            # No saved model, create new agent
            self.rl_agent = RLAgent(state_dim, self.num_concepts)
            self.trained_concepts = self.num_concepts
            print("⚠️ No trained RL agent found, using untrained model")
    
    def setup_prompts(self):
        """Setup prompts for concept explanation."""
        self.concept_explanation_prompt = PromptTemplate(
            input_variables=["question", "concept", "context", "learning_path"],
            template="""You are an intelligent tutor. Based on the learning path suggested by the AI system,
            explain the concept in a way that answers the user's question.
            
            User Question: {question}
            
            Current Concept to Explain: {concept}
            
            Context from Knowledge Graph:
            {context}
            
            Suggested Learning Path: {learning_path}
            
            Provide a clear, educational explanation that:
            1. Directly addresses the user's question
            2. Explains the current concept
            3. Shows how it connects to other concepts in the learning path
            4. Uses simple language and examples
            
            Explanation:"""
        )
        
        self.concept_chain = self.concept_explanation_prompt | self.llm | StrOutputParser()
    
    def identify_relevant_concepts(self, question):
        """Identify concepts relevant to the question."""
        # Use Graph RAG's entity extraction if available
        if self.graph_rag:
            entities_info = self.graph_rag._extract_relevant_entities(question)
            relevant_concepts = []
            
            for line in entities_info.split('\n'):
                if line.startswith('Entity:'):
                    entity_name = line.split('Entity:')[1].split('(Type:')[0].strip()
                    if entity_name in self.graph_builder.node_to_idx:
                        relevant_concepts.append(self.graph_builder.node_to_idx[entity_name])
            
            return relevant_concepts[:5] if relevant_concepts else [0]
        
        # Fallback: simple keyword matching
        words = question.lower().split()
        relevant = []
        for word in words:
            for concept_name, idx in self.graph_builder.node_to_idx.items():
                if word in concept_name.lower():
                    relevant.append(idx)
        
        return relevant[:5] if relevant else [0]
    
    def generate_learning_path(self, question, max_concepts=5):
        """Generate optimal learning path using RL agent."""
        relevant_concepts = self.identify_relevant_concepts(question)
        
        if not relevant_concepts:
            return []
        
        learning_path = []
        visited = set()
        current_concept = relevant_concepts[0]
        
        # Simulate student state
        student_embedding = torch.zeros(EMBEDDING_DIM)
        progress = 0.0
        
        # Get the max concept index we can use (based on trained model)
        max_concept_idx = getattr(self, 'trained_concepts', self.num_concepts)
        
        for step in range(max_concepts):
            # Skip if current concept is beyond trained range
            if current_concept >= max_concept_idx:
                # Try to find an alternative concept within range
                for alt_concept in relevant_concepts:
                    if alt_concept < max_concept_idx and alt_concept not in visited:
                        current_concept = alt_concept
                        break
                else:
                    # No valid concepts in range, stop
                    break
            
            # Get concept embedding
            with torch.no_grad():
                concept_embedding = self.gnn(
                    self.graph_data.x, 
                    self.graph_data.edge_index
                )[current_concept]
            
            # Get state
            state = self.rl_agent.get_state(
                student_embedding,
                concept_embedding,
                progress
            )
            
            # Select next concept
            with torch.no_grad():
                q_values = self.rl_agent.q_net(state)
                
                # Mask visited concepts and those beyond trained range
                for v in visited:
                    if v < len(q_values):
                        q_values[v] = -float('inf')
                
                # Mask concepts beyond trained range
                for idx in range(max_concept_idx, len(q_values)):
                    q_values[idx] = -float('inf')
                
                next_concept = q_values.argmax().item()
            
            # Ensure next_concept is within valid range
            if next_concept >= self.num_concepts:
                break
            
            # Add to path
            concept_name = self.graph_builder.idx_to_node.get(
                next_concept, 
                f"Concept_{next_concept}"
            )
            learning_path.append({
                'index': next_concept,
                'name': concept_name,
                'q_value': q_values[next_concept].item()
            })
            
            visited.add(next_concept)
            current_concept = next_concept
            progress = len(visited) / max_concept_idx
            
            # Stop if we've covered main relevant concepts
            if all(c in visited for c in relevant_concepts if c < max_concept_idx):
                break
        
        return learning_path
    
    def get_concept_context(self, concept_name):
        """Get context for a concept from the knowledge graph."""
        context = ""
        
        # Get chunks mentioning this concept
        chunks = self.neo4j_graph.query(
            """
            MATCH (e:Entity {name: $concept})-[:MENTIONED_IN]->(c:Chunk)
            RETURN c.text as text
            LIMIT 3
            """,
            {"concept": concept_name}
        )
        
        for chunk in chunks:
            text = chunk['text'][:300] + "..." if len(chunk['text']) > 300 else chunk['text']
            context += f"• {text}\n"
        
        # Get related concepts
        relations = self.neo4j_graph.query(
            """
            MATCH (e1:Entity {name: $concept})-[r:RELATES]->(e2:Entity)
            RETURN e2.name as related, r.type as relation
            LIMIT 5
            """,
            {"concept": concept_name}
        )
        
        if relations:
            context += "\nRelated concepts:\n"
            for rel in relations:
                context += f"• {concept_name} → {rel['related']}\n"
        
        return context if context else "No specific context found."
    
    def answer_question(self, question):
        """Answer a question using the trained system."""
        print(f"\n🤔 Analyzing question: {question}")
        
        # Generate learning path
        learning_path = self.generate_learning_path(question)
        
        if not learning_path:
            # Fallback to Graph RAG if available
            if self.graph_rag:
                return self.graph_rag.query(question)
            else:
                return {"answer": "I couldn't identify relevant concepts for this question."}
        
        print(f"\n📚 Generated learning path with {len(learning_path)} concepts:")
        for i, concept in enumerate(learning_path, 1):
            print(f"   {i}. {concept['name']} (Q-value: {concept['q_value']:.2f})")
        
        # Get detailed explanation for the most relevant concept
        main_concept = learning_path[0]
        context = self.get_concept_context(main_concept['name'])
        
        # Generate explanation
        path_names = " → ".join([c['name'] for c in learning_path])
        
        explanation = self.concept_chain.invoke({
            "question": question,
            "concept": main_concept['name'],
            "context": context,
            "learning_path": path_names
        })
        
        return {
            "question": question,
            "answer": explanation,
            "learning_path": learning_path,
            "main_concept": main_concept['name']
        }
    
    def interactive_qa(self):
        """Interactive Q&A loop."""
        print("\n🎓 AI Tutor Ready for Questions!")
        print("=" * 50)
        print("Type 'quit' to exit, 'path' to see learning paths")
        print("=" * 50)
        
        while True:
            try:
                question = input("\n❓ Your question: ").strip()
                
                if question.lower() in ['quit', 'exit']:
                    print("👋 Goodbye!")
                    break
                
                if not question:
                    continue
                
                # Get answer
                response = self.answer_question(question)
                
                print(f"\n🤖 Answer:")
                print("-" * 40)
                print(response['answer'])
                
                # Ask for feedback
                feedback = input("\n📊 Was this helpful? (y/n/skip): ").strip().lower()
                if feedback == 'y':
                    print("✅ Great! I'll remember this approach.")
                elif feedback == 'n':
                    print("📝 Thanks for the feedback. I'll try to improve.")
                
            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")


def main():
    """Main inference function."""
    print("🚀 Starting AI Tutor Inference System")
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
    
    # Optional: Load existing Graph RAG instance
    graph_rag = None
    try:
        import sys
        sys.path.append('/home/civo/ai-tutor')
        from graph import GraphRAG  # Your existing file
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
        print("Using standalone inference")
    
    # Initialize inference system
    tutor = TutorInference(neo4j_graph, graph_rag)
    
    # Start interactive Q&A
    tutor.interactive_qa()


if __name__ == "__main__":
    main()