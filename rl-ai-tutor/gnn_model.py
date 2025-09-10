#!/usr/bin/env python3
"""Graph Neural Network for concept representation learning."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool
from torch_geometric.data import Data
import numpy as np


class ConceptGNN(nn.Module):
    """GNN for learning concept embeddings from knowledge graph."""
    
    def __init__(self, input_dim, hidden_dim, output_dim, num_heads=4):
        super(ConceptGNN, self).__init__()
        
        # Graph Attention layers
        self.gat1 = GATConv(input_dim, hidden_dim, heads=num_heads, dropout=0.2)
        self.gat2 = GATConv(hidden_dim * num_heads, output_dim, heads=1, concat=False)
        
        self.dropout = nn.Dropout(0.2)
        
    def forward(self, x, edge_index, batch=None):
        """Forward pass through GNN.
        
        Args:
            x: Node features [num_nodes, input_dim]
            edge_index: Graph connectivity [2, num_edges]
            batch: Batch assignment for nodes
        """
        # First GAT layer
        x = self.gat1(x, edge_index)
        x = F.elu(x)
        x = self.dropout(x)
        
        # Second GAT layer
        x = self.gat2(x, edge_index)
        
        # Global pooling if batch is provided
        if batch is not None:
            x = global_mean_pool(x, batch)
            
        return x
    
    def get_concept_embedding(self, concept_id, graph_data):
        """Get embedding for a specific concept."""
        with torch.no_grad():
            embeddings = self.forward(graph_data.x, graph_data.edge_index)
            return embeddings[concept_id]


class GraphBuilder:
    """Builds PyTorch Geometric graph from Neo4j data."""
    
    def __init__(self, neo4j_graph):
        self.graph = neo4j_graph
        self.node_to_idx = {}
        self.idx_to_node = {}
        
    def build_graph_data(self):
        """Convert Neo4j graph to PyTorch Geometric Data object."""
        # Get all entities
        entities = self.graph.query(
            "MATCH (e:Entity) RETURN e.name as name, e.type as type"
        )
        
        # Create node mapping
        for i, entity in enumerate(entities):
            self.node_to_idx[entity['name']] = i
            self.idx_to_node[i] = entity['name']
        
        num_nodes = len(entities)
        
        # Initialize random features (in production, use actual features)
        node_features = torch.randn(num_nodes, 128)
        
        # Get edges
        relationships = self.graph.query(
            "MATCH (e1:Entity)-[r:RELATES]->(e2:Entity) "
            "RETURN e1.name as source, e2.name as target"
        )
        
        edge_list = []
        for rel in relationships:
            if rel['source'] in self.node_to_idx and rel['target'] in self.node_to_idx:
                src_idx = self.node_to_idx[rel['source']]
                tgt_idx = self.node_to_idx[rel['target']]
                edge_list.append([src_idx, tgt_idx])
                edge_list.append([tgt_idx, src_idx])  # Make undirected
        
        if edge_list:
            edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
        
        return Data(x=node_features, edge_index=edge_index)