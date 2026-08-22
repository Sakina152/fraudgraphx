# FraudGraphX

Graph Neural Network-based detection of financial fraud rings and suspicious transaction networks.

## Problem

Traditional transaction-level fraud detection evaluates transactions independently. 
This can miss coordinated fraud involving multiple accounts.

FraudGraphX models financial transactions as a graph and uses Graph Neural Networks 
to identify suspicious accounts and coordinated fraud patterns.

## Planned Approach

- Dataset: PaySim
- Graph representation: Account transaction network
- Baselines: Logistic Regression, Random Forest, XGBoost
- GNN models: GCN and GAT
- Graph analysis: NetworkX
- Framework: PyTorch Geometric
- Dashboard: Streamlit

## Status

🚧 Project under development