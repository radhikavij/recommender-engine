## Problem

Build a recommendation system that suggests products to users
based on their historical interactions.

The system will be trained on the Amazon Reviews dataset.

Goal:
Predict items a user is likely to interact with next for Books categories.

Evaluation:
Primary
- NDCG@10

Secondary
- Recall@10
- MAP@10

Dataset: Amazon Reviews (Books)
Interactions: user_id, parent_asin, rating, timestamp

Success criteria:

Popularity baseline: NDCG@10 ≈ 0.03–0.05
Target models: NDCG@10 > 0.10