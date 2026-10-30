import torch
import torch.nn as nn

class SLMEmbedding(nn.Module):
    def __init__(
        self,
        vocab_size,
        embedding_size=15,
        max_seq_len=512
    ):
        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size,
            embedding_size
        )

        self.position_embedding = nn.Embedding(
            max_seq_len,
            embedding_size
        )

    def forward(self, tokens):
        # tokens: [batch_size, seq_len]

        seq_len = tokens.shape[1]

        positions = torch.arange(
            seq_len,
            device=tokens.device
        )

        token_embeddings = self.token_embedding(tokens)
        position_embeddings = self.position_embedding(positions)

        return token_embeddings + position_embeddings
    
    def _get_token_embeddings(self):
        return self.token_embedding
    
    def _get_position_embeddings(self):
        return self.position_embedding