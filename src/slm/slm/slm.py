import torch
import torch.nn as nn

from slm.embeddings.embeddings import SLMEmbedding
from slm.transformer.transformer import SLMTransformer


class SLM(nn.Module):

    def __init__(
        self,
        vocab_size,
        d_model,
        n_heads,
        n_transformer_block,
        max_content_len
    ):
        super().__init__()

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_transformer_block = n_transformer_block
        self.max_content_len = max_content_len

        # ---------------------------------------------
        # Token + positional embeddings
        #
        # Input:
        # (B, T)
        #
        # Output:
        # (B, T, d_model)
        # ---------------------------------------------
        self.embeddings = SLMEmbedding(
            vocab_size=self.vocab_size,
            embedding_size=self.d_model,
            max_seq_len=self.max_content_len
        )

        # ---------------------------------------------
        # Stack of Transformer blocks
        #
        # Each block:
        #
        # (B, T, d_model)
        #       ↓
        # (B, T, d_model)
        #
        # Every block has its OWN parameters.
        # ---------------------------------------------
        self.slm_transformers = nn.ModuleList([
            SLMTransformer(
                d_model=self.d_model,
                n_heads=self.n_heads
            )
            for _ in range(self.n_transformer_block)
        ])

        # Final normalization for pre-norm architecture
        self.final_layer_norm = nn.LayerNorm(
            self.d_model
        )

        # ---------------------------------------------
        # Language-model head
        #
        # d_model → vocabulary
        #
        # (B, T, d_model)
        #       ↓
        # (B, T, vocab_size)
        # ---------------------------------------------
        self.final_projection = nn.Linear(
            self.d_model,
            self.vocab_size
        )


    def forward(self, x):

        # x contains token IDs
        #
        # (B, T)
        #    ↓
        # (B, T, d_model)
        x = self.embeddings(x)

        # Pass through Transformer blocks sequentially.
        #
        # Output from block N becomes input to block N+1.
        for transformer in self.slm_transformers:
            x = transformer(x)

        # Final normalization
        #
        # (B, T, d_model)
        x = self.final_layer_norm(x)

        # Project each token representation into
        # vocabulary logits.
        #
        # (B, T, d_model)
        #       ↓
        # (B, T, vocab_size)
        logits = self.final_projection(x)

        return logits