import math

import torch
import torch.nn as nn


class SLMAttention(nn.Module):

    def __init__(self, in_dim, out_dim=60, n_heads=4):
        super().__init__()

        # -------------------------------------------------
        # Multi-head configuration
        # -------------------------------------------------
        #
        # Example:
        #
        #   out_dim = 60
        #   n_heads = 4
        #
        # Therefore:
        #
        #   head_dim = 60 / 4 = 15
        #
        # Each attention head works on 15 dimensions.
        # -------------------------------------------------

        assert out_dim % n_heads == 0, (
            "out_dim must be divisible by n_heads"
        )

        self.out_dim = out_dim
        self.n_heads = n_heads
        self.head_dim = out_dim // n_heads

        # -------------------------------------------------
        # Q, K, V projections
        # -------------------------------------------------
        #
        # Each layer projects:
        #
        #   in_dim -> out_dim
        #
        # If:
        #
        #   x = (B, T, in_dim)
        #
        # then initially:
        #
        #   q = (B, T, out_dim)
        #   k = (B, T, out_dim)
        #   v = (B, T, out_dim)
        #
        # The heads will be split AFTER these projections.
        # -------------------------------------------------

        self.wq = nn.Linear(in_dim, out_dim)
        self.wk = nn.Linear(in_dim, out_dim)
        self.wv = nn.Linear(in_dim, out_dim)

        # -------------------------------------------------
        # Final output projection
        # -------------------------------------------------
        #
        # After attention, all heads are concatenated:
        #
        #   (B, H, T, head_dim)
        #
        #           ↓
        #
        #   (B, T, out_dim)
        #
        # This projection allows information from the
        # different heads to be mixed together.
        # -------------------------------------------------

        self.wo = nn.Linear(out_dim, out_dim)

    def forward(self, x):
        """
        x:
            (B, T, in_dim)

        returns:
            (B, T, out_dim)
        """

        # -------------------------------------------------
        # Get dimensions from the CURRENT input.
        #
        # B and T belong here instead of __init__ because
        # different forward passes can have different
        # batch sizes and sequence lengths.
        # -------------------------------------------------

        B, T, _ = x.shape

        # =================================================
        # 1. PROJECT INTO Q, K, V
        # =================================================
        #
        # x:
        #
        #   (B, T, in_dim)
        #
        #          ↓ Linear
        #
        # q, k, v:
        #
        #   (B, T, out_dim)
        #
        # Example:
        #
        #   (2, 5, 60)
        # =================================================

        q = self.wq(x)
        k = self.wk(x)
        v = self.wv(x)

        # =================================================
        # 2. SPLIT INTO ATTENTION HEADS
        # =================================================
        #
        # Suppose:
        #
        #   out_dim  = 60
        #   n_heads  = 4
        #   head_dim = 15
        #
        # First reshape:
        #
        #   (B, T, 60)
        #
        #       ↓
        #
        #   (B, T, 4, 15)
        #
        # Then transpose T and H:
        #
        #   (B, T, 4, 15)
        #
        #       ↓
        #
        #   (B, 4, T, 15)
        #
        # Final convention:
        #
        #   (B, H, T, head_dim)
        #
        # Each head can now perform attention independently.
        # =================================================

        q = q.reshape(
            B,
            T,
            self.n_heads,
            self.head_dim,
        ).transpose(1, 2)

        k = k.reshape(
            B,
            T,
            self.n_heads,
            self.head_dim,
        ).transpose(1, 2)

        v = v.reshape(
            B,
            T,
            self.n_heads,
            self.head_dim,
        ).transpose(1, 2)

        # Current shapes:
        #
        # q = (B, H, T, head_dim)
        # k = (B, H, T, head_dim)
        # v = (B, H, T, head_dim)

        # =================================================
        # 3. COMPUTE QK^T
        # =================================================
        #
        # q:
        #
        #   (B, H, T, head_dim)
        #
        # k.transpose(-2, -1):
        #
        #   (B, H, head_dim, T)
        #
        # Therefore:
        #
        #   (B,H,T,head_dim)
        #           @
        #   (B,H,head_dim,T)
        #
        #           ↓
        #
        #   (B,H,T,T)
        #
        # Each head now has its OWN T x T attention matrix.
        # =================================================

        similarity = torch.matmul(
            q,
            k.transpose(-2, -1),
        )

        # similarity:
        #
        #   (B, H, T, T)

        # =================================================
        # 4. SCALE
        # =================================================
        #
        # IMPORTANT:
        #
        # We divide by sqrt(head_dim), NOT sqrt(out_dim).
        #
        # Why?
        #
        # Each individual attention head computes its
        # dot product over head_dim dimensions.
        #
        # Example:
        #
        #   out_dim  = 60
        #   n_heads  = 4
        #   head_dim = 15
        #
        # Therefore divide by:
        #
        #   sqrt(15)
        #
        # NOT:
        #
        #   sqrt(60)
        # =================================================

        scaled_similarity = (
            similarity / math.sqrt(self.head_dim)
        )

        # Shape:
        #
        #   (B, H, T, T)

        # =================================================
        # 5. CREATE CAUSAL MASK
        # =================================================
        #
        # For T = 5:
        #
        #   1 0 0 0 0
        #   1 1 0 0 0
        #   1 1 1 0 0
        #   1 1 1 1 0
        #   1 1 1 1 1
        #
        # Shape:
        #
        #   (T, T)
        #
        # The same mask will automatically broadcast across:
        #
        #   B = batches
        #   H = heads
        # =================================================

        mask = torch.tril(
            torch.ones(
                T,
                T,
                device=x.device,
                dtype=torch.bool,
            )
        )

        # =================================================
        # 6. APPLY CAUSAL MASK
        # =================================================
        #
        # scores:
        #
        #   (B, H, T, T)
        #
        # mask:
        #
        #         (T, T)
        #
        # PyTorch broadcasts the mask across B and H.
        #
        # Future-token scores become -inf.
        #
        # After softmax:
        #
        #   exp(-inf) = 0
        #
        # so future tokens receive zero attention.
        # =================================================

        scaled_similarity = scaled_similarity.masked_fill(
            ~mask,
            float("-inf"),
        )

        # =================================================
        # 7. SOFTMAX
        # =================================================
        #
        # Apply softmax across the KEY/token dimension.
        #
        # Each:
        #
        #   batch
        #     ↓
        #   head
        #     ↓
        #   query token
        #
        # gets a probability distribution over the tokens
        # it is allowed to attend to.
        #
        # Shape stays:
        #
        #   (B, H, T, T)
        # =================================================

        attention_weights = torch.softmax(
            scaled_similarity,
            dim=-1,
        )

        # =================================================
        # 8. ATTENTION WEIGHTS @ VALUES
        # =================================================
        #
        # attention_weights:
        #
        #   (B, H, T, T)
        #
        # v:
        #
        #   (B, H, T, head_dim)
        #
        # Therefore:
        #
        #   (B,H,T,T)
        #       @
        #   (B,H,T,head_dim)
        #
        #       ↓
        #
        #   (B,H,T,head_dim)
        #
        # Each head now contains its own contextualized
        # representation.
        # =================================================

        output = torch.matmul(
            attention_weights,
            v,
        )

        # Example:
        #
        #   (B, 4, T, 15)

        # =================================================
        # 9. MERGE THE HEADS
        # =================================================
        #
        # Currently:
        #
        #   (B, H, T, head_dim)
        #
        # Example:
        #
        #   (B, 4, T, 15)
        #
        # Move T before H:
        #
        #   (B, T, H, head_dim)
        #
        # Example:
        #
        #   (B, T, 4, 15)
        #
        # Then merge:
        #
        #   H * head_dim = out_dim
        #
        #   4 * 15 = 60
        #
        # Therefore:
        #
        #   (B, T, 4, 15)
        #
        #          ↓
        #
        #   (B, T, 60)
        # =================================================

        output = output.transpose(1, 2)

        output = output.reshape(
            B,
            T,
            self.out_dim,
        )

        # =================================================
        # 10. FINAL OUTPUT PROJECTION
        # =================================================
        #
        # Right now the representation is effectively:
        #
        #   [Head1 | Head2 | Head3 | Head4]
        #
        # The final learned projection lets information
        # from those heads interact/mix.
        #
        #   (B,T,out_dim)
        #
        #          ↓ Wo
        #
        #   (B,T,out_dim)
        # =================================================

        output = self.wo(output)

        return output