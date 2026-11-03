import math
import torch
import torch.nn as nn


class SLMAttention(nn.Module):

    def __init__(self, in_dim, out_dim=15):
        super().__init__()

        # -------------------------------------------------
        # in_dim:
        #   Dimension of the input token embeddings.
        #
        # out_dim:
        #   Dimension of Query, Key, and Value vectors.
        #
        # Example:
        #   in_dim  = 10
        #   out_dim = 15
        # -------------------------------------------------

        self.out_dim = out_dim

        # -------------------------------------------------
        # Learnable projection layers
        # -------------------------------------------------
        #
        # Each token embedding is projected into:
        #
        # Query  → "What am I looking for?"
        # Key    → "What information do I represent?"
        # Value  → "What information should I provide?"
        #
        # Each Linear layer performs:
        #
        #   in_dim → out_dim
        #
        # If:
        #
        #   x.shape = (B, T, in_dim)
        #
        # then:
        #
        #   q.shape = (B, T, out_dim)
        #   k.shape = (B, T, out_dim)
        #   v.shape = (B, T, out_dim)
        # -------------------------------------------------

        self.wq = nn.Linear(in_dim, out_dim)
        self.wk = nn.Linear(in_dim, out_dim)
        self.wv = nn.Linear(in_dim, out_dim)


    def forward(self, x):
        """
        x shape:

            (B, T, in_dim)

        where:

            B = batch size
            T = sequence length / number of tokens
            in_dim = token embedding dimension

        Example:

            B = 2
            T = 5
            in_dim = 10

            x.shape = (2, 5, 10)
        """


        # =================================================
        # 1. PROJECT INPUT INTO Q, K, V
        # =================================================
        #
        # Input:
        #
        #     x
        #     (B, T, in_dim)
        #
        # Linear projection operates on the LAST dimension.
        #
        # Therefore:
        #
        #     (B, T, in_dim)
        #            ↓
        #        Linear layer
        #            ↓
        #     (B, T, out_dim)
        #
        #
        # Example:
        #
        #     x = (2, 5, 10)
        #
        #             ↓
        #
        #     q = (2, 5, 15)
        #     k = (2, 5, 15)
        #     v = (2, 5, 15)
        #
        #
        # Important:
        #
        # Tokens DO NOT interact here.
        #
        # Each token embedding is independently projected
        # through the same learned weight matrices.
        # =================================================

        q = self.wq(x)
        k = self.wk(x)
        v = self.wv(x)


        # =================================================
        # 2. COMPUTE QK^T
        # =================================================
        #
        # This is where tokens start interacting.
        #
        # q:
        #
        #     (B, T, out_dim)
        #
        # Example:
        #
        #     (2, 5, 15)
        #
        #
        # k:
        #
        #     (B, T, out_dim)
        #
        # Example:
        #
        #     (2, 5, 15)
        #
        #
        # We transpose the last two dimensions of K:
        #
        #     k.transpose(-2, -1)
        #
        # so:
        #
        #     (B, T, out_dim)
        #
        # becomes:
        #
        #     (B, out_dim, T)
        #
        #
        # Example:
        #
        #     (2, 5, 15)
        #
        # becomes:
        #
        #     (2, 15, 5)
        #
        #
        # Now matrix multiplication:
        #
        #     Q              K^T
        #
        # (2, 5, 15) @ (2, 15, 5)
        #
        #              ↓
        #
        #         (2, 5, 5)
        #
        #
        # Each element represents:
        #
        #     Query_i · Key_j
        #
        # In other words:
        #
        # "How relevant is token j to token i?"
        #
        #
        # Conceptually:
        #
        #               KEYS
        #
        #             K1 K2 K3 K4 K5
        #
        # Query Q1     *  *  *  *  *
        # Query Q2     *  *  *  *  *
        # Query Q3     *  *  *  *  *
        # Query Q4     *  *  *  *  *
        # Query Q5     *  *  *  *  *
        #
        # =================================================

        similarity = torch.matmul(
            q,
            k.transpose(-2, -1)
        )

        # Shape:
        #
        #     (B, T, T)
        #
        # Example:
        #
        #     (2, 5, 5)


        # =================================================
        # 3. SCALE THE ATTENTION SCORES
        # =================================================
        #
        # Scaled dot-product attention uses:
        #
        #                QK^T
        #         ------------------
        #              sqrt(d_k)
        #
        #
        # Here:
        #
        #     d_k = out_dim
        #
        #
        # Why scale?
        #
        # As the dimension of Q and K increases,
        # their dot products can become large.
        #
        # Large values can make softmax extremely sharp,
        # which can lead to poor gradients.
        #
        # Dividing by sqrt(d_k) keeps the values in a
        # more reasonable range.
        #
        #
        # If:
        #
        #     out_dim = 15
        #
        # then:
        #
        #     sqrt(15) ≈ 3.87
        #
        # =================================================

        scaled_similarity = (
            similarity / math.sqrt(self.out_dim)
        )

        # Shape does NOT change:
        #
        #     (B, T, T)
        #
        # Example:
        #
        #     (2, 5, 5)


        # =================================================
        # 4. CREATE THE CAUSAL MASK
        # =================================================
        #
        # In GPT-style autoregressive attention,
        # a token must NOT look at future tokens.
        #
        #
        # For:
        #
        #     T = 5
        #
        # we want:
        #
        #     1 0 0 0 0
        #     1 1 0 0 0
        #     1 1 1 0 0
        #     1 1 1 1 0
        #     1 1 1 1 1
        #
        #
        # Meaning:
        #
        # Query 1 can attend → Token 1
        #
        # Query 2 can attend → Tokens 1,2
        #
        # Query 3 can attend → Tokens 1,2,3
        #
        # Query 4 can attend → Tokens 1,2,3,4
        #
        # Query 5 can attend → Tokens 1,2,3,4,5
        #
        #
        # Future positions contain 0.
        #
        # Allowed positions contain 1.
        # =================================================

        T = x.shape[1]

        mask = torch.tril(
            torch.ones(
                T,
                T,
                device=x.device,
                dtype=torch.bool
            )
        )

        # mask shape:
        #
        #     (T, T)
        #
        # Example:
        #
        #     (5, 5)


        # =================================================
        # 5. APPLY THE CAUSAL MASK
        # =================================================
        #
        # scaled_similarity has shape:
        #
        #     (B, T, T)
        #
        # mask has shape:
        #
        #     (T, T)
        #
        #
        # PyTorch broadcasts the mask across B.
        #
        #
        # Example BEFORE masking:
        #
        #     0.5   0.8   1.2   0.2   0.9
        #     0.7   1.1   0.6   0.3   1.4
        #     0.2   0.9   1.3   0.8   0.4
        #     ...
        #
        #
        # After causal masking:
        #
        #     0.5   -inf  -inf  -inf  -inf
        #
        #     0.7    1.1  -inf  -inf  -inf
        #
        #     0.2    0.9   1.3  -inf  -inf
        #
        #     ...
        #
        #
        # We replace forbidden positions with -infinity.
        #
        # This is important because:
        #
        #     exp(-infinity) = 0
        #
        #
        # Therefore after softmax, future positions
        # receive exactly zero attention.
        # =================================================

        scaled_similarity = scaled_similarity.masked_fill(
            ~mask,
            float("-inf")
        )

        # Shape still:
        #
        #     (B, T, T)
        #
        # Example:
        #
        #     (2, 5, 5)


        # =================================================
        # 6. SOFTMAX → ATTENTION WEIGHTS
        # =================================================
        #
        # Softmax converts similarity scores into
        # probabilities / weights.
        #
        #
        # dim=-1 means:
        #
        # Apply softmax across the LAST dimension.
        #
        #
        # In our attention matrix:
        #
        #               KEYS
        #
        #             K1 K2 K3 K4 K5
        #
        # Query Q1     → softmax across this row
        #
        # Query Q2     → softmax across this row
        #
        # Query Q3     → softmax across this row
        #
        # ...
        #
        #
        # Example:
        #
        # Before softmax:
        #
        #     [0.5, 1.2, -inf, -inf, -inf]
        #
        #
        # After softmax:
        #
        #     [0.332, 0.668, 0, 0, 0]
        #
        #
        # Therefore:
        #
        #     Token 2 gives:
        #
        #         33.2% attention → Token 1
        #         66.8% attention → Token 2
        #          0.0% attention → future tokens
        #
        #
        # Every row sums to 1.
        # =================================================

        attention_weights = torch.softmax(
            scaled_similarity,
            dim=-1
        )

        # Shape:
        #
        #     (B, T, T)
        #
        # Example:
        #
        #     (2, 5, 5)


        # =================================================
        # 7. MULTIPLY ATTENTION WEIGHTS BY VALUES
        # =================================================
        #
        # Now that we know WHO each token should pay
        # attention to, we retrieve information from V.
        #
        #
        # attention_weights:
        #
        #     (B, T, T)
        #
        # Example:
        #
        #     (2, 5, 5)
        #
        #
        # v:
        #
        #     (B, T, out_dim)
        #
        # Example:
        #
        #     (2, 5, 15)
        #
        #
        # Matrix multiplication:
        #
        #     (B, T, T)
        #
        #          @
        #
        #     (B, T, out_dim)
        #
        #          ↓
        #
        #     (B, T, out_dim)
        #
        #
        # Example:
        #
        #     (2, 5, 5)
        #
        #          @
        #
        #     (2, 5, 15)
        #
        #          ↓
        #
        #     (2, 5, 15)
        #
        #
        # Each output token is now a weighted combination
        # of the Value vectors it is allowed to access.
        #
        #
        # Example:
        #
        # If Token 3 has attention:
        #
        #     [0.2, 0.3, 0.5, 0, 0]
        #
        # then:
        #
        # output_token3 =
        #
        #       0.2 * V1
        #     + 0.3 * V2
        #     + 0.5 * V3
        #     + 0.0 * V4
        #     + 0.0 * V5
        #
        # Future information cannot enter the output.
        # =================================================

        output = torch.matmul(
            attention_weights,
            v
        )

        # Final shape:
        #
        #     (B, T, out_dim)
        #
        # Example:
        #
        #     (2, 5, 15)


        # =================================================
        # FINAL FLOW
        # =================================================
        #
        # x
        # (B, T, in_dim)
        #
        #       ↓
        #
        # Q, K, V projections
        #
        #       ↓
        #
        # Q = (B, T, out_dim)
        # K = (B, T, out_dim)
        # V = (B, T, out_dim)
        #
        #       ↓
        #
        # Q @ K^T
        #
        #       ↓
        #
        # (B, T, T)
        #
        #       ↓
        #
        # divide by sqrt(out_dim)
        #
        #       ↓
        #
        # causal mask
        #
        #       ↓
        #
        # future positions = -inf
        #
        #       ↓
        #
        # softmax(dim=-1)
        #
        #       ↓
        #
        # attention_weights
        # (B, T, T)
        #
        #       ↓
        #
        # attention_weights @ V
        #
        #       ↓
        #
        # output
        # (B, T, out_dim)
        #
        # =================================================

        return output