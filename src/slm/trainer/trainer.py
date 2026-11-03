from slm.tokenizer.bpe import BPE
from slm.dataset.dataset import SLMDataset
from slm.slm.slm import SLM

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


class SLMTrainer:

    def __init__(
        self,
        num_merges=100,
        context_length=32,
        d_model=64,
        n_heads=4,
        n_transformer_blocks=2,
        batch_size=8,
        epochs=100,
        learning_rate=3e-4,
        weight_decay=0.01,
        max_grad_norm=1.0,
        device=None
    ):
        # ---------------------------------------------
        # Store configuration
        # ---------------------------------------------

        self.num_merges = num_merges
        self.context_length = context_length
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_transformer_blocks = n_transformer_blocks

        self.batch_size = batch_size
        self.epochs = epochs
        self.learning_rate = learning_rate

        self.weight_decay = weight_decay
        self.max_grad_norm = max_grad_norm

        # ---------------------------------------------
        # Validate configuration
        # ---------------------------------------------

        if context_length < 1:
            raise ValueError(
                "context_length must be at least 1."
            )

        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by "
                f"n_heads ({n_heads})."
            )

        # ---------------------------------------------
        # Select device
        # ---------------------------------------------

        if device is None:
            self.device = torch.device(
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )
        else:
            self.device = torch.device(device)

        # ---------------------------------------------
        # These will be created during training
        # ---------------------------------------------

        self.tokenizer = None
        self.model = None

        self.optimizer = None
        self.loss_function = None

        self.loss_history = []


    # =================================================
    # TRAIN
    # =================================================

    def train(self, text):

        if not text or not text.strip():
            raise ValueError(
                "Training text cannot be empty."
            )

        print(f"Using device: {self.device}")

        # ---------------------------------------------
        # 1. Train tokenizer
        # ---------------------------------------------

        self.tokenizer = BPE(
            num_merges=self.num_merges
        )

        self.tokenizer.train(
            text=text
        )

        # ---------------------------------------------
        # 2. Encode training data
        # ---------------------------------------------

        token_ids = self.tokenizer.encode(
            text=text
        )

        if len(token_ids) <= self.context_length:
            raise ValueError(
                "Encoded training text must contain "
                "more tokens than context_length. "
                f"Token count={len(token_ids)}, "
                f"context_length={self.context_length}"
            )

        # ---------------------------------------------
        # 3. Find vocabulary size
        # ---------------------------------------------

        vocab_size = len(
            self.tokenizer.byte_token_id_mapping
        )

        print(f"Vocabulary size: {vocab_size}")
        print(f"Encoded tokens: {len(token_ids)}")

        # ---------------------------------------------
        # 4. Create dataset
        # ---------------------------------------------
        #
        # Dataset should create:
        #
        # x:
        #
        # [t0, t1, t2, t3]
        #
        # y:
        #
        # [t1, t2, t3, t4]
        #
        # ---------------------------------------------

        dataset = SLMDataset(
            dataset=token_ids,
            context_length=self.context_length
        )

        # ---------------------------------------------
        # 5. Create DataLoader
        # ---------------------------------------------

        dataloader = DataLoader(
            dataset=dataset,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=False
        )

        # ---------------------------------------------
        # 6. Create SLM
        # ---------------------------------------------

        self.model = SLM(
            vocab_size=vocab_size,
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_transformer_block=(
                self.n_transformer_blocks
            ),
            max_content_len=self.context_length
        ).to(self.device)

        # ---------------------------------------------
        # 7. Loss function
        # ---------------------------------------------

        self.loss_function = nn.CrossEntropyLoss()

        # ---------------------------------------------
        # 8. Optimizer
        # ---------------------------------------------

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )

        # Reset loss history if train() is called again.
        self.loss_history = []

        # ---------------------------------------------
        # 9. Put model into training mode
        # ---------------------------------------------

        self.model.train()

        # =============================================
        # 10. TRAINING LOOP
        # =============================================

        for epoch in range(self.epochs):

            total_loss = 0.0
            total_batches = 0

            for x, y in dataloader:

                # -------------------------------------
                # Move data to CPU/GPU
                # -------------------------------------
                #
                # x: (B, T)
                # y: (B, T)

                x = x.long().to(self.device)
                y = y.long().to(self.device)

                # -------------------------------------
                # Clear old gradients
                # -------------------------------------

                self.optimizer.zero_grad(
                    set_to_none=True
                )

                # -------------------------------------
                # Forward pass
                # -------------------------------------
                #
                # (B, T)
                #
                #     ↓ SLM
                #
                # (B, T, vocab_size)

                logits = self.model(x)

                # -------------------------------------
                # Calculate loss
                # -------------------------------------
                #
                # CrossEntropyLoss wants:
                #
                # predictions:
                #
                # (N, vocab_size)
                #
                # targets:
                #
                # (N)
                #
                #
                # We currently have:
                #
                # logits:
                # (B,T,V)
                #
                # y:
                # (B,T)
                #
                #
                # Therefore:
                #
                # (B,T,V)
                #     ↓
                # (B*T,V)
                #
                #
                # (B,T)
                #     ↓
                # (B*T)
                # -------------------------------------

                loss = self.loss_function(
                    logits.reshape(
                        -1,
                        vocab_size
                    ),
                    y.reshape(-1)
                )

                # -------------------------------------
                # Backpropagation
                # -------------------------------------

                loss.backward()

                # -------------------------------------
                # Gradient clipping
                # -------------------------------------

                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    max_norm=self.max_grad_norm
                )

                # -------------------------------------
                # Update parameters
                # -------------------------------------

                self.optimizer.step()

                total_loss += loss.item()
                total_batches += 1

            # -----------------------------------------
            # Average epoch loss
            # -----------------------------------------

            average_loss = (
                total_loss /
                max(total_batches, 1)
            )

            self.loss_history.append(
                average_loss
            )

            # -----------------------------------------
            # Training progress
            # -----------------------------------------

            if (
                epoch == 0
                or (epoch + 1) % 10 == 0
                or epoch + 1 == self.epochs
            ):
                print(
                    f"Epoch "
                    f"{epoch + 1:03d}/"
                    f"{self.epochs} | "
                    f"Loss: {average_loss:.4f}"
                )

        return self.loss_history


    # =================================================
    # GENERATE
    # =================================================

    def generate(
        self,
        prompt,
        max_new_tokens=20
    ):

        # ---------------------------------------------
        # Make sure training happened first
        # ---------------------------------------------

        if self.model is None:
            raise RuntimeError(
                "Model has not been trained yet."
            )

        if self.tokenizer is None:
            raise RuntimeError(
                "Tokenizer has not been trained yet."
            )

        # ---------------------------------------------
        # Evaluation mode
        # ---------------------------------------------

        self.model.eval()

        # ---------------------------------------------
        # 1. Convert prompt to token IDs
        # ---------------------------------------------

        token_ids = self.tokenizer.encode(
            text=prompt
        )

        if not token_ids:
            raise ValueError(
                "Prompt produced no tokens."
            )

        # ---------------------------------------------
        # 2. Convert into tensor
        # ---------------------------------------------
        #
        # tokenizer:
        #
        # [10,20,30]
        #
        # shape:
        #
        # (T)
        #
        #
        # Add batch dimension:
        #
        # [[10,20,30]]
        #
        # shape:
        #
        # (1,T)

        x = torch.tensor(
            token_ids,
            dtype=torch.long,
            device=self.device
        ).unsqueeze(0)

        # ---------------------------------------------
        # No gradients needed during generation
        # ---------------------------------------------

        with torch.no_grad():

            # Generate ONE token per iteration.
            for _ in range(max_new_tokens):

                # -------------------------------------
                # Keep only available context
                # -------------------------------------
                #
                # Suppose context_length = 5.
                #
                # x:
                #
                # [10,20,30,40,50,60,70]
                #
                # model receives:
                #
                # [30,40,50,60,70]

                x_context = x[
                    :,
                    -self.context_length:
                ]

                # -------------------------------------
                # Forward pass
                # -------------------------------------
                #
                # input:
                #
                # (1,T)
                #
                # output:
                #
                # (1,T,vocab_size)

                logits = self.model(
                    x_context
                )

                # -------------------------------------
                # Get prediction from final position
                # -------------------------------------
                #
                # logits:
                #
                # (1,T,V)
                #
                # We want:
                #
                # (1,V)

                next_token_logits = logits[
                    :,
                    -1,
                    :
                ]

                # -------------------------------------
                # Choose highest-scoring token
                # -------------------------------------
                #
                # (1,V)
                #
                #   argmax
                #
                #     ↓
                #
                # (1)

                next_token = torch.argmax(
                    next_token_logits,
                    dim=-1
                )

                # -------------------------------------
                # Add token dimension
                # -------------------------------------
                #
                # (1)
                #
                #  ↓
                #
                # (1,1)

                next_token = (
                    next_token.unsqueeze(1)
                )

                # -------------------------------------
                # Append generated token
                # -------------------------------------
                #
                # x:
                #
                # (1,T)
                #
                # next_token:
                #
                # (1,1)
                #
                # result:
                #
                # (1,T+1)

                x = torch.cat(
                    [x, next_token],
                    dim=1
                )

        # ---------------------------------------------
        # Remove batch dimension
        # ---------------------------------------------

        generated_ids = (
            x.squeeze(0)
            .tolist()
        )

        # ---------------------------------------------
        # Convert token IDs back into text
        # ---------------------------------------------

        generated_text = (
            self.tokenizer.decode(
                generated_ids
            )
        )

        return generated_text

    # =================================================
    # SAVE
    # =================================================

    def save(self, path):
        if self.model is None:
            raise RuntimeError(
                "Model has not been trained yet."
            )

        if self.tokenizer is None:
            raise RuntimeError(
                "Tokenizer has not been trained yet."
            )

        checkpoint = {
            # ---------------------------------------------
            # Model configuration
            # ---------------------------------------------
            "num_merges": self.num_merges,
            "context_length": self.context_length,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_transformer_blocks": self.n_transformer_blocks,

            # ---------------------------------------------
            # Model weights
            # ---------------------------------------------
            "model_state_dict": self.model.state_dict(),

            # ---------------------------------------------
            # Tokenizer
            # ---------------------------------------------
            "tokenizer_state_dict": self.tokenizer.state_dict(),

            # ---------------------------------------------
            # Training history
            # ---------------------------------------------
            "loss_history": self.loss_history,
        }

        torch.save(
            checkpoint,
            path
        )

        print(f"Model saved to: {path}")


    # =================================================
    # LOAD
    # =================================================

    def load(self, path):
        checkpoint = torch.load(
            path,
            map_location=self.device
        )

        # ---------------------------------------------
        # 1. Restore configuration
        # ---------------------------------------------

        self.num_merges = checkpoint[
            "num_merges"
        ]

        self.context_length = checkpoint[
            "context_length"
        ]

        self.d_model = checkpoint[
            "d_model"
        ]

        self.n_heads = checkpoint[
            "n_heads"
        ]

        self.n_transformer_blocks = checkpoint[
            "n_transformer_blocks"
        ]

        # ---------------------------------------------
        # 2. Restore tokenizer
        # ---------------------------------------------

        self.tokenizer = BPE(
            num_merges=self.num_merges
        )

        self.tokenizer.load_state_dict(
            checkpoint["tokenizer_state_dict"]
        )

        # ---------------------------------------------
        # 3. Find vocabulary size
        # ---------------------------------------------

        vocab_size = len(
            self.tokenizer.byte_token_id_mapping
        )

        # ---------------------------------------------
        # 4. Recreate model
        # ---------------------------------------------

        self.model = SLM(
            vocab_size=vocab_size,
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_transformer_block=(
                self.n_transformer_blocks
            ),
            max_content_len=self.context_length
        ).to(self.device)

        # ---------------------------------------------
        # 5. Restore model weights
        # ---------------------------------------------

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        # ---------------------------------------------
        # 6. Evaluation mode
        # ---------------------------------------------

        self.model.eval()

        # ---------------------------------------------
        # 7. Restore training history
        # ---------------------------------------------

        self.loss_history = checkpoint.get(
            "loss_history",
            []
        )

        print(f"Model loaded from: {path}")

        return self