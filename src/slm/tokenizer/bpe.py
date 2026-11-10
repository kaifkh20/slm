from collections import Counter


class BPE:

    def __init__(self, num_merges: int = 0):
        self.num_merges = num_merges

        # bytes -> token_id
        self.byte_token_id_mapping = {
            (byte,): byte
            for byte in range(256)
        }

        # token_id -> bytes
        self.token_id_byte_mapping = {
            byte: (byte,)
            for byte in range(256)
        }

        # (token_id_1, token_id_2) -> merged_token_id
        self.merge_rules = {}

    def _base_encode(self, text: str) -> list[int]:
        # UTF-8 bytes already correspond to token IDs 0-255.
        return list(text.encode("utf-8"))

    @staticmethod
    def _count_adjacent_pairs(encoded_tokens: list[int]) -> Counter:
        return Counter(zip(encoded_tokens, encoded_tokens[1:]))

    @staticmethod
    def _most_frequent_adjacent_pair(
        adjacent_pairs_map: Counter
    ) -> tuple[int, int] | None:

        if not adjacent_pairs_map:
            return None

        return max(adjacent_pairs_map, key=adjacent_pairs_map.get)

    @staticmethod
    def _replace_pairs(
        encoded_tokens: list[int],
        pair_to_replace: tuple[int, int],
        replacement: int,
    ) -> list[int]:

        left, right = pair_to_replace

        modified_tokens = []
        append = modified_tokens.append

        idx = 0
        n = len(encoded_tokens)

        while idx < n:

            if (
                idx + 1 < n
                and encoded_tokens[idx] == left
                and encoded_tokens[idx + 1] == right
            ):
                append(replacement)
                idx += 2

            else:
                append(encoded_tokens[idx])
                idx += 1

        return modified_tokens

    def train(self, text: str) -> None:

        encoded_tokens = self._base_encode(text)

        for _ in range(self.num_merges):

            pair_counts = self._count_adjacent_pairs(encoded_tokens)

            most_frequent_pair = self._most_frequent_adjacent_pair(
                pair_counts
            )

            if most_frequent_pair is None:
                break

            left, right = most_frequent_pair

            merged_bytes = (
                self.token_id_byte_mapping[left]
                + self.token_id_byte_mapping[right]
            )

            # Create token if this byte sequence hasn't been seen before.
            token_id = self.byte_token_id_mapping.get(merged_bytes)

            if token_id is None:
                token_id = len(self.byte_token_id_mapping)

                self.byte_token_id_mapping[merged_bytes] = token_id
                self.token_id_byte_mapping[token_id] = merged_bytes

            # Important: record the merge even if the resulting byte
            # sequence already exists.
            self.merge_rules[most_frequent_pair] = token_id

            encoded_tokens = self._replace_pairs(
                encoded_tokens,
                most_frequent_pair,
                token_id,
            )

    def encode(self, text: str) -> list[int]:

        encoded_tokens = self._base_encode(text)

        for pair, replacement in self.merge_rules.items():
            encoded_tokens = self._replace_pairs(
                encoded_tokens,
                pair,
                replacement,
            )

        return encoded_tokens

    def decode(self, encoded_tokens: list[int]) -> str:

        flattened_bytes = (
            byte
            for token_id in encoded_tokens
            for byte in self.token_id_byte_mapping[token_id]
        )

        return bytes(flattened_bytes).decode("utf-8")

    def state_dict(self) -> dict:
        return {
            "num_merges": self.num_merges,
            "byte_token_id_mapping": self.byte_token_id_mapping,
            "token_id_byte_mapping": self.token_id_byte_mapping,
            "merge_rules": self.merge_rules,
        }

    def load_state_dict(self, state: dict) -> None:

        self.num_merges = state["num_merges"]
        self.byte_token_id_mapping = state["byte_token_id_mapping"]
        self.token_id_byte_mapping = state["token_id_byte_mapping"]
        self.merge_rules = state["merge_rules"]