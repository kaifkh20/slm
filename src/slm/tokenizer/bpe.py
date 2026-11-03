class BPE():
    
    def __init__(self,num_merges:int = 0):
        self.num_merges = num_merges
        self.byte_token_id_mapping = {
            (byte,):byte
            for byte in range(256)
        }
        
        self.token_id_byte_mapping = {
            byte: (byte,)
            for byte in range(256)
        }

        self.merge_rules = {}

    def _base_encode(self,text:str) -> list:
        utf_encoded_list = list(text.encode('utf-8'))
        mapped_token = [self.byte_token_id_mapping.get((utf_encoded_byte,)) for utf_encoded_byte in utf_encoded_list]
        return mapped_token

    def _count_adjacent_pairs(self,encoded_tokens:list):
        adjacent_pairs_map = {}
        n = len(encoded_tokens)
        for idx,token in enumerate(encoded_tokens,0):
            if idx==n-1:
                break
            pair = (encoded_tokens[idx], encoded_tokens[idx+1])

            adjacent_pairs_map[pair] = adjacent_pairs_map.get(pair, 0) + 1

        return adjacent_pairs_map

    def _most_frequent_adjacent_pair(self,adjacent_pairs_map:dict):
        if adjacent_pairs_map:
            return max(adjacent_pairs_map, key=adjacent_pairs_map.get)
        
        return ()
    
    def _replace_pairs(self, encoded_tokens,pairs_to_be_replaced,to_replace_with):
        n = len(encoded_tokens)
        modified_encoded_tokens = []
        idx = 0
        
        while idx < n:
            if idx < n - 1 and pairs_to_be_replaced==(encoded_tokens[idx],encoded_tokens[idx+1]):
                modified_encoded_tokens.append(to_replace_with)
                idx += 2
            else:
                modified_encoded_tokens.append(encoded_tokens[idx])
                idx += 1
                
        return modified_encoded_tokens

    
    def train(self,text:str)->None:
        encoded_tokens = self._base_encode(text)
        for num_merge in range(self.num_merges):
            adjacent_pairs_map = self._count_adjacent_pairs(encoded_tokens=encoded_tokens)
            most_frequent_pair = self._most_frequent_adjacent_pair(adjacent_pairs_map=adjacent_pairs_map)
            
            if len(most_frequent_pair)==0:
                return 

            merged_flattened_byte = self.token_id_byte_mapping[most_frequent_pair[0]]+self.token_id_byte_mapping[most_frequent_pair[1]]

            length_of_mapping = len(self.byte_token_id_mapping)

            if merged_flattened_byte not in self.byte_token_id_mapping:
                self.byte_token_id_mapping[merged_flattened_byte] = length_of_mapping
                self.token_id_byte_mapping[length_of_mapping] = merged_flattened_byte
                self.merge_rules[most_frequent_pair] = self.byte_token_id_mapping[merged_flattened_byte]

            encoded_tokens = self._replace_pairs(encoded_tokens=encoded_tokens,pairs_to_be_replaced=most_frequent_pair,to_replace_with=self.byte_token_id_mapping[merged_flattened_byte])

    
    def encode(self,text:str):
        encoded_tokens = self._base_encode(text=text)
        for pairs_to_be_replaced,to_replace_with in self.merge_rules.items():
            encoded_tokens = self._replace_pairs(encoded_tokens=encoded_tokens,pairs_to_be_replaced=pairs_to_be_replaced,to_replace_with=to_replace_with)

        return encoded_tokens

    def decode(self,encoded_bytes:list):
        flattened_bytes = [
            mapped_bytes 
            for encoded_byte_token in encoded_bytes
            for mapped_bytes in self.token_id_byte_mapping.get(encoded_byte_token, [])
        ]

        return bytes(flattened_bytes).decode(encoding='utf-8')


    def state_dict(self):
        return {
            "num_merges": self.num_merges,
            "byte_token_id_mapping": self.byte_token_id_mapping,
            "token_id_byte_mapping": self.token_id_byte_mapping,
            "merge_rules": self.merge_rules,
        }


    def load_state_dict(self, state):
        self.num_merges = state["num_merges"]

        self.byte_token_id_mapping = (
            state["byte_token_id_mapping"]
        )

        self.token_id_byte_mapping = (
            state["token_id_byte_mapping"]
        )

        self.merge_rules = state["merge_rules"]