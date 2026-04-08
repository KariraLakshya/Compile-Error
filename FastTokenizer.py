from tokenizers import Tokenizer

class FastTokenizer:
    def __init__(self):
        self.tokenizer = None
        self.pad_id = 0
        self.unk_id = 1
        self.bos_id = 2
        self.eos_id = 3
        self.vocab_size = 0
    
    def load(self, path):
        self.tokenizer = Tokenizer.from_file(path)
        self.vocab_size = self.tokenizer.get_vocab_size()
        print(f"Tokenizer loaded. Vocab size: {self.vocab_size}")
    
    def encode(self, text, max_length=None):
        ids = [self.bos_id] + self.tokenizer.encode(text).ids + [self.eos_id]
        if max_length:
            ids = ids[:max_length]
            ids += [self.pad_id] * (max_length - len(ids))
        return ids
    
    def decode(self, ids):
        ids = [i for i in ids if i not in
               [self.pad_id, self.bos_id, self.eos_id]]
        return self.tokenizer.decode(ids)