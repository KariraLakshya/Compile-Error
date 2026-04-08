from collections import defaultdict
import json

class BPETokenizer:
    def __init__(self, vocab_size=8000):
        self.vocab_size = vocab_size
        self.merges = {}
        self.vocab = {}
        self.inverse_vocab = {}
    
    def get_pairs(self, word):
        pairs = set()
        symbols = list(word)
        for i in range(len(symbols) - 1):
            pairs.add((symbols[i], symbols[i+1]))
        return pairs
    
    def fit(self, texts, verbose=True):
        # Start with character vocabulary
        word_freq = defaultdict(int)
        for text in texts:
            for word in text.strip().split():
                word_freq[' '.join(list(word)) + ' </w>'] += 1
        
        # Initialize vocab with all characters
        vocab = defaultdict(int)
        for word, freq in word_freq.items():
            for char in word.split():
                vocab[char] += freq
        
        print(f"Initial vocab size: {len(vocab)}")
        
        # BPE merge loop
        num_merges = self.vocab_size - len(vocab)
        for merge_idx in range(num_merges):
            # Count all pairs
            pairs = defaultdict(int)
            for word, freq in word_freq.items():
                symbols = word.split()
                for i in range(len(symbols) - 1):
                    pairs[(symbols[i], symbols[i+1])] += freq
            
            if not pairs:
                break
            
            # Find most frequent pair
            best_pair = max(pairs, key=pairs.get)
            self.merges[best_pair] = ''.join(best_pair)
            
            # Merge that pair in all words
            new_word_freq = {}
            bigram = ' '.join(best_pair)
            replacement = ''.join(best_pair)
            for word, freq in word_freq.items():
                new_word = word.replace(bigram, replacement)
                new_word_freq[new_word] = freq
            word_freq = new_word_freq
            
            if verbose and merge_idx % 500 == 0:
                print(f"Merge {merge_idx}/{num_merges}: {best_pair} → {replacement}")
        
        # Build final vocab
        final_vocab = defaultdict(int)
        for word, freq in word_freq.items():
            for symbol in word.split():
                final_vocab[symbol] += freq
        
        # Add special tokens
        special_tokens = ['<PAD>', '<UNK>', '<BOS>', '<EOS>']
        self.vocab = {tok: idx for idx, tok in enumerate(special_tokens)}
        for token in sorted(final_vocab.keys()):
            if token not in self.vocab:
                self.vocab[token] = len(self.vocab)
        
        self.inverse_vocab = {v: k for k, v in self.vocab.items()}
        print(f"Final vocab size: {len(self.vocab)}")
    
    def tokenize_word(self, word):
        word = ' '.join(list(word)) + ' </w>'
        symbols = word.split()
        
        while True:
            pairs = self.get_pairs(symbols)
            mergeable = [(p, self.merges[p]) for p in pairs if p in self.merges]
            if not mergeable:
                break
            best = min(mergeable, key=lambda x: list(self.merges.keys()).index(x[0]))
            bigram = ' '.join(best[0])
            replacement = best[1]
            new_symbols = []
            i = 0
            while i < len(symbols):
                if i < len(symbols)-1 and symbols[i] == best[0][0] and symbols[i+1] == best[0][1]:
                    new_symbols.append(replacement)
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            symbols = new_symbols
        return symbols
    
    def encode(self, text, max_length=None):
        tokens = ['<BOS>']
        for word in text.strip().split():
            tokens.extend(self.tokenize_word(word))
        tokens.append('<EOS>')
        
        ids = [self.vocab.get(t, self.vocab['<UNK>']) for t in tokens]
        
        if max_length:
            ids = ids[:max_length]
            # Pad if needed
            ids += [self.vocab['<PAD>']] * (max_length - len(ids))
        return ids
    
    def decode(self, ids):
        tokens = [self.inverse_vocab.get(i, '<UNK>') for i in ids]
        text = ' '.join(tokens)
        text = text.replace(' </w>', ' ').replace('</w>', '')
        text = text.replace('<BOS>', '').replace('<EOS>', '').replace('<PAD>', '')
        return text.strip()
    
    def save(self, path):
        with open(path, 'w') as f:
            json.dump({
                'vocab': self.vocab,
                'merges': {f"{k[0]}|||{k[1]}": v for k, v in self.merges.items()}
            }, f)
    
    def load(self, path):
        with open(path) as f:
            data = json.load(f)
        self.vocab = data['vocab']
        self.merges = {tuple(k.split('|||')): v for k, v in data['merges'].items()}
        self.inverse_vocab = {v: k for k, v in self.vocab.items()}