# Simple educational BPE tokenizer
import argparse, collections, json, re
from typing import List
_token_split_re = re.compile(r"\S+")

class BPETokenizer:
    def __init__(self, vocab=None, merges=None):
        self.vocab = vocab or []
        self.merges = merges or []
        self.token_to_id = {t:i for i,t in enumerate(self.vocab)}
        self.id_to_token = {i:t for t,i in self.token_to_id.items()}

    @staticmethod
    def get_vocab_from_text(text: str):
        words = _token_split_re.findall(text)
        corpus = []
        for w in words:
            corpus.append(' '.join(list(w)) + ' </w>')
        return corpus

    @staticmethod
    def _get_stats(corpus):
        pairs = collections.Counter()
        for word in corpus:
            symbols = word.split()
            for i in range(len(symbols)-1):
                pairs[(symbols[i], symbols[i+1])] += 1
        return pairs

    @staticmethod
    def _merge_pair(pair, corpus):
        a_b = ''.join(pair)
        pattern = re.compile(r'(?<!\S)'+re.escape(pair[0])+r'\s'+re.escape(pair[1])+r'(?!\S)')
        replaced = [pattern.sub(a_b, word) for word in corpus]
        return replaced

    @classmethod
    def train(cls, text: str, vocab_size: int=5000):
        corpus = cls.get_vocab_from_text(text)
        merges = []
        vocab = set()
        for word in corpus:
            for sym in word.split():
                vocab.add(sym)
        while len(vocab) + len(merges) < vocab_size:
            pairs = cls._get_stats(corpus)
            if not pairs:
                break
            best = pairs.most_common(1)[0][0]
            merges.append(best)
            corpus = cls._merge_pair(best, corpus)
            for word in corpus:
                for sym in word.split():
                    vocab.add(sym)
            if len(merges) % 1000 == 0:
                break
        vocab_list = sorted(list(vocab)) + [''.join(a+b) for a,b in merges]
        return cls(vocab=vocab_list, merges=merges)

    def encode(self, text: str) -> List[int]:
        words = _token_split_re.findall(text)
        tokens = []
        for w in words:
            symbols = list(w) + ['</w>']
            i = 0
            while i < len(symbols):
                j = len(symbols)
                match = None
                while j>i:
                    candidate = ''.join(symbols[i:j])
                    if candidate in self.vocab:
                        match = candidate
                        break
                    j -= 1
                if match is None:
                    match = symbols[i]
                    j = i+1
                tokens.append(self.token_to_id.get(match, len(self.token_to_id)))
                i = j
        return tokens

    def decode(self, ids: List[int]) -> str:
        toks = [self.id_to_token.get(i, '') for i in ids]
        s = ''.join(toks).replace('</w>', ' ')
        return s.strip()

    def save(self, path: str):
        payload = {'vocab': list(self.vocab), 'merges': [(a,b) for a,b in self.merges]}
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str):
        with open(path, 'r', encoding='utf-8') as f:
            payload = json.load(f)
        return cls(vocab=payload['vocab'], merges=[tuple(m) for m in payload['merges']])

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', type=str, help='path to text file to train tokenizer')
    parser.add_argument('--vocab_size', type=int, default=5000)
    parser.add_argument('--out_vocab', type=str, default='vocab.json')
    args = parser.parse_args()
    if args.train:
        with open(args.train, 'r', encoding='utf-8') as f:
            txt = f.read()
        tok = BPETokenizer.train(txt, vocab_size=args.vocab_size)
        tok.save(args.out_vocab)
        print('Saved vocab to', args.out_vocab)
