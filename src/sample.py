import argparse
import torch
from src.tokenizer import BPETokenizer
from src.model import GPT

def main(ckpt_path, prompt, max_new_tokens=100, temperature=1.0, top_k=40):
    ckpt = torch.load(ckpt_path, map_location='cpu')
    cfg = ckpt.get('cfg', {})
    tokenizer = BPETokenizer.load(cfg.get('vocab_path','data/vocab.json'))
    model = GPT(vocab_size=cfg['vocab_size'], block_size=cfg['block_size'], n_layer=cfg['n_layer'], n_head=cfg['n_head'], n_embd=cfg['n_embd'], dropout=cfg.get('dropout',0.1))
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    ids = tokenizer.encode(prompt)
    x = torch.tensor([ids], dtype=torch.long).to(device)
    with torch.no_grad():
        out = model.generate(x, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k)
    decoded = tokenizer.decode(out[0].tolist())
    print('=== Prompt ===')
    print(prompt)
    print('\n=== Generated ===')
    print(decoded)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', required=True)
    parser.add_argument('--prompt', default='Hello world')
    parser.add_argument('--max_new_tokens', type=int, default=100)
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--top_k', type=int, default=40)
    args = parser.parse_args()
    main(args.ckpt, args.prompt, args.max_new_tokens, args.temperature, args.top_k)
