import json
import os
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.utils import set_seed, ensure_dir
from src.tokenizer import BPETokenizer
from src.dataset import TextDataset
from src.model import GPT

import argparse

def evaluate(model, dataloader, device):
    model.eval()
    losses = []
    with torch.no_grad():
        for x,y in dataloader:
            x = x.to(device)
            y = y.to(device)
            _, loss = model(x, y)
            losses.append(loss.item())
    model.train()
    return sum(losses)/len(losses) if losses else 0.0


def main(config_path):
    with open(config_path, 'r') as f:
        cfg = json.load(f)
    device = torch.device('cuda' if (cfg.get('device','cuda')=='cuda' and torch.cuda.is_available()) else 'cpu')
    set_seed(cfg.get('seed', 1337))
    ensure_dir(os.path.dirname(cfg.get('ckpt_path','checkpoints/ckpt.pt')) or '.')

    vocab_path = cfg.get('vocab_path', 'data/vocab.json')
    if not os.path.exists(vocab_path):
        raise RuntimeError('Please train or provide a tokenizer vocab at ' + vocab_path)
    tokenizer = BPETokenizer.load(vocab_path)

    dataset = TextDataset(cfg.get('data_path','data/sample.txt'), tokenizer, block_size=cfg['block_size'])
    dl = DataLoader(dataset, batch_size=cfg['batch_size'], shuffle=True, drop_last=True)
    eval_ds = TextDataset(cfg.get('data_path','data/sample.txt'), tokenizer, block_size=cfg['block_size'])
    eval_dl = DataLoader(eval_ds, batch_size=cfg['batch_size'], shuffle=False)

    model = GPT(vocab_size=cfg['vocab_size'], block_size=cfg['block_size'], n_layer=cfg['n_layer'], n_head=cfg['n_head'], n_embd=cfg['n_embd'], dropout=cfg.get('dropout',0.1))
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.get('lr', 3e-4))

    iters = cfg.get('max_iters', 20000)
    eval_interval = cfg.get('eval_interval', 500)
    log_interval = cfg.get('log_interval', 100)
    ckpt_path = cfg.get('ckpt_path', 'checkpoints/ckpt.pt')

    model.train()
    running_loss = 0.0
    pbar = tqdm(range(iters))
    dataloader_iter = iter(dl)
    for it in pbar:
        try:
            xb, yb = next(dataloader_iter)
        except StopIteration:
            dataloader_iter = iter(dl)
            xb, yb = next(dataloader_iter)
        xb = xb.to(device)
        yb = yb.to(device)
        _, loss = model(xb, yb)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        running_loss += loss.item()
        if (it+1) % log_interval == 0:
            avg = running_loss / log_interval
            running_loss = 0.0
            pbar.set_description(f"iter {it+1}, loss {avg:.4f}")

        if (it+1) % eval_interval == 0:
            val_loss = evaluate(model, eval_dl, device)
            print(f"\n== Eval at iter {it+1}: val_loss={val_loss:.4f}")
            torch.save({'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(), 'cfg': cfg}, ckpt_path)
            print('Saved checkpoint to', ckpt_path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/default.json')
    args = parser.parse_args()
    main(args.config)
