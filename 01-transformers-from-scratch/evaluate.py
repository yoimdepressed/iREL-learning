import os
import torch
from src.dataset import get_dataloaders
from src.models.transformer import build_model, CONFIG_MAP
from src.utils import evaluate_model, print_results_table

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Evaluating on device: {device}")

    configs = ['C1', 'C2', 'C3', 'C4', 'C5']
    all_results = {}

    for cfg in configs:
        ckpt_path = f'outputs/{cfg}/checkpoints/best.pt'
        if not os.path.exists(ckpt_path):
            print(f"Skipping {cfg} - checkpoint not found at {ckpt_path}")
            continue

        print(f"\n==========================================")
        print(f"Evaluating Config: {cfg}")
        print(f"==========================================")

        # Get dataloaders
        vocab_size = 259 if cfg == 'C5' else 2000
        _, _, test_loader, meta = get_dataloaders(
            data_dir='Dataset_A1', config=cfg, vocab_size=vocab_size,
            max_len=256, batch_size=16, num_workers=2,
            tokenizer_dir='outputs/tokenizers'
        )

        # Build model
        model = build_model(
            config=cfg,
            enc_vocab_size=meta['enc_vocab_size'],
            dec_vocab_size=meta['dec_vocab_size'],
            d_model=CONFIG_MAP[cfg].get('d_model', 256),
            num_enc_layers=4,
            num_dec_layers=4,
            num_heads=8,
            d_ff=1024,
            num_kv_heads=2,
            max_len=256,
            dropout=0.1,
            enc_pad_id=meta['enc_pad_id'],
            dec_pad_id=meta['dec_pad_id']
        ).to(device)

        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        
        # Evaluate
        results, _, _ = evaluate_model(
            model=model,
            loader=test_loader,
            device=device,
            plain_tokenizer=meta['plain_tok'],
            bos_id=meta.get('dec_bos_id', 2),  # Adjust if your vocab logic is different
            eos_id=meta.get('dec_eos_id', 3),
            pad_id=meta.get('dec_pad_id', 0),
            max_decode_len=128,
            is_blt=(cfg == 'C5'),
            config=cfg,
            max_samples=500  # Full test set
        )
        
        all_results[cfg] = results
        
        print(f"--- {cfg} Test Metrics ---")
        for k, v in results.items():
            print(f"  {k:<15} : {v:.4f}")

    if all_results:
        print("\n\nFINAL COMPARISON TABLE")
        print_results_table(all_results)
    else:
        print("No models were evaluated.")

if __name__ == '__main__':
    main()
