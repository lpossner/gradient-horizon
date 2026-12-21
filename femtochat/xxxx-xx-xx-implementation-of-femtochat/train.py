from model import GPT, GPTConfig

if __name__ == "__main__":
    config = GPTConfig(
        vocab_size=512,
        ctx_len=16,
        emb_dim=8,
        n_heads=2,
        n_layers=4,
        drop_rate=0.1,
    )
    model = GPT(config)
