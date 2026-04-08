import torch
from model import MiniGPT
from Huggingface import FastTokenizer

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load tokenizer
tokenizer = FastTokenizer()
tokenizer.load('tokenizer.json')

# Load model
model = MiniGPT(
    vocab_size=tokenizer.vocab_size,
    d_model=256,
    num_heads=8,
    num_layers=6,
    d_ff=1024,
    max_seq_len=512
).to(device)

model.load_state_dict(torch.load('best_model.pt', map_location=device))
model.eval()
print(f"Model loaded on {device}")
print(f"Parameters: {model.count_parameters():,}")

def generate_explanation(error_text, max_new_tokens=200,
                         temperature=0.8, top_k=40,
                         repetition_penalty=1.2):
    
    prompt = f"TASK: Explain the following compiler error.\n\n<ERROR> {error_text} </ERROR>\n\n<EXPLANATION>"
    input_ids = [i for i in tokenizer.encode(prompt, max_length=300) if i != 0]
    input_tensor = torch.tensor([input_ids], dtype=torch.long).to(device)
    generated = []

    with torch.no_grad():
        for step in range(max_new_tokens):
            context = input_tensor[:, -512:]
            logits, _ = model(context)
            next_logits = logits[:, -1, :] / temperature
            
            # Repetition penalty
            if generated:
                for token_id in set(generated):
                    next_logits[0, token_id] /= repetition_penalty
            
            # Block EOS for first 20 tokens
            if step < 20:
                next_logits[0, 3] = float('-inf')
            
            # Top-k sampling
            top_k_val = min(top_k, next_logits.size(-1))
            top_values, _ = torch.topk(next_logits, top_k_val)
            threshold = top_values[:, -1].unsqueeze(-1)
            next_logits[next_logits < threshold] = float('-inf')
            
            probs = torch.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            token_id = next_token.item()
            
            # Stop at EOS after minimum tokens generated
            if token_id == 3 and step > 20:
                break
            
            if token_id not in [0, 1, 2, 3]:
                generated.append(token_id)
            
            input_tensor = torch.cat([input_tensor, next_token], dim=1)

    if not generated:
        return "No explanation generated"
    
    result = tokenizer.decode(generated)
    result = result.replace("</EXPLANATION>", "").strip()
    return result


if __name__ == "__main__":
    test_errors = [
        "TypeError: unsupported operand type(s) for +: 'int' and 'str'",
        "NullPointerException at java.lang.Thread.run(Thread.java:748)",
        "IndentationError: unexpected indent line 10",
        "KeyError: 'username' in dictionary",
        "ImportError: No module named requests"
    ]
    
    print("\n" + "="*60)
    for error in test_errors:
        print(f"ERROR: {error}")
        print(f"EXPLANATION: {generate_explanation(error)}")
        print("="*60)