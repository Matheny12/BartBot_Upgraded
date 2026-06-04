import torch
import torch.nn as nn
from torch.nn import functional as F
import math
from model import SimpleLLM 
from tokenizers import Tokenizer 

# ----------------- Fine-Tuning Hyperparameters -----------------
batch_size = 16        # Micro-batch size per forward pass
accumulation_steps = 4 # Simulates a total batch size of 64 (16 * 4)
max_seq_len = 256      
max_iters = 5000      
warmup_iters = 500     # Steps to ramp up the learning rate
max_lr = 3e-4          # Peak learning rate during warmup
min_lr = 1e-5          # Minimum learning rate at end of decay
weight_decay = 0.01
device = 'cuda' if torch.cuda.is_available() else 'cpu'
# ---------------------------------------------------------------

# 1. Load the Alpaca Data & Tokenizer
print("Loading Alpaca training data...")
with open('alpaca_training.txt', 'r', encoding='utf-8') as f:
    raw_text = f.read()

print("Loading custom BPE tokenizer...")
tokenizer = Tokenizer.from_file("my_custom_bpe.json")
vocab_size = tokenizer.get_vocab_size()

# Split into distinct instruction blocks based on your delimiter
chunks = [c.strip() + "<|endoftext|>" for c in raw_text.split("<|endoftext|>") if c.strip()]

# Split into Train and Validation sets (90/10)
n = int(0.9 * len(chunks))
train_chunks = chunks[:n]
val_chunks = chunks[n:]

# 2. Smart Data Loader with Loss Masking
def get_batch(split):
    chunks_list = train_chunks if split == 'train' else val_chunks
    
    x_batch = []
    y_batch = []
    
    while len(x_batch) < batch_size:
        # Pick a random training chunk
        chunk = random.choice(chunks_list) if 'random' in globals() else chunks_list[torch.randint(0, len(chunks_list), (1,)).item()]
        
        # We need to find where the response starts to mask the instruction
        if "Response:" not in chunk:
            continue
            
        parts = chunk.split("Response:")
        instruction_part = parts[0] + "Response:"
        response_part = parts[1]
        
        # Encode both sections
        tokens_instruction = tokenizer.encode(instruction_part).ids
        tokens_response = tokenizer.encode(response_part).ids
        
        full_tokens = tokens_instruction + tokens_response
        
        # Truncate if it exceeds our max context window
        if len(full_tokens) > max_seq_len + 1:
            full_tokens = full_tokens[:max_seq_len + 1]
            
        # Pad with 0 (or your pad token) if it's too short
        if len(full_tokens) < max_seq_len + 1:
            padding_len = (max_seq_len + 1) - len(full_tokens)
            full_tokens = full_tokens + [0] * padding_len
            
        # Construct the target sequence with -100 masking for the instruction
        # PyTorch's CrossEntropyLoss automatically ignores targets equal to -100
        target_tokens = [-100] * len(tokens_instruction) + tokens_response
        if len(target_tokens) > max_seq_len + 1:
            target_tokens = target_tokens[:max_seq_len + 1]
        if len(target_tokens) < max_seq_len + 1:
            padding_len = (max_seq_len + 1) - len(target_tokens)
            target_tokens = target_tokens + [-100] * padding_len
            
        # x is tokens 0 to N-1, y is tokens 1 to N
        x_batch.append(full_tokens[:-1])
        y_batch.append(target_tokens[1:])
        
    x = torch.tensor(x_batch, dtype=torch.long, device=device)
    y = torch.tensor(y_batch, dtype=torch.long, device=device)
    return x, y

# 3. Initialize Model and Optimizer
model = SimpleLLM(vocab_size, d_model=512, num_heads=8, num_layers=8, max_seq_len=max_seq_len)
model.to(device)

# Use AdamW with basic weight decay for stability
optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr, weight_decay=weight_decay)

# AMP Gradient Scaler for FP16 training on CUDA
scaler = torch.amp.GradScaler('cuda') if device == 'cuda' else None

# 4. Cosine Learning Rate Scheduler with Warmup
def get_lr(it):
    # 1) Linear warmup if we are in the early iterations
    if it < warmup_iters:
        return max_lr * (it + 1) / warmup_iters
    # 2) If we go past max_iters, return minimum learning rate
    if it > max_iters:
        return min_lr
    # 3) In between, calculate cosine decay progress
    decay_ratio = (it - warmup_iters) / (max_iters - warmup_iters)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio)) 
    return min_lr + coeff * (max_lr - min_lr)

# 5. The Training Loop
print(f"Starting Fine-Tuning on {device} with Loss Masking...")
model.train()

for iter in range(max_iters):
    
    # Update the learning rate according to our scheduler
    lr = get_lr(iter)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
        
    optimizer.zero_grad(set_to_none=True)
    
    # Accumulate gradients over multiple micro-batches
    loss_accum = 0.0
    for micro_step in range(accumulation_steps):
        xb, yb = get_batch('train')
        
        if device == 'cuda':
            with torch.amp.autocast('cuda'):
                logits = model(xb)
                B, T, C = logits.shape
                logits = logits.view(B*T, C)
                targets = yb.view(B*T)
                
                # ignore_index=-100 handles the masked instruction tokens natively
                loss = F.cross_entropy(logits, targets, ignore_index=-100)
                loss = loss / accumulation_steps
                
            loss_accum += loss.item()
            scaler.scale(loss).backward()
        else:
            logits = model(xb)
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = yb.view(B*T)
            
            loss = F.cross_entropy(logits, targets, ignore_index=-100)
            loss = loss / accumulation_steps
            loss_accum += loss.item()
            loss.backward()
            
    # Step the weights after accumulating enough gradients
    if device == 'cuda':
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
        
    # Print progress and track real metrics every 200 steps
    if iter % 200 == 0:
        model.eval()
        with torch.no_grad():
            xv, yv = get_batch('val')
            if device == 'cuda':
                with torch.amp.autocast('cuda'):
                    val_logits = model(xv)
                    val_loss = F.cross_entropy(val_logits.view(-1, vocab_size), yv.view(-1), ignore_index=-100)
            else:
                val_logits = model(xv)
                val_loss = F.cross_entropy(val_logits.view(-1, vocab_size), yv.view(-1), ignore_index=-100)
                
        print(f"Step {iter:4d} | Train Loss: {loss_accum * accumulation_steps:.4f} | Val Loss: {val_loss.item():.4f} | LR: {lr:.2e}")
        model.train()

# 6. Save the Final Model Weights
print("Training complete. Saving Bartholemew's updated brain...")
torch.save(model.state_dict(), 'alpaca_brain.pth')
print("Brain successfully saved to 'alpaca_brain.pth'!")
