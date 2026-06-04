import os
from datasets import load_dataset

def download_and_format_dataset():
    print("Downloading the OpenHermes 2.5 dataset from Hugging Face...")
    dataset = load_dataset("teknium/OpenHermes-2.5", split="train", streaming=True)
    
    output_filename = "advanced_gpu_brain.txt"
    target_rows = 15000 
    count = 0
    
    print(f"Extracting {target_rows} rows directly to physical disk...")
    
    with open(output_filename, "w", encoding="utf-8") as f:
        for row in dataset:
            if count >= target_rows:
                break
                
            conversations = row.get('conversations', [])
            
            if len(conversations) >= 2:
                human_text = conversations[0].get('value', '').strip()
                bot_text = conversations[1].get('value', '').strip()
                
                if human_text and bot_text:
                    chunk = f"Instruction: {human_text}\nResponse: {bot_text}<|endoftext|>\n\n"
                    f.write(chunk) 
                    count += 1
                    
                    # --- THE WSL RAM FIX ---
                    # Every 500 rows, force the OS to empty its RAM cache
                    # directly onto the physical hard drive.
                    if count % 500 == 0:
                        f.flush()
                        os.fsync(f.fileno())
                        print(f"Processed {count} / {target_rows} and purged RAM cache...")

    print(f"\nSuccess! Saved {count} conversations to {output_filename}")

if __name__ == "__main__":
    download_and_format_dataset()
